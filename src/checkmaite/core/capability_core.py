import dataclasses
import enum
import hashlib
import importlib.metadata
import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Generic, NotRequired, TypeVar, cast

import maite.protocols.generic as gen
from pydantic import BaseModel, ConfigDict, field_serializer, with_config
from typing_extensions import TypedDict

from checkmaite import cache_path
from checkmaite.core._cache import PydanticCache, binary_de_serializer
from checkmaite.core.evaluation_tasks import get_task

if TYPE_CHECKING:
    from checkmaite.core.analytics_store._schema import BaseRecord, RecordBatch
    from checkmaite.core.report import CapabilityReport

TModel = TypeVar("TModel", bound=gen.Model[Any, Any])
TDataset = TypeVar("TDataset", bound=gen.Dataset[Any, Any, Any])
TMetric = TypeVar("TMetric", bound=gen.Metric[Any, Any])

TConfig = TypeVar("TConfig", bound="CapabilityConfigBase")
TOutputs = TypeVar("TOutputs", bound="CapabilityOutputsBase")


class CapabilityConfigBase(BaseModel):
    # An unknown field is an error, so a misspelled or removed option is not silently ignored.
    model_config = ConfigDict(extra="forbid")


class CapabilityOutputsBase(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    @classmethod
    def _traverse(cls, obj: Any, fn: Callable[[Any], Any]) -> Any:
        if not isinstance(obj, type) and dataclasses.is_dataclass(obj):
            return type(obj)(
                **{field.name: cls._traverse(getattr(obj, field.name), fn) for field in dataclasses.fields(obj)}
            )
        if isinstance(obj, tuple) and hasattr(obj, "_fields"):
            # named tuple
            return type(obj)(*cls._traverse(tuple(obj), fn))
        if isinstance(obj, (list, tuple)):
            return type(obj)([cls._traverse(i, fn) for i in obj])
        if isinstance(obj, dict):
            return type(obj)({k: cls._traverse(v, fn) for k, v in obj.items()})
        return fn(obj)

    @field_serializer("*", when_used="json-unless-none")
    def __serialize_binary(self, v: Any) -> Any:
        return self._traverse(v, binary_de_serializer.serialize)


# A run keeps only the ``id`` and ``index2label`` of each dataset and model.
# MAITE's metadata TypedDicts are open, so other keys are accepted and dropped
# when the run is built (``extra="ignore"``). This is deliberate: the run UID
# hashes only the IDs, so a key kept here would be returned stale by a cached
# run with the same IDs. Anything that matters to a result belongs in the ``id``
# or in the capability config.
@with_config(ConfigDict(extra="ignore"))
class RunDatasetMetadata(TypedDict):
    id: str
    index2label: NotRequired[dict[int, str]]


@with_config(ConfigDict(extra="ignore"))
class RunModelMetadata(TypedDict):
    id: str
    index2label: NotRequired[dict[int, str]]


class RunMetricMetadata(TypedDict):
    id: str


class CapabilityRunBase(BaseModel, Generic[TConfig, TOutputs]):
    """Abstract base class representing the results of an immutable capability run.

    This class encapsulates the configuration, inputs (datasets, models),
    metric used, and the specific outputs generated during a capability run.

    Parameters
    ----------
    capability_id
        Unique identifier of the capability that produced this run.
    config
        The configuration object used for this run.
    versions
        Capability and library versions that are part of the run UID, as
        returned by ``Capability.cache_versions()``.
    dataset_metadata
        The ``id`` and, if present, ``index2label`` of each MAITE dataset. Other
        dataset metadata keys are dropped (see Notes).
    model_metadata
        The ``id`` and, if present, ``index2label`` of each MAITE model. Other
        model metadata keys are dropped (see Notes).
    metric_metadata
        Sequence of metadata associated with MAITE metric objects.
    outputs
        The specific results produced by the run, with type defined
        by the generic parameter `TOutputs`.

    Notes
    -----
    The metadata fields intentionally use local TypedDicts instead of MAITE's
    ``DatasetMetadata``, ``ModelMetadata``, and ``MetricMetadata`` types. MAITE
    annotates those types with ``ReadOnly`` qualifiers, which are static-only;
    Pydantic inspects TypedDict annotations at runtime and warns that it cannot
    enforce ``ReadOnly``. These local types preserve the runtime schema without
    requiring installation of a process-wide warning filter.

    A run records no dataset or model metadata keys other than ``id`` and
    ``index2label``; any others are dropped when the run is built. The run UID
    hashes only the IDs, so another key kept in a run would be returned
    unchanged by a later cached run with the same IDs, even if its value had
    changed. Anything about a dataset or model that matters to a result belongs
    in its ``id`` or in the capability config, both of which change the UID.
    """

    model_config = ConfigDict(frozen=True)

    capability_id: str
    config: TConfig
    versions: dict[str, str] = {}
    dataset_metadata: list[RunDatasetMetadata]
    model_metadata: list[RunModelMetadata]
    metric_metadata: list[RunMetricMetadata]
    outputs: TOutputs

    @staticmethod
    def compute_uid(
        capability_id: str,
        config: TConfig,
        dataset_metadata: Sequence[Mapping[str, Any]],
        model_metadata: Sequence[Mapping[str, Any]],
        metric_metadata: Sequence[Mapping[str, Any]],
        *,
        versions: Mapping[str, str],
    ) -> str:
        """Compute a unique identifier (SHA-256 hash) for a run configuration.

        The UID is deterministically generated based on the provided configuration
        object, dataset identifiers, model identifiers, metric identifiers, and
        the capability and library versions.

        Parameters
        ----------
        capability_id
            Unique identifier of the capability.
        config
            The configuration object.
        dataset_metadata
            Sequence of metadata associated with MAITE dataset objects.
        model_metadata
            Sequence of metadata associated with MAITE model objects.
        metric_metadata
            Sequence of metadata associated with MAITE metric objects.
        versions
            Capability and library versions, as returned by
            ``Capability.cache_versions()``.

        Returns
        -------
        str
            A string representing the hexadecimal SHA-256 hash of the inputs.
        """

        # dataset/model/metric uniquely identified by ID,
        # hence not required to build UID from other metadata
        uid_content = {
            "capability_id": capability_id,
            "config": config.model_dump(mode="json"),
            "dataset_ids": [d["id"] for d in dataset_metadata],
            "model_ids": [d["id"] for d in model_metadata],
            "metric_id": [d["id"] for d in metric_metadata],
        }
        # Left out when empty, so a run saved before versions were recorded keeps its UID.
        # Every new run has at least the capability version.
        if versions:
            uid_content["versions"] = dict(sorted(versions.items()))

        return hashlib.sha256(json.dumps(uid_content).encode("utf-8")).hexdigest()

    @cached_property
    def run_uid(self) -> str:
        """Compute the unique run identifier for this run instance."""
        return self.compute_uid(
            capability_id=self.capability_id,
            config=self.config,
            dataset_metadata=self.dataset_metadata,
            model_metadata=self.model_metadata,
            metric_metadata=self.metric_metadata,
            versions=self.versions,
        )

    def collect_report_consumables(self, threshold: float) -> list[dict[str, Any]]:  # pragma: no cover
        """Collect data for generating a report.

        Accesses in-depth data needed by Gradient to produce a report. This data
        is typically generated in the `_run` method or loaded from cached results.

        Parameters
        ----------
        threshold
            Minimum acceptable score. Results meeting or exceeding `threshold` are considered acceptable.
            Results below `threshold` require further inspection or are treated as failures.

        Returns
        -------
            A list of dictionaries, where each dictionary represents a slide
            in the report. Each dictionary should contain the following keys:
        """
        raise NotImplementedError

    def collect_md_report(self, threshold: float) -> "CapabilityReport":
        """Create the report for this capability run.

        Parameters
        ----------
        threshold
            Minimum acceptable score. Results meeting or exceeding `threshold` are considered acceptable.
            Results below `threshold` require further inspection or are treated as failures.

        Returns
        -------
        CapabilityReport
            A typed inline or artifact report.
        """
        raise NotImplementedError

    def extract(self) -> "Sequence[BaseRecord]":
        """Extract this run's dataset-level results: the rows of its payload table.

        Override this to flatten the run's outputs into rows of one table,
        defined by a :class:`~checkmaite.core.analytics_store.BaseRecord`
        subclass. Return one record per row, for example one per metric.
        This is where a capability turns its outputs into flat rows: every
        field of a record holds one scalar, so anything that is not a scalar,
        such as a list, an array, a per-class breakdown or a nested
        dictionary, must be flattened here into several records, one per
        value. Whatever this method does not flatten is not stored.
        Every record must belong to the same table: this is the run's payload
        table. When the store writes the run, its row in the ``runs`` table
        points to this table, and so do the run's URI and job results.

        Each record is a Python object, validated by Pydantic as it is built,
        which suits the few rows of a dataset-level table. Return results for
        every datum or box, which can run to millions of rows, from
        :meth:`extract_per_example` instead.

        The default implementation returns an empty list: the run has no
        payload table and no ``runs`` row.

        Convention: single-dataset capabilities should include a field
        named ``dataset_id: str`` on their record class.  This enables
        direct JOINs across capability tables (e.g.
        ``JOIN maite_evaluation m ON c.dataset_id = m.dataset_id``).
        Multi-dataset capabilities do not currently have a convention
        for cross-capability JOINs; use the ``runs`` table instead.

        Returns
        -------
        Sequence[BaseRecord]
            The rows of the run's payload table, or an empty list if this run
            type has none.
        """
        return []

    def extract_per_example(self) -> "Sequence[RecordBatch]":
        """Extract per-example tables from this run for the analytics store.

        Where :meth:`extract` returns dataset-level results, this returns
        results for every datum or item within one, such as a box, as column batches of
        :class:`~checkmaite.core.analytics_store.PerExampleRecord` subclasses,
        whose rows name their run (``run_uid``) and datum (``datum_index``,
        ``datum_id``). Build them with
        :meth:`RecordBatch.from_columns <checkmaite.core.analytics_store.RecordBatch.from_columns>`,
        which avoids one Python object per row.

        A batch may also be of a dataset table, a
        :class:`~checkmaite.core.analytics_store.DatasetRecord` subclass:
        facts about the datums of one of the run's datasets, with no
        ``run_uid``, kept from the first run that writes them.

        The default implementation returns an empty list.

        Returns
        -------
        Sequence[RecordBatch]
            One batch per per-example table, or an empty list.
        """
        return []


class CapabilityRunCache(PydanticCache[CapabilityRunBase[Any, Any]]):
    def path(self, key: str) -> Path:
        d = cache_path() / "runs"
        d.mkdir(parents=True, exist_ok=True)
        return d / key


run_cache = CapabilityRunCache()


class Number(enum.Enum):
    """Enumeration for cardinality of models, datasets, or metrics.

    Specifies the number of supported items (e.g., models, datasets, metrics)
    for a capability.
    """

    ZERO = 0
    ONE = 1
    TWO = 2
    MANY = -1  # at least one


def _check_cardinality(owner_id: str, label: str, required: Number, n: int) -> None:
    "Helper function for checking cardinality of capability inputs is correct."

    # MANY just means at least 1
    if required == Number.MANY:
        if n < 1:
            raise TypeError(f"{owner_id} requires at least 1 {label}, but got 0.")
        return

    expected = int(required.value)
    if n != expected:
        s_expected = "" if expected == 1 else "s"
        s_got = "" if n == 1 else "s"
        raise TypeError(f"{owner_id} requires exactly {expected} {label}{s_expected}, but got {n} {label}{s_got}.")


class Capability(ABC, Generic[TOutputs, TDataset, TModel, TMetric, TConfig]):
    """Base class for a capability.

    Attributes
    ----------
    _RUN_TYPE : type[CapabilityRunBase]
        The type of the run object associated with this capability.
    task : str
        Name of the evaluation task this capability works on, such as
        ``"object_detection"`` (see :mod:`checkmaite.core.evaluation_tasks`).
        Every concrete capability must set it to a registered task; running
        one that does not raises ``TypeError`` or ``KeyError``.
    version : str
        Version of this capability's own logic, part of the run UID. Bump it
        when a change in CheckMAITE changes the outputs for the same inputs,
        so cached runs from before the change are not reused.
    cache_dependencies : tuple[str, ...]
        Distribution names of the libraries that compute this capability's
        outputs. Their exact installed version is part of the run UID, so any
        upgrade, including a patch release, invalidates cached runs.
    """

    # precise generic type is important, pyright doesn't like this
    # and so solution here is to just ignore pyright here and still
    # keep the generic type information. alternative is to drop the
    # ClassVar annotation, but not sure if that will impact our caching mechanism ...
    _RUN_TYPE: ClassVar[type[CapabilityRunBase[TConfig, TOutputs]]]  # type: ignore[reportGeneralTypeIssues]
    task: ClassVar[str]
    version: ClassVar[str] = "1"
    cache_dependencies: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def _check_task(cls) -> None:
        # Checked when a capability runs rather than when its class is defined, so shared
        # bases need no task and a package's task only has to be registered by then.
        task = getattr(cls, "task", None)
        if not isinstance(task, str):
            raise TypeError(f"{cls.__name__} must set the class attribute 'task' to a registered evaluation task.")
        get_task(task)  # raises KeyError naming the registered tasks

    @classmethod
    def _create_config(cls) -> TConfig: ...

    def _prepare_run_inputs(self, metrics: list[TMetric], config: TConfig) -> tuple[list[TMetric], TConfig]:
        """Return the metrics and config a run uses, before its UID is computed.

        ``run`` and the job backends' dedupe keys both call this, so that a key
        equals the UID of the run it stands for. The default returns them as
        they are; a capability that fills in or reorders them overrides it.

        Parameters
        ----------
        metrics
            MAITE-compliant metrics passed to the run.
        config
            The capability configuration object passed to, or defaulted by, the run.

        Returns
        -------
        tuple[list[TMetric], TConfig]
            The metrics and config the run uses.
        """
        return metrics, config

    @classmethod
    def cache_versions(cls) -> dict[str, str]:
        """Return the versions that are part of this capability's run UID.

        Returns
        -------
        dict[str, str]
            ``{"capability": cls.version}`` plus the exact installed version
            of each distribution in ``cache_dependencies``.
        """
        versions = {"capability": cls.version}
        for distribution in cls.cache_dependencies:
            versions[distribution] = importlib.metadata.version(distribution)
        return versions

    @property
    @abstractmethod
    def supports_datasets(self) -> Number:
        """Number of datasets this capability supports.

        Returns
        -------
        Number
            An enumeration value indicating dataset support.
        """

    @property
    @abstractmethod
    def supports_models(self) -> Number:
        """Number of models this capability supports.

        Returns
        -------
        Number
            An enumeration value indicating model support.
        """

    @property
    @abstractmethod
    def supports_metrics(self) -> Number:
        """Number of metrics this capability supports.

        Returns
        -------
        Number
            An enumeration value indicating metric support.
        """

    @cached_property
    def id(self) -> str:
        return f"{type(self).__module__}.{type(self).__name__}"

    def run(
        self,
        models: list[TModel] | None = None,
        datasets: list[TDataset] | None = None,
        metrics: list[TMetric] | None = None,
        config: TConfig | None = None,
        use_cache: bool = True,
    ) -> CapabilityRunBase[TConfig, TOutputs]:
        """Run the capability.

        Leverages cache if available and stores outputs of the evaluation
        in the capability.

        Parameters
        ----------
        models
            MAITE-compliant models.
        datasets
            MAITE-compliant datasets.
        metrics
            MAITE-compliant metrics.
        config
            The capability configuration object used for this run.
        use_cache
            Whether to use cached results if available, by default True.

        Returns
        -------
        CapabilityRunBase
            The results of the capability execution.
        """
        self._check_task()

        # replace None sentinel with iterable to reduce boilerplate checks in capability implementations
        datasets = datasets if datasets else []
        models = models if models else []
        metrics = metrics if metrics else []
        config = config if config else self._create_config()
        metrics, config = self._prepare_run_inputs(metrics, config)

        # TODO: insert pydantic config validation check here

        # The analytics store names a run's payload table in the run's ``runs`` rows, one per
        # dataset, model and metric, so a capability must take at least one dataset or model.
        if self.supports_datasets == Number.ZERO and self.supports_models == Number.ZERO:
            raise TypeError(f"{self.id} supports neither datasets nor models; a capability must take at least one.")

        # validation to make sure correct number of models/datasets/metrics passed to capability
        _check_cardinality(owner_id=self.id, label="dataset", required=self.supports_datasets, n=len(datasets))
        _check_cardinality(owner_id=self.id, label="model", required=self.supports_models, n=len(models))
        _check_cardinality(owner_id=self.id, label="metric", required=self.supports_metrics, n=len(metrics))

        # The full MAITE metadata dicts; the run keeps only their ``id`` and
        # ``index2label`` (see ``RunDatasetMetadata``), and the UID only the IDs.
        dataset_metadata = cast(list[RunDatasetMetadata], [d.metadata for d in datasets])
        model_metadata = cast(list[RunModelMetadata], [m.metadata for m in models])
        metric_metadata = cast(list[RunMetricMetadata], [m.metadata for m in metrics])
        versions = self.cache_versions()

        uid = self._RUN_TYPE.compute_uid(
            capability_id=self.id,
            config=config,
            dataset_metadata=dataset_metadata,
            model_metadata=model_metadata,
            metric_metadata=metric_metadata,
            versions=versions,
        )

        if use_cache:
            run = run_cache.get(uid)
            if run is not None:
                return run

        # TODO: investigate whether we wish to allow separate toggles
        # for prediction/evaluation and capability caches.
        run = self._RUN_TYPE(
            capability_id=self.id,
            config=config,
            versions=versions,
            dataset_metadata=dataset_metadata,
            model_metadata=model_metadata,
            metric_metadata=metric_metadata,
            outputs=self._run(
                models=models,
                datasets=datasets,
                metrics=metrics,
                config=config,
                use_prediction_and_evaluation_cache=use_cache,
            ),
        )

        if use_cache:
            run_cache.try_set(uid, run)

        return run

    @abstractmethod
    def _run(
        self,
        models: list[TModel],
        datasets: list[TDataset],
        metrics: list[TMetric],
        config: TConfig,
        use_prediction_and_evaluation_cache: bool,
    ) -> TOutputs: ...

    """Execute the core logic of the capability.

    Parameters
    ----------
    models
        MAITE-compliant models.
    datasets
        MAITE-compliant datasets.
    metrics
        MAITE-compliant metrics.
    config
        The capability configuration object used for this run.
    use_prediction_and_evaluation_cache
        Whether to use cached model prediction and evaluation results if available.

    Returns
    -------
    TOutputs
        The outputs generated by the capability.
    """
