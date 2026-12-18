import warnings
from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import maite.protocols.generic as gen
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.figure import Figure
from pydantic import Field, model_validator
from typing_extensions import TypeVar

from checkmaite.core._common.datum_factors import DatumFactorRecord, warn_skipped_factors
from checkmaite.core._common.datum_ids import AnyDataset, resolve_datum_ids
from checkmaite.core._common.metric_fanout import (
    MaiteEvaluationMetricError,
    _canonicalize_metrics,
    _MetricFanout,
)
from checkmaite.core._common.per_example_evaluation import (
    PerExampleMetric,
    PerExampleSetting,
    build_record_batches,
    dataset_factors,
    per_example_metric_type,
)
from checkmaite.core._utils import (
    CHECKMAITE_PLUGINS_UNSUPPORTED_INSTALL_HINT,
    deprecated,
    requires_optional_dependency,
)
from checkmaite.core.analytics_store._schema import BaseRecord, DatumIdScheme, RecordBatch
from checkmaite.core.cached_tasks import evaluate
from checkmaite.core.capability_core import (
    Capability,
    CapabilityConfigBase,
    CapabilityOutputsBase,
    CapabilityRunBase,
    Number,
    TDataset,
    TMetric,
    TModel,
)
from checkmaite.core.evaluation_tasks import get_task
from checkmaite.core.metric_keys import numeric_value, resolve_metric_key, undefined_to_none
from checkmaite.core.report import InlineTextReport
from checkmaite.core.report._markdown import MarkdownOutput
from checkmaite.core.report._plotting_utils import (
    COLORS,
    REPORT_RC,
    create_metrics_bar_plot,
    save_figure_to_tempfile,
)

# ``output_key`` of the record of a metric whose ``compute()`` returned no number, such as only a confusion matrix.
NO_NUMERIC_RESULT_KEY = "<no numeric result>"


class MaiteEvaluationRecord(BaseRecord, table_name="maite_evaluation"):
    """Record for one result produced by a metric.

    One record is emitted per numeric output of ``Metric.compute()``. Per-class
    breakdowns are stored as separate records with ``scope="class"`` and the
    class name in ``class_name``. Multi-metric runs emit records for every
    member under the same run UID, distinguished by ``metric_id``.
    ``is_primary`` marks the overall record of the metric's highlighted
    result, its ``overall_metric_name``; class records are never primary.

    Every metric has at least one record, so every run has ``runs`` rows and
    its per-example tables are written. ``output_value`` is null in two
    cases: a top-level output that is undefined for the evaluation (NaN,
    infinite or ``None``) has a record under its own key, and a metric that
    returned no number at all, such as one that returns only a confusion
    matrix, has one record with ``output_key = '<no numeric result>'``
    (:data:`NO_NUMERIC_RESULT_KEY`). Neither is ever primary. Queries that
    count rows or sort by ``output_value`` should filter on
    ``output_value IS NOT NULL``.
    """

    dataset_id: str
    model_id: str
    metric_id: str
    output_key: str
    output_value: float | None
    scope: str = "overall"
    class_name: str | None = None
    is_primary: bool = False


class MaiteEvaluationConfig(CapabilityConfigBase):
    batch_size: int = Field(
        default=1,
        ge=1,
        description="Number of dataset items to pass to the MAITE model per inference call.",
    )
    metric_keys: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Key of the result to highlight for each metric, by metric ID, for example {'mAP_50': 'map_50'}. "
            "A metric with no entry has its only numeric result highlighted, or none if it returns several."
        ),
    )
    per_example: bool = Field(
        default=True,
        description=(
            "Also compute per-example results, such as one row per image or per box, as defined by the task's "
            "per-example metric, and write them to the analytics store's per-example tables. They come from the "
            "same evaluation pass and prediction cache."
        ),
    )
    per_example_metric_id: str | None = Field(
        default=None,
        # Left out when None, so the run UIDs of runs without per-example results are as they were.
        exclude_if=lambda value: value is None,
        description=(
            "Set by the capability, not by you: the ID of the per-example metric when per_example is set, which "
            "names its schema version and settings, so that a change to either changes the run UID. A value "
            "passed in is replaced."
        ),
    )
    run_cache_schema_version: Literal[1] = 1


TMaiteEvaluationConfig = TypeVar(
    "TMaiteEvaluationConfig",
    bound=MaiteEvaluationConfig,
    default=MaiteEvaluationConfig,
)


class MaiteMetricResult(CapabilityOutputsBase):
    """Normalized result for one member of a MAITE evaluation.

    ``overall_metric_name`` is the key of the member's highlighted value in
    ``scalar_values``: the config's ``metric_keys`` entry for the metric, or
    the metric's only numeric result, or ``None`` if it returns several.
    """

    metric_id: str
    overall_metric_name: str | None
    result: dict[str, Any]
    scalar_values: dict[str, float]
    class_metrics: dict[str, float | None] | None

    @model_validator(mode="after")
    def _validate_overall_metric_name(self) -> "MaiteMetricResult":
        if self.overall_metric_name is not None and self.overall_metric_name not in self.scalar_values:
            raise ValueError("overall_metric_name must identify a value in scalar_values.")
        return self

    @property
    def overall_metric_value(self) -> float | None:
        if self.overall_metric_name is None:
            return None
        return self.scalar_values[self.overall_metric_name]


class MaiteEvaluationPerExample(CapabilityOutputsBase):
    """Per-example columns of a MAITE evaluation, written as per-example analytics tables.

    ``task`` is the evaluation task the results came from, which names the
    per-example metric that computed the columns and decodes them.
    ``tables`` maps a per-example table name to its columns; every table has
    a ``datum_index`` column, by which ``datum_ids`` and ``datum_id_schemes``
    are looked up. ``settings`` holds the settings the columns were computed
    with, such as an IoU threshold.
    """

    task: str
    datum_ids: list[str]
    datum_id_schemes: list[DatumIdScheme]
    tables: dict[str, dict[str, Any]]
    settings: dict[str, PerExampleSetting] = {}

    @model_validator(mode="after")
    def _check_lengths(self) -> "MaiteEvaluationPerExample":
        # Cheap structural checks only: lengths and whole arrays, never one object per row.
        if len(self.datum_ids) != len(self.datum_id_schemes):
            raise ValueError(
                f"datum_ids has {len(self.datum_ids)} entries but datum_id_schemes has {len(self.datum_id_schemes)}."
            )
        try:
            # Python's UTF-8 codec rejects any surrogate, so joining the IDs cannot hide one.
            "".join(self.datum_ids).encode("utf-8")
        except UnicodeEncodeError as error:
            raise ValueError("A datum ID is not valid UTF-8 text, which the analytics store cannot write.") from error
        for table, columns in self.tables.items():
            lengths = {name: _column_length(values) for name, values in columns.items()}
            if len(set(lengths.values())) > 1:
                raise ValueError(f"The columns of per-example table {table!r} have different lengths: {lengths}.")
            _check_datum_index(table, columns.get("datum_index"), len(self.datum_ids))
        return self

    def __eq__(self, other: object) -> bool:
        # Columns are NumPy arrays, which pydantic's equality cannot compare.
        if self is other:
            return True
        if not isinstance(other, MaiteEvaluationPerExample):
            return NotImplemented
        return (
            self.task == other.task
            and self.datum_ids == other.datum_ids
            and self.datum_id_schemes == other.datum_id_schemes
            and self.settings == other.settings
            and self.tables.keys() == other.tables.keys()
            and all(
                self.tables[table].keys() == other.tables[table].keys()
                and all(_columns_equal(value, other.tables[table][name]) for name, value in self.tables[table].items())
                for table in self.tables
            )
        )


def _check_datum_index(table: str, values: Any, datum_count: int) -> None:
    """Require a 1-D integer ``datum_index`` column whose values are positions of the run's datums."""
    if values is None:
        raise ValueError(f"Per-example table {table!r} has no datum_index column.")
    index = np.asarray(values)
    if index.ndim != 1:
        raise ValueError(f"The datum_index column of per-example table {table!r} must be 1-D, got shape {index.shape}.")
    if not index.size:
        return
    # Bool is not an integer here, though NumPy would index with it.
    if index.dtype.kind not in "iu":
        raise ValueError(
            f"The datum_index column of per-example table {table!r} must hold integers, got {index.dtype}."
        )
    low, high = int(index.min()), int(index.max())
    if low < 0 or high >= datum_count:
        raise ValueError(
            f"The datum_index column of per-example table {table!r} has values from {low} to {high}, but the run "
            f"has {datum_count} datum(s), indexed from 0."
        )


def _column_length(values: Any) -> int:
    shape = getattr(values, "shape", None)
    if shape:
        return int(shape[0])
    return len(values)


def _columns_equal(left: npt.ArrayLike, right: npt.ArrayLike) -> bool:
    """Whether two cached columns are equal, the same way round in either order.

    NaN equals NaN only when both columns are floating-point (or complex);
    anything else, such as an object column holding ``None``, is compared
    with plain equality.
    """
    left, right = np.asarray(left), np.asarray(right)
    nan_aware = left.dtype.kind in "fc" and right.dtype.kind in "fc"
    return bool(np.array_equal(left, right, equal_nan=nan_aware))


class MaiteEvaluationOutputs(CapabilityOutputsBase):
    """Results from one or more metrics, keyed by canonical metric ID.

    ``per_example`` holds per-example results when the config's
    ``per_example`` is set. It is ``None`` if collecting them failed, for
    example on a NaN score, which is reported as a warning and does not
    affect ``metrics``.
    """

    metrics: dict[str, MaiteMetricResult]
    per_example: MaiteEvaluationPerExample | None = None


def _extract_class_metrics(
    result: dict[str, Any],
    model_metadata: Mapping[str, Any],
) -> dict[str, float | None] | None:
    if "per_class_flag" not in result:
        return None

    result.pop("per_class_flag")
    index2label = model_metadata.get("index2label")
    if not isinstance(index2label, Mapping):
        raise ValueError("Per-class metric results require model metadata 'index2label'.")

    class_metrics: dict[str, float | None] = {}
    for index, label in index2label.items():
        value = result.pop(str(index), None)
        scalar = None if value is None else numeric_value(value)
        if value is not None and scalar is None:
            raise TypeError(f"Per-class result for index {index!r} must be numeric or None.")
        # Preserve the established display-label behavior, including accepting
        # repeated labels without rejecting the evaluation.
        class_metrics[str(label)] = scalar

    if len(result) != 1:
        raise ValueError(
            "When 'per_class_flag' is included, the metric must return one overall value plus class values, "
            f"but got {', '.join(sorted(result))}."
        )
    return class_metrics


def _normalize_metric_result(
    metric: Any,
    raw_result: Mapping[str, Any],
    metric_key: str | None,
    model_metadata: Mapping[str, Any],
) -> MaiteMetricResult:
    metric_id = metric.metadata["id"]
    try:
        result = {key: undefined_to_none(value) for key, value in raw_result.items()}
        class_metrics = _extract_class_metrics(result, model_metadata)
        # Per-class results have one overall value, which is always the highlighted one.
        if class_metrics is not None:
            metric_key = metric_key or next(iter(result))
        overall_metric_name = resolve_metric_key(result, metric_key, required=class_metrics is not None)
        scalar_values = {key: scalar for key, value in result.items() if (scalar := numeric_value(value)) is not None}

        return MaiteMetricResult(
            metric_id=metric_id,
            overall_metric_name=overall_metric_name,
            result=result,
            scalar_values=scalar_values,
            class_metrics=class_metrics,
        )
    except MaiteEvaluationMetricError:
        raise
    except Exception as error:
        raise MaiteEvaluationMetricError(
            metric_id=metric_id,
            stage="normalize",
            error_type=type(error).__name__,
            message=str(error),
        ) from error


class MaiteEvaluationRun(CapabilityRunBase[TMaiteEvaluationConfig, MaiteEvaluationOutputs]):
    config: TMaiteEvaluationConfig
    outputs: MaiteEvaluationOutputs

    @staticmethod
    def compute_uid(
        capability_id: str,
        config: TMaiteEvaluationConfig,
        dataset_metadata: Sequence[Mapping[str, Any]],
        model_metadata: Sequence[Mapping[str, Any]],
        metric_metadata: Sequence[Mapping[str, Any]],
        *,
        versions: Mapping[str, str],
    ) -> str:
        """Compute an order-independent UID for the metric collection."""
        return CapabilityRunBase.compute_uid(
            capability_id=capability_id,
            config=config,
            dataset_metadata=dataset_metadata,
            model_metadata=model_metadata,
            metric_metadata=sorted(metric_metadata, key=lambda metadata: metadata["id"]),
            versions=versions,
        )

    @requires_optional_dependency("gradient", install_hint=CHECKMAITE_PLUGINS_UNSUPPORTED_INSTALL_HINT)
    @deprecated(replacement="collect_md_report")
    def collect_report_consumables(self, threshold: float) -> list[dict[str, Any]]:  # pragma: no cover
        """Return one legacy Gradient report slide per metric."""
        slides: list[dict[str, Any]] = []
        for metric_id, metric_result in self.outputs.metrics.items():
            text = f"*Model*: {self.model_metadata[0]['id']} \n\n"
            text += f"*Dataset*: {self.dataset_metadata[0]['id']} \n\n"
            text += f"*Metric*: {metric_id}"
            figure: Figure | None = None

            if metric_result.overall_metric_name is not None:
                text += f"\n\n*{metric_result.overall_metric_name}*: {metric_result.overall_metric_value:.2f}"

            if metric_result.class_metrics is not None and metric_result.overall_metric_name is not None:
                class_metrics = {key: value for key, value in metric_result.class_metrics.items() if value is not None}
                missing_classes = [key for key, value in metric_result.class_metrics.items() if value is None]
                figure = create_per_class_bar_plot(
                    overall_metric_name=metric_result.overall_metric_name,
                    overall_metric_value=cast(float, metric_result.overall_metric_value),
                    class_metrics=class_metrics,
                    threshold=threshold,
                )
                if missing_classes:
                    text += "\n\n\nClasses present in the model index but not the test dataset:\n"
                    text += "".join(f"\\* {class_name}\n" for class_name in missing_classes)
            elif metric_result.scalar_values:
                highlighted_key = metric_result.overall_metric_name or next(iter(metric_result.scalar_values))
                figure = create_metrics_bar_plot(
                    metric_result.scalar_values,
                    metric_key=highlighted_key,
                    threshold=threshold,
                    width=0.4,
                )

            if figure is None:
                placeholder_figure, axes = plt.subplots()
                axes.axis("off")
                axes.text(0.5, 0.5, "No numeric top-level values", ha="center", va="center")
                placeholder_figure.tight_layout()
                plt.close(placeholder_figure)
                figure = placeholder_figure

            layout_arguments: dict[str, Any] = {
                "title": f"Basic Evaluation with MAITE: {metric_id}",
                "text": text,
                "item": Path(save_figure_to_tempfile(figure)),
            }
            slides.append(
                {
                    "deck": self.capability_id,
                    "layout_name": "ItemByNarrowText",
                    "layout_arguments": layout_arguments,
                }
            )
        return slides

    def collect_md_report(self, threshold: float) -> InlineTextReport:
        md = MarkdownOutput(title="Basic Evaluation with MAITE")
        md.add_section(heading="Model Evaluation Summary")
        md.add_text(f"**Model**: {self.model_metadata[0]['id']}")
        md.add_text(f"**Dataset**: {self.dataset_metadata[0]['id']}")

        for metric_id, metric_result in self.outputs.metrics.items():
            md.add_subsection(metric_id)
            if metric_result.overall_metric_name is not None:
                md.add_text(f"**{metric_result.overall_metric_name}**: {metric_result.overall_metric_value:.2f}")

            if metric_result.scalar_values:
                md.add_table(
                    headers=["Output", "Value"],
                    rows=[[key, f"{value:.4f}"] for key, value in metric_result.scalar_values.items()],
                )
            else:
                md.add_text("This metric returned no numeric top-level values.")

            if metric_result.class_metrics is not None and metric_result.overall_metric_name is not None:
                class_metrics = {key: value for key, value in metric_result.class_metrics.items() if value is not None}
                missing_classes = [key for key, value in metric_result.class_metrics.items() if value is None]
                figure = create_per_class_bar_plot(
                    overall_metric_name=metric_result.overall_metric_name,
                    overall_metric_value=cast(float, metric_result.overall_metric_value),
                    class_metrics=class_metrics,
                    threshold=threshold,
                )
                md.add_embedded_image(
                    save_figure_to_tempfile(figure), alt_text=f"Per-Class Metrics: {metric_id}", remove_source=True
                )
                if missing_classes:
                    md.add_subsection(f"Classes Missing for {metric_id}")
                    md.add_bulleted_list(missing_classes)
            elif metric_result.scalar_values:
                highlighted_key = metric_result.overall_metric_name or next(iter(metric_result.scalar_values))
                figure = create_metrics_bar_plot(
                    metric_result.scalar_values,
                    metric_key=highlighted_key,
                    threshold=threshold,
                    width=0.4,
                )
                md.add_embedded_image(
                    save_figure_to_tempfile(figure), alt_text=f"Overall Metrics: {metric_id}", remove_source=True
                )

        md.add_provenance(self)

        return InlineTextReport(
            media_type="text/markdown",
            content=md.render(),
            filename=f"{self.capability_id}.md",
        )

    def extract(self) -> list[MaiteEvaluationRecord]:
        """Extract numeric overall and per-class values for every metric, and null-valued records.

        See :meth:`_null_value_records` for the records with a null
        ``output_value``, which give every metric at least one record.
        """
        dataset_id = self.dataset_metadata[0]["id"]
        model_id = self.model_metadata[0]["id"]
        records: list[MaiteEvaluationRecord] = []

        for metric_id, metric_result in self.outputs.metrics.items():
            for key, value in metric_result.scalar_values.items():
                records.append(
                    MaiteEvaluationRecord(
                        run_uid=self.run_uid,
                        dataset_id=dataset_id,
                        model_id=model_id,
                        metric_id=metric_id,
                        output_key=key,
                        output_value=value,
                        scope="overall",
                        is_primary=(key == metric_result.overall_metric_name),
                    )
                )

            if metric_result.class_metrics and metric_result.overall_metric_name is not None:
                for class_name, value in metric_result.class_metrics.items():
                    if value is not None:
                        records.append(
                            MaiteEvaluationRecord(
                                run_uid=self.run_uid,
                                dataset_id=dataset_id,
                                model_id=model_id,
                                metric_id=metric_id,
                                output_key=metric_result.overall_metric_name,
                                output_value=value,
                                scope="class",
                                class_name=class_name,
                            )
                        )

        return [*records, *self._null_value_records()]

    def _null_value_records(self) -> list[MaiteEvaluationRecord]:
        """Overall records with a null ``output_value``, so that every metric has at least one record.

        One per top-level output that is undefined for this evaluation (NaN,
        infinite or ``None``, all ``None`` in ``result``), under its own key.
        A metric with neither a numeric nor an undefined output, such as one
        that returns only a confusion matrix, gets one record under
        :data:`NO_NUMERIC_RESULT_KEY` instead. ``scalar_values`` and the
        report leave both out, as before.
        """
        records: list[MaiteEvaluationRecord] = []
        for metric_id, metric_result in self.outputs.metrics.items():
            keys = [key for key, value in metric_result.result.items() if value is None]
            if not keys and not metric_result.scalar_values:
                keys = [NO_NUMERIC_RESULT_KEY]
            records.extend(
                MaiteEvaluationRecord(
                    run_uid=self.run_uid,
                    dataset_id=self.dataset_metadata[0]["id"],
                    model_id=self.model_metadata[0]["id"],
                    metric_id=metric_id,
                    output_key=key,
                    output_value=None,
                    scope="overall",
                    is_primary=False,
                )
                for key in keys
            )
        return records

    def extract_per_example(self) -> list[RecordBatch]:
        """Extract the run's per-example tables: its datums, their factors and the task's own tables, if it has any."""
        per_example = self.outputs.per_example
        if per_example is None:
            return []
        return build_record_batches(
            run_uid=self.run_uid,
            dataset_id=self.dataset_metadata[0]["id"],
            model_id=self.model_metadata[0]["id"],
            datum_ids=per_example.datum_ids,
            datum_id_schemes=per_example.datum_id_schemes,
            tables=per_example.tables,
            settings=per_example.settings,
            metric_type=per_example_metric_type(per_example.task, per_example.tables),
        )


class MaiteEvaluationBase(
    Capability[MaiteEvaluationOutputs, TDataset, TModel, TMetric, TMaiteEvaluationConfig],
):
    """Evaluate one model and dataset with one or more metrics."""

    _RUN_TYPE = MaiteEvaluationRun
    # 2: outputs gained per-example results.
    version = "2"
    # No cache_dependencies: the results come from the user's model and metric,
    # which their IDs identify. MAITE only batches the data and calls them, and
    # the prediction cache this capability reads does not key on MAITE, so
    # listing it would label reused results with a MAITE version they were not
    # computed with.

    @classmethod
    @abstractmethod
    def _create_config(cls) -> TMaiteEvaluationConfig:
        """Create the task-specific evaluation configuration."""

    @property
    def supports_datasets(self) -> Number:
        return Number.ONE

    @property
    def supports_models(self) -> Number:
        return Number.ONE

    @property
    def supports_metrics(self) -> Number:
        return Number.MANY

    def _prepare_run_inputs(
        self, metrics: list[TMetric], config: TMaiteEvaluationConfig
    ) -> tuple[list[TMetric], TMaiteEvaluationConfig]:
        """Canonicalize metric IDs and name the per-example metric in the config, before UID and cache handling."""
        canonical_metrics = _canonicalize_metrics(metrics)
        # The per-example metric's ID names its schema version, which the config does not otherwise
        # hold, so a new version of its tables changes the run UID and is not hidden by the run cache.
        per_example_metric = self._per_example_metric(config) if config.per_example else None
        config = config.model_copy(
            update={"per_example_metric_id": per_example_metric.metadata["id"] if per_example_metric else None}
        )
        return canonical_metrics, config

    def _run(
        self,
        models: list[TModel],
        datasets: list[TDataset],
        metrics: list[TMetric],
        config: TMaiteEvaluationConfig,
        use_prediction_and_evaluation_cache: bool,
    ) -> MaiteEvaluationOutputs:
        model = models[0]
        dataset = datasets[0]
        # The canonical name, which the per-example metrics are registered under, though self.task may be an alias.
        task = get_task(self.task).name
        # Checked before evaluating, so a typo does not cost an evaluation.
        unknown_ids = config.metric_keys.keys() - {metric.metadata["id"] for metric in metrics}
        if unknown_ids:
            raise ValueError(f"metric_keys names metrics that were not evaluated: {', '.join(sorted(unknown_ids))}.")
        per_example_metric = self._per_example_metric(config) if config.per_example else None
        fanout_members: list[gen.Metric[Any, Any]] = [*metrics, *([per_example_metric] if per_example_metric else [])]
        metric_fanout = _MetricFanout(fanout_members)
        cpu_prediction_postprocessor, cpu_prediction_postprocessor_id = self._cpu_prediction_postprocessor(config)
        reads = _ReadRecordingDataset(dataset)
        result, _, _ = evaluate(
            model=model,
            metric=metric_fanout,
            dataset=cast(TDataset, reads),
            batch_size=config.batch_size,
            cpu_prediction_postprocessor=cpu_prediction_postprocessor,
            cpu_prediction_postprocessor_id=cpu_prediction_postprocessor_id,
            return_augmented_data=False,
            return_preds=False,
            use_cache=use_prediction_and_evaluation_cache,
            task=task,
        )
        if result is None:
            raise RuntimeError(
                f"Evaluate returned no results for model ID {model.metadata['id']!r} and "
                f"dataset ID {dataset.metadata['id']!r}."
            )

        normalized_results: dict[str, MaiteMetricResult] = {}
        for metric in metrics:
            metric_id = metric.metadata["id"]
            raw_metric_result = result.get(metric_id)
            if not isinstance(raw_metric_result, Mapping):
                error = TypeError("The fanout evaluation did not return a mapping for this metric.")
                raise MaiteEvaluationMetricError(
                    metric_id=metric_id,
                    stage="normalize",
                    error_type=type(error).__name__,
                    message=str(error),
                ) from error
            normalized_results[metric_id] = _normalize_metric_result(
                metric, raw_metric_result, config.metric_keys.get(metric_id), model.metadata
            )

        per_example = None
        if per_example_metric is not None:
            per_example = self._per_example_outputs(
                per_example_metric, result, dataset, task=task, metadata_from_cache=not reads.read
            )
        return MaiteEvaluationOutputs(metrics=normalized_results, per_example=per_example)

    def _per_example_metric(self, _config: TMaiteEvaluationConfig) -> PerExampleMetric | None:
        """Return the metric that collects this task's per-example results.

        The default records only what does not depend on the task: datum IDs
        and ``datum_factors``. A task with per-example tables of its own
        returns a subclass that writes them.
        """
        return PerExampleMetric()

    @staticmethod
    def _per_example_outputs(
        per_example_metric: PerExampleMetric,
        result: Mapping[str, Any],
        dataset: AnyDataset,
        *,
        task: str,
        metadata_from_cache: bool = False,
    ) -> MaiteEvaluationPerExample | None:
        """Turn the per-example metric's result into outputs, or warn and return ``None`` if collecting failed.

        Per-example results are diagnostics: a failure to collect them leaves
        the user's metric results as they are.

        ``metadata_from_cache`` is whether the evaluation read no datum, so
        that the metric saw the prediction cache's copy of the datum metadata,
        or its result is cached from such a pass. That copy need not be exact:
        by default the cache keeps JSON values, so a time becomes text and a
        NaN is dropped. The ``datum_factors`` columns are then collected again
        from the dataset's own metadata, so that they are the same as a fresh
        evaluation's.
        """
        columns = result[per_example_metric.metadata["id"]]
        failure = columns.get("failure")
        tables = columns.get("tables", {})
        skipped = columns.get("skipped_factors", ())
        if failure is None and metadata_from_cache:
            try:
                factors, skipped = dataset_factors(dataset, int(columns["count"]))
                tables = {name: table for name, table in tables.items() if name != DatumFactorRecord.table_name}
                if factors is not None:
                    tables[DatumFactorRecord.table_name] = factors
            except Exception as error:  # noqa: BLE001 - per-example results never fail the evaluation
                failure = f"reading datum metadata: {type(error).__name__}: {error}"
        if failure is None:
            warn_skipped_factors(skipped, stacklevel=2)
        if failure is None:
            stage = "identifying datums"
            try:
                datum_ids, schemes = resolve_datum_ids(
                    dataset,
                    metadata_ids=columns["metadata_ids"],
                    count=int(columns["count"]),
                )
                stage = "building per-example outputs"
                return MaiteEvaluationPerExample(
                    task=task,
                    datum_ids=datum_ids,
                    datum_id_schemes=schemes,
                    tables=tables,
                    settings=per_example_metric.settings,
                )
            except Exception as error:  # noqa: BLE001 - per-example results never fail the evaluation
                failure = f"{stage}: {type(error).__name__}: {error}"
        warnings.warn(
            f"Per-example results were not recorded for this MAITE Evaluation run, which is otherwise "
            f"unaffected: {failure}.",
            stacklevel=2,
        )
        return None

    def _cpu_prediction_postprocessor(
        self,
        _config: TMaiteEvaluationConfig,
    ) -> tuple[Callable[[Any], Any] | None, str | None]:
        """Return optional CPU prediction postprocessing and its stable cache identity."""
        return None, None


class _ReadRecordingDataset:
    """A dataset passed through to the evaluation, recording whether it read any datum.

    It reads none when it reuses cached predictions or results, so the datum
    metadata the per-example metric saw came from the cache.
    """

    def __init__(self, dataset: AnyDataset) -> None:
        self._dataset = dataset
        self.metadata = dataset.metadata
        self.read = False

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> Any:
        self.read = True
        return self._dataset[index]


def create_per_class_bar_plot(
    overall_metric_name: str, overall_metric_value: float, class_metrics: dict[str, float], threshold: float
) -> Figure:
    """Create a bar plot for per-class metrics alongside overall metric and threshold."""
    values = [float(v) for v in class_metrics.values()]
    colors = [COLORS["fail"] if v < threshold else COLORS["primary"] for v in values]
    index = np.arange(len(class_metrics))

    with plt.rc_context(REPORT_RC):
        fig, ax = plt.subplots(figsize=(max(6.0, 0.45 * len(class_metrics) + 2), 5))
        bars = ax.bar(index, values, color=colors)
        if len(class_metrics) <= 20:
            ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=7)
        ax.axhline(threshold, color=COLORS["fail"], linestyle="--", linewidth=1.5, label=f"Threshold ({threshold:g})")
        ax.axhline(
            overall_metric_value,
            color=COLORS["highlight"],
            linewidth=2,
            label=f"Overall {overall_metric_name} ({overall_metric_value:.3f})",
        )
        ax.set_title(f"Per-Class {overall_metric_name}")
        ax.set_xticks(index, list(class_metrics.keys()), rotation=45, ha="right")
        if all(0 <= v <= 1 for v in values) and 0 <= threshold <= 1:
            ax.set_ylim(0, 1.08)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2)
        fig.tight_layout()
    plt.close(fig)
    return fig
