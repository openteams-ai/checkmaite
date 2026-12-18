"""Per-example results of MAITE Evaluation: the parts every task shares.

The user's metrics are opaque and usually only defined over a whole dataset
(an mAP of one image means little), so per-example results are not taken from
them. CheckMAITE computes its own from the same predictions, targets and datum
metadata the metrics receive: a :class:`PerExampleMetric` is evaluated
alongside them in the same pass, so it reuses the prediction cache, sees the
same postprocessed predictions, and its columns are cached with the metric
results.

This module holds what does not depend on the task: the base metric, the
``maite_evaluation_datums`` table, and building record batches. The
``datum_factors`` table, which every per-example capability fills, is in
:mod:`checkmaite.core._common.datum_factors`. A task with tables of its own
defines them, and the metric that writes them, in its own package.
"""

import array
import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import Any, ClassVar, Generic, NotRequired, TypeAlias, TypedDict

import numpy as np
import polars as pl
from maite.protocols import DatumMetadata, MetricMetadata
from typing_extensions import TypeVar

from checkmaite.core._common.datum_factors import DatumFactorCollector, DatumFactorRecord, datum_factor_batch
from checkmaite.core.analytics_store._schema import (
    DATUM_ID_SCHEMES,
    PerExampleRecord,
    RecordBatch,
)

# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


class EvaluationPerExampleRecord(PerExampleRecord, abstract=True):
    """Columns shared by the per-example tables of MAITE Evaluation: the run's dataset and model."""

    dataset_id: str
    model_id: str


class MaiteEvaluationDatumRecord(EvaluationPerExampleRecord, table_name="maite_evaluation_datums"):
    """One row per datum of a MAITE Evaluation run, for every task.

    It lists every datum the run evaluated, with its ``datum_id``, whether or
    not the task has tables of its own and whether or not the datum has
    metadata factors, so it is the table to join the others to: for example,
    datums with no ``datum_factors`` row for a factor, or runs of a task with
    no per-example tables of its own.
    """


# ---------------------------------------------------------------------------
# Collecting metrics
# ---------------------------------------------------------------------------


class _MalformedDatumError(Exception):
    """A datum whose prediction or target per-example results cannot be computed from."""

    def __init__(self, datum_index: int, reason: str) -> None:
        self.datum_index = datum_index
        self.reason = reason
        super().__init__(f"datum {datum_index}: {reason}")


# A per-example setting, such as a threshold. A single JSON value, because the
# settings are hashed into the metric's ID (its cache key) and saved with the
# run's results, and both must read back exactly as written. ``None`` (JSON
# null) is a setting that is not set, such as no score floor.
PerExampleSetting: TypeAlias = bool | int | float | str | None
_SETTING_TYPES = (bool, int, float, str, type(None))


class PerExampleResult(TypedDict):
    """What :meth:`PerExampleMetric.compute` returns, cached with the other metrics' results."""

    # Number of datums seen.
    count: int
    # Each datum's metadata ``id`` as text, by position, or ``None`` if it had none.
    metadata_ids: list[str | None]
    # Columns by table name, then column name: NumPy arrays, or lists for ``datum_factors``.
    tables: dict[str, dict[str, np.ndarray | list[str | float | None]]]
    # Why collection stopped, naming the datum, or ``None`` if it did not. Nothing else is kept then.
    failure: str | None
    # Names of datum-metadata fields left out of ``datum_factors`` because their values are not flat, sorted.
    skipped_factors: NotRequired[list[str]]


# The task's target type: what models return and datasets hold, as in MAITE.
T_Target = TypeVar("T_Target", default=Any)

# The per-example metric class of each task that has one, by task name. A subclass that sets
# ``task`` itself adds itself when it is defined, so this module never imports a task.
_METRICS_BY_TASK: dict[str, type["PerExampleMetric"]] = {}


class PerExampleMetric(Generic[T_Target]):
    """A MAITE metric that keeps per-example columns instead of reducing them.

    This class works for any task. It records each datum's metadata ``id`` and
    its scalar metadata fields (the ``datum_factors`` table), which do not
    depend on the task, so every MAITE Evaluation run, including runs of
    plugin tasks, gets datum IDs and conditions. A task adds its own tables
    with a subclass that fills ``self._columns`` (table key to column name to
    list of per-batch arrays) in :meth:`_update_batch`; for now only built-in
    tasks do, and a public way for plugin tasks comes later. Subclasses list
    their tables' record classes in :attr:`records` and name their task in
    :attr:`task`, which registers the subclass as that task's metric when it
    is defined, so a run's tables are built from its task's metric without
    this module importing any task.
    :meth:`compute` returns plain lists and NumPy arrays, so the result is
    cached with the other metrics'. The
    metadata ID names the task, the schema version and the settings, so
    changing a setting does not reuse cached columns.

    Per-example results are diagnostics, so they never fail or change the
    user's evaluation. If a datum's prediction or target cannot be used (for
    example a NaN score or a fractional label) or collecting raises, the
    metric stops collecting for the rest of the run, drops what it has, and
    :meth:`compute` returns the reason in ``failure``.
    """

    task: ClassVar[str] = "any"
    # Bump when the tables or how they are computed change, so cached results are not reused.
    schema_version: ClassVar[int] = 1
    # Record classes of the task's own per-example tables. ``datum_factors`` is always written and not listed.
    records: ClassVar[tuple[type[PerExampleRecord], ...]] = ()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # Only a class that names its task itself is that task's metric; its subclasses are not.
        if "task" not in cls.__dict__:
            return
        registered = _METRICS_BY_TASK.get(cls.task)
        # The same class defined again, as when its module is reloaded, replaces itself.
        if registered is not None and (registered.__module__, registered.__qualname__) != (
            cls.__module__,
            cls.__qualname__,
        ):
            raise ValueError(
                f"{cls.__name__} is a per-example metric for task {cls.task!r}, which already has one: "
                f"{registered.__module__}.{registered.__qualname__}."
            )
        _METRICS_BY_TASK[cls.task] = cls

    def __init__(self, **settings: PerExampleSetting) -> None:
        for key, value in settings.items():
            # Checked here, not when the run's outputs are built after the evaluation.
            if not isinstance(value, _SETTING_TYPES) or (isinstance(value, float) and not math.isfinite(value)):
                raise TypeError(
                    f"Per-example setting {key!r} of {type(self).__name__} must be a bool, int, finite float, str "
                    f"or None, got {value!r}."
                )
        # Read-only, so the settings used to compute cannot drift from those named in the metric ID.
        self._settings: Mapping[str, PerExampleSetting] = MappingProxyType(dict(settings))
        payload = json.dumps({"schema": self.schema_version, **settings}, sort_keys=True)
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        self.metadata: MetricMetadata = {"id": f"checkmaite.per-example.{self.task}.v{self.schema_version}:{digest}"}
        self.reset()

    @property
    def settings(self) -> dict[str, PerExampleSetting]:
        return dict(self._settings)

    def reset(self) -> None:
        self._count = 0
        self._failure: str | None = None
        self._metadata_ids: list[str | None] = []
        self._factors = DatumFactorCollector()
        self._columns: dict[str, dict[str, list[np.ndarray]]] = {}
        self._rows: dict[str, dict[str, array.array]] = {}

    @classmethod
    def decode_columns(
        cls,
        record_type: type[PerExampleRecord],  # noqa: ARG003 - for overrides
        columns: dict[str, Any],
    ) -> dict[str, Any]:
        """Turn one table's cached columns, all but ``datum_index``, into the record's columns.

        Subclasses that cache a column in a compact form, such as integer codes
        or one ``(N, 4)`` array of boxes, override it. The default returns the
        columns unchanged.
        """
        return columns

    def _append(self, table: str, **columns: np.ndarray) -> None:
        parts = self._columns.setdefault(table, {name: [] for name in columns})
        for name, values in columns.items():
            parts[name].append(values)

    def _append_row(self, table: str, **values: float) -> None:
        """Add one row of Python numbers to a table, kept in typed buffers rather than one array per row.

        A column holds 64-bit floats if its first value is a ``float``, else 64-bit integers.
        """
        buffers = self._rows.get(table)
        if buffers is None:
            buffers = self._rows[table] = {
                name: array.array("d" if isinstance(value, float) else "q") for name, value in values.items()
            }
        for name, value in values.items():
            buffers[name].append(value)

    def _fail(self, reason: str) -> None:
        """Stop collecting for the rest of the run and drop what was collected."""
        self._failure = reason
        self._metadata_ids = []
        self._factors = DatumFactorCollector()
        self._columns = {}
        self._rows = {}

    def update(
        self, predictions: Sequence[T_Target], targets: Sequence[T_Target], metadata: Sequence[DatumMetadata], /
    ) -> None:
        if self._failure is not None:
            return
        start = self._count
        try:
            indices = np.arange(start, start + len(predictions), dtype=np.int64)
            for index, datum_metadata in zip(indices.tolist(), metadata, strict=True):
                self._add_metadata(index, datum_metadata)
            self._update_batch(indices, predictions, targets)
        except _MalformedDatumError as error:
            self._fail(str(error))
            return
        except Exception as error:  # noqa: BLE001 - per-example results never fail the evaluation
            # The batch is reported, since an unexpected error need not belong to one datum.
            self._fail(f"datums from {start} of a batch: {type(error).__name__}: {error}")
            return
        self._count += len(predictions)

    def _add_metadata(self, index: int, datum_metadata: DatumMetadata) -> None:
        # Datasets don't always return the metadata their type promises, so check it.
        if not isinstance(datum_metadata, Mapping):
            self._metadata_ids.append(None)
            return
        datum_id = datum_metadata.get("id")
        if isinstance(datum_id, np.generic):
            datum_id = datum_id.item()
        self._metadata_ids.append(
            str(datum_id) if isinstance(datum_id, (int, str)) and not isinstance(datum_id, bool) else None
        )
        self._factors.add(index, datum_metadata)

    def _update_batch(self, indices: np.ndarray, predictions: Sequence[T_Target], targets: Sequence[T_Target]) -> None:
        """Add the task's own columns for one batch; the base class has none."""

    def compute(self) -> PerExampleResult:
        if self._failure is None:
            try:
                return self._compute()
            except Exception as error:  # noqa: BLE001 - per-example results never fail the evaluation
                self._fail(f"compute: {type(error).__name__}: {error}")
        return {"count": self._count, "metadata_ids": [], "tables": {}, "failure": self._failure}

    def _compute(self) -> PerExampleResult:
        # Every column is a new array or list, so later updates do not change a result already returned.
        tables: dict[str, dict[str, np.ndarray | list[str | float | None]]] = {
            table: {name: np.concatenate(parts) for name, parts in columns.items()}
            for table, columns in self._columns.items()
        }
        for table, buffers in self._rows.items():
            tables[table] = {
                name: np.array(buffer, dtype=np.float64 if buffer.typecode == "d" else np.int64)
                for name, buffer in buffers.items()
            }
        factors = factor_table(self._factors)
        if factors is not None:
            tables[DatumFactorRecord.table_name] = factors
        return {
            "count": self._count,
            "metadata_ids": list(self._metadata_ids),
            "tables": tables,
            "failure": None,
            "skipped_factors": self._factors.skipped,
        }


def factor_table(collector: DatumFactorCollector) -> dict[str, Any] | None:
    """The ``datum_factors`` columns of a per-example result from ``collector``, or ``None`` if it has no rows."""
    factors: dict[str, Any] = collector.columns()
    if not factors["datum_index"]:
        return None
    return {**factors, "datum_index": np.asarray(factors["datum_index"], dtype=np.int64)}


def dataset_factors(dataset: Any, count: int) -> tuple[dict[str, Any] | None, list[str]]:
    """Collect the ``datum_factors`` columns of the first ``count`` datums from the dataset's own metadata.

    Returns the columns, as :func:`factor_table`, and the names of the
    fields skipped. A dataset's ``get_metadata(index)`` method, such as
    DataMAITE datasets have, is used if it has one, since it reads no image
    data; otherwise each datum is read.
    """
    get_metadata = getattr(dataset, "get_metadata", None)
    collector = DatumFactorCollector()
    for index in range(count):
        collector.add(index, get_metadata(index) if callable(get_metadata) else dataset[index][2])
    return factor_table(collector), collector.skipped


def per_example_metric_type(task: str, tables: Iterable[str] = ()) -> type[PerExampleMetric]:
    """The per-example metric class that wrote a run of ``task``, given the names of its result ``tables``.

    A task without a metric of its own has its ``datum_factors`` written by
    the base class. If the run has other tables but no metric is registered
    for the task, the module that defines it has not been imported, so this
    raises rather than reject those tables later.
    """
    metric_type = _METRICS_BY_TASK.get(task)
    if metric_type is not None:
        return metric_type
    own_tables = sorted(set(tables) - {DatumFactorRecord.table_name})
    if own_tables:
        raise ValueError(
            f"The per-example results of task {task!r} have table(s) {', '.join(own_tables)}, but no per-example "
            f"metric is registered for the task. Import the package that defines the task's per-example metric "
            f"before extracting the run's per-example results."
        )
    return PerExampleMetric


# ---------------------------------------------------------------------------
# Building record batches
# ---------------------------------------------------------------------------


def _nan_to_null(series: pl.Series) -> pl.Series:
    return series.fill_nan(None) if series.dtype.is_float() else series


def _to_column(name: str, values: Any) -> pl.Series:
    """Turn one decoded column into a series, NaN as null."""
    if isinstance(values, pl.Series):
        return _nan_to_null(values.alias(name))
    return _nan_to_null(pl.Series(name, values))


def _task_table_batch(
    record_type: type[PerExampleRecord],
    raw: Mapping[str, Any],
    *,
    metric_type: type[PerExampleMetric],
    identity: Mapping[str, str],
    datum_ids: pl.Series,
    datum_id_schemes: pl.Series,
    settings: Mapping[str, Any],
) -> RecordBatch | None:
    """Build the batch of one of the task's own tables from its cached columns, or ``None`` if it has no rows."""
    datum_index = pl.Series("datum_index", raw["datum_index"], dtype=pl.Int64)
    if not len(datum_index):
        return None
    columns: dict[str, Any] = {
        **identity,
        "datum_index": datum_index,
        "datum_id": datum_ids.gather(datum_index),
        "datum_id_scheme": datum_id_schemes.gather(datum_index),
    }
    decoded = metric_type.decode_columns(record_type, {name: v for name, v in raw.items() if name != "datum_index"})
    replaced = sorted(columns.keys() & decoded.keys())
    if replaced:
        raise ValueError(
            f"{metric_type.__name__}.decode_columns() returned column(s) {', '.join(replaced)} for per-example "
            f"table {record_type.table_name!r}; CheckMAITE sets them itself, from the run and each row's datum_index."
        )
    for name, values in decoded.items():
        columns[name] = _to_column(name, values)
    for name in ("score_threshold", "iou_threshold", "min_score"):
        if name in record_type.model_fields:
            value = settings[name]
            # A setting that is not set, such as no min_score, is null on every row.
            columns[name] = None if value is None else float(value)
    return RecordBatch.from_columns(record_type, columns)


def build_record_batches(
    *,
    run_uid: str,
    dataset_id: str,
    model_id: str,
    datum_ids: Sequence[str],
    datum_id_schemes: Sequence[str],
    tables: Mapping[str, Mapping[str, Any]],
    settings: Mapping[str, Any],
    metric_type: type[PerExampleMetric],
) -> list[RecordBatch]:
    """Turn cached per-example columns into validated record batches.

    ``metric_type`` is the per-example metric class that computed the
    columns. Its :attr:`~PerExampleMetric.records` give the record class of
    each of its tables, besides ``datum_factors``, which every metric writes,
    and its :meth:`~PerExampleMetric.decode_columns` decodes them.
    ``datum_id`` and ``datum_id_scheme`` are looked up by each row's
    ``datum_index``; NaN becomes null. The first batch is
    ``maite_evaluation_datums``, one row per datum.

    Raises
    ------
    ValueError
        If a table is not one ``metric_type`` writes, a ``datum_id_scheme``
        is unknown, or a decoded column would replace one of the columns
        that identify a row, such as ``datum_id``.
    """
    # datum_factors, a dataset table, is built by datum_factor_batch rather than decoded by the metric.
    record_types = {record.table_name: record for record in metric_type.records}
    undeclared = sorted(set(tables) - record_types.keys() - {DatumFactorRecord.table_name})
    if undeclared:
        raise ValueError(
            f"Per-example table(s) {', '.join(undeclared)} are not written by {metric_type.__name__}, the "
            f"per-example metric of the run's task, which writes "
            f"{', '.join(sorted({DatumFactorRecord.table_name, *record_types}))}."
        )
    unknown = set(datum_id_schemes) - set(DATUM_ID_SCHEMES)
    if unknown:
        raise ValueError(f"datum_id_scheme must be one of {DATUM_ID_SCHEMES}, got {sorted(unknown)}.")
    ids = pl.Series("datum_id", list(datum_ids), dtype=pl.String)
    schemes = pl.Series("datum_id_scheme", list(datum_id_schemes), dtype=pl.String)
    batches: list[RecordBatch] = []
    if len(ids):
        # Every datum of the run, whatever the task and whether or not it has factors.
        datum_index = pl.Series("datum_index", np.arange(len(ids), dtype=np.int64))
        batches.append(
            RecordBatch.from_columns(
                MaiteEvaluationDatumRecord,
                {
                    "run_uid": run_uid,
                    "dataset_id": dataset_id,
                    "model_id": model_id,
                    "datum_index": datum_index,
                    "datum_id": ids,
                    "datum_id_scheme": schemes,
                },
            )
        )
    for table_name, raw in tables.items():
        if table_name == DatumFactorRecord.table_name:
            # Shared with the other per-example capabilities that write datum factors; None when empty.
            factors = datum_factor_batch(raw, dataset_id=dataset_id, datum_ids=ids, datum_id_schemes=schemes)
            batches.extend(filter(None, [factors]))
            continue
        batch = _task_table_batch(
            record_types[table_name],
            raw,
            metric_type=metric_type,
            identity={"run_uid": run_uid, "dataset_id": dataset_id, "model_id": model_id},
            datum_ids=ids,
            datum_id_schemes=schemes,
            settings=settings,
        )
        batches.extend(filter(None, [batch]))
    return batches
