import enum
from datetime import UTC, datetime, timedelta, timezone
from typing import Annotated, Any, Literal

import numpy as np
import polars as pl
import pydantic
import pytest
from pydantic import Field

from checkmaite.core.analytics_store import (
    DATUM_ID_SCHEMES,
    AnalyticsStore,
    BaseRecord,
    DatasetRecord,
    ParquetBackend,
    PerExampleRecord,
    RecordBatch,
    RunRecord,
    RunVersionRecord,
    StorageBackend,
    TableRecord,
)
from checkmaite.core.analytics_store._schema import _TABLE_OWNERS
from checkmaite.core.capability_core import CapabilityConfigBase, CapabilityOutputsBase, CapabilityRunBase


class AggregateRecord(BaseRecord, table_name="batch_aggregate"):
    dataset_id: str
    accuracy: float


class PerDatumRecord(PerExampleRecord, table_name="batch_per_datum"):
    dataset_id: str
    correct: bool
    score: float | None
    label: int


def _columns(run_uid: str = "run-1", n: int = 3) -> dict[str, Any]:
    return {
        "run_uid": run_uid,
        "dataset_id": "ds",
        "datum_index": np.arange(n),
        "datum_id": [f"d{i}" for i in range(n)],
        "datum_id_scheme": "metadata",
        "correct": np.arange(n) % 2 == 0,
        "score": [0.5, None, 1.0][:n],
        "label": np.arange(n, dtype=np.int32),
    }


# --- schema and validation ---------------------------------------------------


def test_polars_schema_matches_record_path_for_plain_non_null_fields() -> None:
    record = AggregateRecord(run_uid="r", dataset_id="ds", accuracy=0.5)
    from_records = pl.DataFrame([record.model_dump(mode="python")])
    assert dict(from_records.schema) == AggregateRecord.polars_schema()


def test_polars_schema_of_per_example_records() -> None:
    schema = PerDatumRecord.polars_schema()
    assert list(schema)[:6] == [
        "run_uid",
        "created_at",
        "datum_index",
        "datum_id",
        "datum_id_scheme",
        "augmentation_id",
    ]
    # Strings, including the Literal datum_id_scheme, are String columns in memory and on disk.
    assert schema["run_uid"] == pl.String()
    assert schema["datum_id"] == pl.String()
    assert schema["datum_id_scheme"] == pl.String()
    assert DATUM_ID_SCHEMES == ("content", "metadata", "index")
    assert schema["augmentation_id"] == pl.String()


def test_polars_schema_rejects_unions_of_types() -> None:
    class _Union(BaseRecord, table_name="batch_union"):
        value: int | str

    with pytest.raises(TypeError, match="single column type"):
        _Union.polars_schema()


def test_from_columns_fills_constants_defaults_and_created_at() -> None:
    created_at = datetime(2026, 1, 1, tzinfo=UTC)
    batch = RecordBatch.from_columns(PerDatumRecord, _columns(), created_at=created_at)

    assert batch.table_name == "batch_per_datum"
    assert dict(batch.frame.schema) == PerDatumRecord.polars_schema()
    assert batch.frame["run_uid"].to_list() == ["run-1"] * 3
    assert batch.frame["augmentation_id"].to_list() == [None] * 3
    assert batch.frame["created_at"].to_list() == [created_at] * 3
    assert batch.frame["score"].to_list() == [0.5, None, 1.0]
    assert batch.frame["label"].dtype == pl.Int64


@pytest.mark.parametrize(
    ("change", "error", "match"),
    [
        ({"unknown": [1, 2, 3]}, ValueError, "Unknown columns"),
        ({"label": None}, ValueError, "must not hold nulls"),
        ({"label": [1.5, 2.0, 3.0]}, TypeError, "label"),
        ({"correct": [1, 0, 1]}, TypeError, "correct"),
        ({"datum_id": [1, 2, 3]}, TypeError, "datum_id"),
        ({"datum_id": ["a", None, "c"]}, ValueError, "must not hold nulls"),
        ({"score": [1.0, 2.0]}, ValueError, "different lengths"),
        ({"datum_id_scheme": "hash"}, ValueError, "datum_id_scheme"),
        ({"datum_id_scheme": ["index", "hash", "content"]}, ValueError, r"\['hash'\]"),
        ({"datum_id_scheme": [1, 2, 3]}, TypeError, "datum_id_scheme"),
        # Scalars follow the same rules as columns.
        ({"label": 1.9}, TypeError, "label"),
        ({"correct": 2}, TypeError, "correct"),
        ({"dataset_id": 42}, TypeError, "dataset_id"),
        ({"run_uid": 42}, TypeError, "run_uid"),
        ({"created_at": datetime(2026, 1, 1)}, TypeError, "created_at"),
        ({"label": np.float64(1.9)}, TypeError, "label"),
        ({"score": np.ma.array([1.0, 2.0, 17.0], mask=[False, False, True])}, TypeError, "masked array"),
    ],
)
def test_from_columns_rejects_invalid_columns(change: dict[str, Any], error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        RecordBatch.from_columns(PerDatumRecord, {**_columns(), **change})


def test_from_columns_requires_required_columns() -> None:
    columns = _columns()
    del columns["datum_id"]
    with pytest.raises(ValueError, match="Missing required column 'datum_id'"):
        RecordBatch.from_columns(PerDatumRecord, columns)


def test_from_columns_widens_integers_for_float_fields() -> None:
    batch = RecordBatch.from_columns(PerDatumRecord, {**_columns(), "score": np.array([1, 2, 3])})
    assert batch.frame["score"].to_list() == [1.0, 2.0, 3.0]


@pytest.mark.parametrize("score", [[1, 0.5, None], [1.0, 2, None], [None, 1, 0.5]])
def test_mixed_numbers_convert_whatever_their_order(score: list[float | None]) -> None:
    batch = RecordBatch.from_columns(PerDatumRecord, {**_columns(), "score": score})
    assert batch.frame["score"].to_list() == [float(v) if v is not None else None for v in score]


def test_from_columns_repeats_checked_scalars() -> None:
    created_at = datetime(2026, 1, 1, 2, tzinfo=timezone(timedelta(hours=2)))
    batch = RecordBatch.from_columns(
        PerDatumRecord,
        {**_columns(), "label": np.int32(7), "score": 1, "correct": np.bool_(True), "created_at": created_at},
    )
    assert batch.frame["label"].to_list() == [7] * 3
    assert batch.frame["score"].to_list() == [1.0] * 3
    assert batch.frame["correct"].to_list() == [True] * 3
    assert batch.frame["created_at"].to_list() == [datetime(2026, 1, 1, tzinfo=UTC)] * 3
    assert dict(batch.frame.schema) == PerDatumRecord.polars_schema()


def test_from_columns_treats_zero_dimensional_arrays_as_scalars() -> None:
    batch = RecordBatch.from_columns(
        PerDatumRecord, {**_columns(), "label": np.array(3), "score": np.array(0.25), "dataset_id": np.array("ds")}
    )
    assert batch.frame["label"].to_list() == [3] * 3
    assert batch.frame["score"].to_list() == [0.25] * 3
    assert batch.frame["dataset_id"].to_list() == ["ds"] * 3


def test_from_columns_repeats_scalars_over_no_rows() -> None:
    columns = {**_columns(n=0), "score": []}
    batch = RecordBatch.from_columns(PerDatumRecord, columns)
    assert batch.frame.height == 0
    assert dict(batch.frame.schema) == PerDatumRecord.polars_schema()


# --- direct construction -------------------------------------------------------


def test_constructor_rejects_frames_of_another_schema() -> None:
    with pytest.raises(TypeError, match="exactly the columns and types"):
        RecordBatch(PerDatumRecord, pl.DataFrame({"junk": [1]}))

    frame = RecordBatch.from_columns(PerDatumRecord, _columns()).frame
    with pytest.raises(TypeError, match="exactly the columns and types"):
        RecordBatch(PerDatumRecord, frame.with_columns(pl.col("run_uid").cast(pl.Categorical)))
    with pytest.raises(TypeError, match="exactly the columns and types"):
        RecordBatch(PerDatumRecord, frame.select(reversed(frame.columns)))
    with pytest.raises(ValueError, match="'label' .* must not hold nulls"):
        RecordBatch(PerDatumRecord, frame.with_columns(pl.lit(None, dtype=pl.Int64).alias("label")))


def test_frames_changed_after_validation_never_reach_the_backend(tmp_path) -> None:
    backend = ParquetBackend(str(tmp_path / "store"))
    batch = RecordBatch.from_columns(PerDatumRecord, _columns())
    batch.frame.replace_column(batch.frame.get_column_index("label"), pl.Series("label", [None] * 3, dtype=pl.Int64))
    with pytest.raises(ValueError, match="'label' .* must not hold nulls"):
        backend.write_batches([batch])
    assert backend.list_tables() == []


def test_backends_that_do_not_implement_batches_raise() -> None:
    class _AggregateOnly(StorageBackend):
        pass

    with pytest.raises(NotImplementedError, match="_AggregateOnly cannot write record batches"):
        _AggregateOnly().write_batches([RecordBatch.from_columns(PerDatumRecord, _columns())])


# --- constraints and validators ----------------------------------------------


class _Bounded(PerExampleRecord, table_name="batch_bounded"):
    score: float = Field(ge=0, le=1)


class _Finite(PerExampleRecord, table_name="batch_finite"):
    score: float = Field(allow_inf_nan=False)


class _OptionalConstrained(PerExampleRecord, table_name="batch_optional_constrained"):
    score: Annotated[float, Field(ge=0)] | None = None


class _FiniteByConfig(PerExampleRecord, table_name="batch_finite_by_config"):
    model_config = pydantic.ConfigDict(allow_inf_nan=False)
    score: float


class _Colour(enum.StrEnum):
    RED = "red"


class _Enumerated(PerExampleRecord, table_name="batch_enumerated"):
    colour: _Colour


class _DataDefault(PerExampleRecord, table_name="batch_data_default"):
    label: int = Field(default_factory=lambda data: data["datum_index"])


class _FieldValidated(PerExampleRecord, table_name="batch_field_validated"):
    label: int

    @pydantic.field_validator("label")
    @classmethod
    def _small(cls, label: int) -> int:
        if label > 10:
            raise ValueError("too large")
        return label


class _ModelValidated(PerExampleRecord, table_name="batch_model_validated"):
    low: float
    high: float

    @pydantic.model_validator(mode="after")
    def _ordered(self) -> "_ModelValidated":
        if self.low > self.high:
            raise ValueError("low > high")
        return self


@pytest.mark.parametrize(
    ("record_type", "match"),
    [
        (_Bounded, "field 'score' declares"),
        (_Finite, "field 'score' declares"),
        (_OptionalConstrained, "field 'score' declares"),
        (_FiniteByConfig, r"model_config sets \['allow_inf_nan'\]"),
        (_Enumerated, "field 'colour' is an Enum"),
        (_DataDefault, "field 'label' has a default factory that depends on the other fields"),
        (_FieldValidated, r"field validators \['_small'\]"),
        (_ModelValidated, r"model validators \['_ordered'\]"),
        (RunVersionRecord, "field validators"),
    ],
)
def test_batches_refuse_records_with_constraints_or_validators(record_type: type[BaseRecord], match: str) -> None:
    columns = {**_columns_minimal(), "score": [-1.0], "label": [99], "low": [2.0], "high": [1.0], "colour": ["blue"]}
    columns = {name: value for name, value in columns.items() if name in record_type.model_fields}
    with pytest.raises(TypeError, match=match):
        RecordBatch.from_columns(record_type, columns)


def test_constrained_records_still_validate_one_by_one() -> None:
    with pytest.raises(pydantic.ValidationError):
        _Bounded(run_uid="r", datum_index=0, datum_id="d", datum_id_scheme="index", score=-1.0)
    with pytest.raises(pydantic.ValidationError):
        RunVersionRecord(run_uid="r", kind="other", name="dataeval", version="1")
    assert RunVersionRecord(run_uid="r", kind="library", name="dataeval", version="1").kind == "library"


def test_every_per_example_record_supports_batches() -> None:
    import checkmaite.core.image_classification
    import checkmaite.core.object_detection  # noqa: F401 - defines the tasks' per-example metrics
    from checkmaite.core._common.per_example_evaluation import (
        _METRICS_BY_TASK,
        DatumFactorRecord,
        MaiteEvaluationDatumRecord,
    )

    records = [DatumFactorRecord, *(record for metric in _METRICS_BY_TASK.values() for record in metric.records)]
    assert {record.table_name for record in records} == {
        "datum_factors",
        "maite_evaluation_ic_per_datum",
        "maite_evaluation_od_per_datum",
        "maite_evaluation_od_per_box",
    }
    for record_type in (PerDatumRecord, MaiteEvaluationDatumRecord, *records):
        RecordBatch(record_type, pl.DataFrame(schema=record_type.polars_schema()))


# --- fixed vocabularies --------------------------------------------------------


class _Labelled(PerExampleRecord, table_name="batch_labelled"):
    split: Literal["train", "val"]
    note: Literal["a", "b"] | None = None


def test_literal_fields_are_strings_checked_in_both_paths() -> None:
    assert _Labelled.polars_schema()["split"] == pl.String()
    batch = RecordBatch.from_columns(
        _Labelled, {**_columns_minimal(), "datum_index": [0], "split": pl.Series(["val"]), "note": [None]}
    )
    assert batch.frame["split"].to_list() == ["val"]
    with pytest.raises(ValueError, match=r"holds 1 distinct values .* \['test'\]; .* one of \['train', 'val'\]"):
        RecordBatch.from_columns(_Labelled, {**_columns_minimal(), "split": ["test"]})
    with pytest.raises(ValueError, match="'c'"):
        RecordBatch.from_columns(_Labelled, {**_columns_minimal(), "split": "train", "note": "c"})
    with pytest.raises(pydantic.ValidationError):
        _Labelled(run_uid="r", datum_index=0, datum_id="d", datum_id_scheme="index", split="test")
    # A frame built directly is checked too, since its String column could hold any value.
    frame = batch.frame.with_columns(pl.lit("test").alias("split"))
    with pytest.raises(ValueError, match=r"\['test'\]; .* one of \['train', 'val'\]"):
        RecordBatch(_Labelled, frame)


def test_enum_errors_show_a_count_and_a_sample() -> None:
    split = [f"bad-{i:05d}" for i in range(10_000)]
    with pytest.raises(ValueError) as error:
        RecordBatch.from_columns(
            _Labelled, {**_columns_minimal(), "datum_index": range(10_000), "datum_id": "d", "split": split}
        )
    message = str(error.value)
    assert "holds 10000 distinct values" in message
    assert len(message) < 300


def test_record_path_rejects_unknown_scheme() -> None:
    with pytest.raises(ValueError, match="datum_id_scheme"):
        PerDatumRecord(
            run_uid="r",
            datum_index=0,
            datum_id="d",
            datum_id_scheme="x",
            dataset_id="ds",
            correct=True,
            score=None,
            label=0,
        )


def test_abstract_record_base_names_no_table() -> None:
    assert "table_name" not in PerExampleRecord.__dict__
    with pytest.raises(TypeError, match="table_name"):

        class _Missing(PerExampleRecord):
            value: int


# --- backend -----------------------------------------------------------------


@pytest.fixture
def backend(tmp_path) -> ParquetBackend:
    return ParquetBackend(str(tmp_path / "store"))


def test_write_batches_is_idempotent_by_run_uid(backend: ParquetBackend) -> None:
    backend.write_batches([RecordBatch.from_columns(PerDatumRecord, _columns())])
    backend.write_batches([RecordBatch.from_columns(PerDatumRecord, _columns())])
    backend.write_batches([RecordBatch.from_columns(PerDatumRecord, _columns("run-2", n=2))])

    counts = backend.query_sql("SELECT run_uid, COUNT(*) AS n FROM batch_per_datum GROUP BY run_uid ORDER BY run_uid")
    assert counts.rows() == [("run-1", 3), ("run-2", 2)]


def test_write_batches_combines_batches_of_a_table(backend: ParquetBackend) -> None:
    backend.write_batches(
        [
            RecordBatch.from_columns(PerDatumRecord, _columns("run-1")),
            RecordBatch.from_columns(PerDatumRecord, _columns("run-2")),
        ]
    )
    assert len(list((backend.path / "batch_per_datum").glob("*.parquet"))) == 1


def test_write_batches_rejects_batches_of_a_table_with_different_schemas(backend: ParquetBackend) -> None:
    # A table has one record class, so only a class redefined with other fields, as
    # on a module reload, gives batches of one table different schemas.
    class _Versioned(PerExampleRecord, table_name="batch_versioned"):
        pass

    first = RecordBatch.from_columns(_Versioned, _columns_minimal())

    class _Versioned(PerExampleRecord, table_name="batch_versioned"):
        margin: float

    second = RecordBatch.from_columns(_Versioned, {**_columns_minimal(), "margin": [0.5]})
    with pytest.raises(TypeError, match="Batches for table 'batch_versioned' have different schemas"):
        backend.write_batches([first, second])
    assert backend.list_tables() == []


class _Ranked(PerExampleRecord, table_name="batch_ranked"):
    # Declared out of alphabetical order, so a sort by declared order would give "low", "high".
    level: Literal["low", "high"]


def test_queries_sort_literal_columns_alphabetically(backend: ParquetBackend) -> None:
    columns = {**_columns_minimal(), "datum_index": [0, 1], "datum_id": "d", "level": ["low", "high"]}
    backend.write_batches([RecordBatch.from_columns(_Ranked, columns)])
    rows = backend.query_sql("SELECT level FROM batch_ranked ORDER BY level")
    assert rows["level"].to_list() == ["high", "low"]


def test_per_example_tables_are_not_payload_tables(backend: ParquetBackend) -> None:
    backend.write_batches([RecordBatch.from_columns(PerDatumRecord, _columns())])
    with pytest.raises(ValueError, match="not found"):
        backend.get_run_uri("run-1")

    receipt = backend.write_with_receipt(
        [
            AggregateRecord(run_uid="run-1", dataset_id="ds", accuracy=0.5),
            RunRecord(
                run_uid="run-1",
                capability_id="cap",
                capability_table="batch_aggregate",
                entity_type="dataset",
                entity_id="ds",
            ),
        ]
    )
    assert receipt.resolve_run_uri("run-1") == backend.get_run_uri("run-1")
    assert "/batch_aggregate/" in backend.get_run_uri("run-1")


@pytest.mark.parametrize("base", [BaseRecord, PerExampleRecord])
@pytest.mark.parametrize("table", ["runs", "run_versions", "class_labels", "RUNS", "Run_Versions", "Class_Labels"])
def test_record_classes_cannot_use_the_store_tables(base: type[BaseRecord], table: str) -> None:
    with pytest.raises(TypeError, match="the analytics store fills that table itself"):

        class _Fake(base, table_name=table):
            pass


def _columns_minimal() -> dict[str, Any]:
    return {"run_uid": "r", "datum_index": [0], "datum_id": ["d"], "datum_id_scheme": "index"}


# --- column types after a round trip -------------------------------------------


def test_string_columns_are_stored_as_text(backend: ParquetBackend) -> None:
    stored_schema = PerDatumRecord.polars_schema()
    # Batches of one table built separately are combined into one file.
    backend.write_batches(
        [
            RecordBatch.from_columns(PerDatumRecord, _columns("run-1")),
            RecordBatch.from_columns(PerDatumRecord, {**_columns("run-2", n=2), "datum_id_scheme": "content"}),
        ]
    )
    # A later run, and a repeat of run-1, which is a no-op.
    backend.write_batches([RecordBatch.from_columns(PerDatumRecord, _columns("run-3", n=1))])
    backend.write_batches([RecordBatch.from_columns(PerDatumRecord, _columns("run-1"))])

    files = sorted((backend.path / "batch_per_datum").glob("*.parquet"), key=str)
    assert len(files) == 2
    for file in files:
        assert dict(pl.read_parquet_schema(str(file))) == stored_schema
    assert backend.describe_table("batch_per_datum")["run_uid"] == "String"
    assert backend.describe_table("batch_per_datum")["datum_id_scheme"] == "String"

    # SQL sees plain strings: they compare, group and join with the string columns of other tables.
    rows = backend.query_sql(
        """
        SELECT p.run_uid, p.datum_id_scheme, COUNT(*) AS n, MIN(p.datum_id) AS first
        FROM batch_per_datum p
        GROUP BY p.run_uid, p.datum_id_scheme
        ORDER BY p.run_uid
        """
    )
    assert rows.schema["run_uid"] == pl.String
    assert rows.schema["datum_id_scheme"] == pl.String
    assert rows.rows() == [
        ("run-1", "metadata", 3, "d0"),
        ("run-2", "content", 2, "d0"),
        ("run-3", "metadata", 1, "d0"),
    ]

    backend.write_with_receipt([AggregateRecord(run_uid="run-2", dataset_id="ds", accuracy=0.5)])
    joined = backend.query_sql(
        """
        SELECT a.accuracy, p.datum_id, p.datum_id_scheme
        FROM batch_per_datum p JOIN batch_aggregate a ON p.run_uid = a.run_uid
        WHERE p.datum_id_scheme = 'content' AND p.datum_id IN ('d1', 'd9')
        """
    )
    assert joined.rows() == [(0.5, "d1", "content")]
    self_join = backend.query_sql(
        """
        SELECT a.run_uid AS a_run, b.run_uid AS b_run, a.datum_id
        FROM batch_per_datum a
        JOIN batch_per_datum b ON a.datum_id = b.datum_id AND a.datum_id_scheme = b.datum_id_scheme
        WHERE a.run_uid < b.run_uid
        """
    )
    assert self_join.rows() == [("run-1", "run-3", "d0")]


def test_a_literal_can_gain_a_value_in_a_later_release(backend: ParquetBackend) -> None:
    class _Outcome(PerExampleRecord, table_name="batch_outcome"):
        outcome: Literal["a", "b"]

    columns = {**_columns_minimal(), "datum_index": [0, 1], "datum_id": ["d0", "d1"]}
    backend.write_batches([RecordBatch.from_columns(_Outcome, {**columns, "run_uid": "r1", "outcome": ["a", "b"]})])

    # A later release adds a value; redefining the class in the same module replaces it.
    class _Outcome(PerExampleRecord, table_name="batch_outcome"):
        outcome: Literal["a", "b", "c"]

    backend.write_batches([RecordBatch.from_columns(_Outcome, {**columns, "run_uid": "r2", "outcome": ["c", "a"]})])

    rows = backend.query_sql("SELECT run_uid, outcome FROM batch_outcome ORDER BY run_uid, datum_index")
    assert rows.schema["outcome"] == pl.String
    assert rows.rows() == [("r1", "a"), ("r1", "b"), ("r2", "c"), ("r2", "a")]
    assert backend.describe_table("batch_outcome")["outcome"] == "String"


# --- store -------------------------------------------------------------------


class BatchOutputs(CapabilityOutputsBase):
    n: int


class BatchRun(CapabilityRunBase[CapabilityConfigBase, BatchOutputs]):
    def extract(self) -> list[BaseRecord]:
        # The aggregate of the per-example rows, so the two tables can be compared.
        correct = _columns(self.run_uid, n=self.outputs.n)["correct"]
        accuracy = float(np.mean(correct)) if len(correct) else 0.0
        return [AggregateRecord(run_uid=self.run_uid, dataset_id="ds", accuracy=accuracy)]

    def extract_per_example(self) -> list[RecordBatch]:
        return [RecordBatch.from_columns(PerDatumRecord, _columns(self.run_uid, n=self.outputs.n))]


def _run(n: int = 3, run_type: "type[BatchRun] | None" = None) -> BatchRun:
    return (run_type or BatchRun)(
        capability_id="batch-capability",
        config=CapabilityConfigBase(),
        dataset_metadata=[{"id": "ds"}],
        model_metadata=[],
        metric_metadata=[],
        outputs=BatchOutputs(n=n),
    )


def test_store_writes_per_example_tables_beside_the_aggregate(tmp_path) -> None:
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    run = _run()
    receipt = store.write_with_receipt([run])
    store.write([run])

    assert {"batch_aggregate", "batch_per_datum", "runs"} <= set(store.list_tables())
    assert receipt.resolve_run_uri(run.run_uid) == store.get_run_uri(run.run_uid)
    _assert_aggregate_matches_details(store, run)


def _assert_aggregate_matches_details(store: AnalyticsStore, run: BatchRun) -> None:
    """The stored aggregate is a GROUP BY over the stored per-example rows, each written once."""
    joined = store.query_sql(
        """
        SELECT a.accuracy, d.n, d.accuracy AS detail_accuracy
        FROM batch_aggregate a
        JOIN (SELECT run_uid, COUNT(*) AS n, AVG(CAST(correct AS DOUBLE)) AS accuracy
              FROM batch_per_datum GROUP BY run_uid) d ON a.run_uid = d.run_uid
        """
    )
    assert joined.rows() == [(pytest.approx(2 / 3), 3, pytest.approx(2 / 3))]
    rows = store.query_sql("SELECT datum_index FROM batch_per_datum ORDER BY datum_index")
    assert rows["datum_index"].to_list() == [0, 1, 2]
    assert "/batch_aggregate/" in store.get_run_uri(run.run_uid)


class _FailingBatches(ParquetBackend):
    """Fails its first ``write_batches`` call, as an interrupted write would."""

    failures = 1

    def write_batches(self, batches) -> None:  # type: ignore[no-untyped-def]
        if self.failures:
            self.failures -= 1
            raise OSError("interrupted")
        super().write_batches(batches)


def test_an_interrupted_write_is_completed_by_writing_again(tmp_path) -> None:
    store = AnalyticsStore(_FailingBatches(str(tmp_path / "store")))
    run = _run()
    with pytest.raises(OSError, match="interrupted"):
        store.write([run])
    assert "batch_per_datum" not in store.list_tables()

    store.write([run])
    store.write([run])
    _assert_aggregate_matches_details(store, run)


class _NoExtractionRun(BatchRun):
    def extract_per_example(self) -> list[RecordBatch]:
        raise AssertionError("extract_per_example() must not be called with per_example=False")


def test_store_can_skip_per_example_tables(tmp_path) -> None:
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    run = _run(run_type=_NoExtractionRun)
    store.write([run], per_example=False)
    assert "batch_per_datum" not in store.list_tables()
    assert "batch_aggregate" in store.list_tables()


class _OtherPerDatumRecord(PerExampleRecord, table_name="batch_other_per_datum"):
    margin: float


class _TwoTablesRun(BatchRun):
    def extract_per_example(self) -> list[RecordBatch]:
        other = {**_columns_minimal(), "run_uid": self.run_uid, "margin": [0.25]}
        return [*super().extract_per_example(), RecordBatch.from_columns(_OtherPerDatumRecord, other)]


def test_store_writes_every_per_example_table_of_a_run(tmp_path) -> None:
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    run = _run(run_type=_TwoTablesRun)
    store.write([run])
    assert store.query_sql("SELECT COUNT(*) AS n FROM batch_per_datum")["n"].item() == 3
    assert store.query_sql("SELECT margin FROM batch_other_per_datum")["margin"].to_list() == [0.25]


class _WrongOwnerRun(BatchRun):
    def extract_per_example(self) -> list[RecordBatch]:
        return [RecordBatch.from_columns(PerDatumRecord, _columns("another-run"))]


class _InvalidLiteralRun(BatchRun):
    def extract_per_example(self) -> list[RecordBatch]:
        return [RecordBatch.from_columns(PerDatumRecord, {**_columns(self.run_uid), "datum_id_scheme": "bogus"})]


class _AggregateBatchRun(BatchRun):
    def extract_per_example(self) -> list[RecordBatch]:
        columns = {"run_uid": self.run_uid, "dataset_id": "ds", "accuracy": [1.0]}
        return [RecordBatch.from_columns(AggregateRecord, columns)]


@pytest.mark.parametrize(
    ("run_type", "error", "match"),
    [
        (_WrongOwnerRun, ValueError, r"labelled with run_uid \['another-run'\]"),
        (_AggregateBatchRun, TypeError, "PerExampleRecord or DatasetRecord tables"),
        (_InvalidLiteralRun, ValueError, r"distinct values that are not allowed, such as \['bogus'\]"),
    ],
)
def test_store_rejects_batches_that_are_not_the_runs_own(
    tmp_path, run_type: type[BatchRun], error: type[Exception], match: str
) -> None:
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    run = _run(run_type=run_type)
    with pytest.raises(error, match=match):
        store.write([run])
    # Batches are checked before anything is written, so not even the aggregate rows are.
    assert store.list_tables() == []


def test_store_writes_a_run_passed_twice_in_one_call_once(tmp_path) -> None:
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    store.write([_run(), _run()])
    rows = store.query_sql("SELECT datum_index FROM batch_per_datum ORDER BY datum_index")
    assert rows["datum_index"].to_list() == [0, 1, 2]


def test_store_skips_empty_batches(tmp_path) -> None:
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    store.write([_run(n=0)])
    assert "batch_per_datum" not in store.list_tables()


class _NoPerExampleRun(CapabilityRunBase[CapabilityConfigBase, BatchOutputs]):
    def extract(self) -> list[BaseRecord]:
        return [AggregateRecord(run_uid=self.run_uid, dataset_id="ds", accuracy=0.5)]


class _NoAggregateRun(BatchRun):
    def extract(self) -> list[BaseRecord]:
        return []


def test_per_example_tables_of_a_run_without_runs_rows_are_not_written(tmp_path) -> None:
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    orphan = _NoAggregateRun(
        capability_id="no-aggregate",
        config=CapabilityConfigBase(),
        dataset_metadata=[{"id": "ds"}],
        model_metadata=[],
        metric_metadata=[],
        outputs=BatchOutputs(n=3),
    )
    with pytest.warns(UserWarning, match=f"Per-example tables of run '{orphan.run_uid}' .* were not written"):
        store.write([orphan, _run()])
    rows = store.query_sql("SELECT DISTINCT run_uid FROM batch_per_datum")
    assert rows["run_uid"].to_list() == [_run().run_uid]


# --- dataset tables ----------------------------------------------------


class _DatasetFact(DatasetRecord, table_name="batch_dataset_facts"):
    """A fact about a dataset's datums, the same in every run on the dataset."""

    dedupe_key = ("dataset_id", "datum_index", "fact")

    fact: str
    value: str


def _facts(dataset_id: str = "ds", rows: tuple[tuple[int, str, str], ...] = ()) -> RecordBatch:
    return RecordBatch.from_columns(
        _DatasetFact,
        {
            "dataset_id": dataset_id,
            "datum_index": [index for index, _, _ in rows],
            "datum_id": [f"d{index}" for index, _, _ in rows],
            "datum_id_scheme": "index",
            "fact": [fact for _, fact, _ in rows],
            "value": [value for _, _, value in rows],
        },
    )


def _stored_facts(backend: ParquetBackend) -> list[tuple[str, int, str, str]]:
    return backend.query_sql(
        "SELECT dataset_id, datum_index, fact, value FROM batch_dataset_facts "
        "ORDER BY dataset_id, datum_index, fact, value"
    ).rows()


def test_records_are_deduplicated_by_run_unless_they_are_dataset_tables() -> None:
    assert BaseRecord.dedupe_key == ("run_uid",)
    assert PerDatumRecord.dedupe_key == ("run_uid",)
    assert RunRecord.dedupe_key == RunVersionRecord.dedupe_key == ("run_uid",)
    assert DatasetRecord.dedupe_key == ("dataset_id", "datum_index")
    assert _DatasetFact.dedupe_key == ("dataset_id", "datum_index", "fact")


def test_a_dataset_table_has_no_run_uid() -> None:
    columns = list(_DatasetFact.polars_schema())
    assert columns == ["dataset_id", "datum_index", "datum_id", "datum_id_scheme", "created_at", "fact", "value"]
    with pytest.raises(pydantic.ValidationError, match="run_uid"):
        _DatasetFact(
            run_uid="r", dataset_id="ds", datum_index=0, datum_id="d0", datum_id_scheme="index", fact="f", value="v"
        )  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="Unknown columns .*'run_uid'"):
        RecordBatch.from_columns(_DatasetFact, {**_facts(rows=((0, "f", "v"),)).frame.to_dict(), "run_uid": "r"})


@pytest.mark.parametrize("key", [(), ("no_such_column",), ("dataset_id", "dataset_id"), ["dataset_id"]])
def test_a_dedupe_key_must_name_distinct_fields(key: Any) -> None:
    with pytest.raises(TypeError, match="dedupe_key must be a non-empty tuple of distinct field names"):

        class _BadKey(DatasetRecord, table_name="batch_bad_key"):
            dedupe_key = key


def test_only_a_dataset_table_declares_another_dedupe_key() -> None:
    with pytest.raises(TypeError, match=r"dedupe_key must be \('run_uid',\).*Only a DatasetRecord"):

        class _PerExampleKey(PerExampleRecord, table_name="batch_per_example_key"):
            dedupe_key = ("datum_index",)

    with pytest.raises(TypeError, match=r"dedupe_key must be \('run_uid',\)"):

        class _PayloadKey(BaseRecord, table_name="batch_payload_key"):
            dedupe_key = ("run_uid", "dataset_id")
            dataset_id: str


@pytest.mark.parametrize("key", [("dataset_id",), ("datum_index", "fact")])
def test_a_dataset_table_key_names_the_dataset_and_datum(key: tuple[str, ...]) -> None:
    with pytest.raises(TypeError, match="must include 'dataset_id' and 'datum_index'"):

        class _NoDatumKey(DatasetRecord, table_name="batch_no_datum_key"):
            dedupe_key = key
            fact: str


def test_a_dataset_table_cannot_declare_run_uid() -> None:
    with pytest.raises(TypeError, match="cannot have a 'run_uid' field"):

        class _WithRunUid(DatasetRecord, table_name="batch_with_run_uid"):
            run_uid: str

    assert "batch_with_run_uid" not in _TABLE_OWNERS


def test_a_dataset_table_key_cannot_be_null() -> None:
    with pytest.raises(TypeError, match=r"dedupe_key fields \['fact'\] accept None"):

        class _NullableKey(DatasetRecord, table_name="batch_nullable_key"):
            dedupe_key = ("dataset_id", "datum_index", "fact")
            fact: str | None


def test_a_record_class_subclasses_base_record_or_dataset_record() -> None:
    with pytest.raises(TypeError, match="must subclass BaseRecord or DatasetRecord"):

        class _Bare(TableRecord, table_name="batch_bare"):
            value: int


def test_a_dataset_table_keeps_the_first_rows_of_each_key_across_writes(backend: ParquetBackend) -> None:
    backend.write_batches([_facts(rows=((0, "weather", "rain"), (1, "weather", "sun")))])
    # A later run on the same dataset adds only keys not yet stored, whatever its values.
    backend.write_batches([_facts(rows=((0, "weather", "snow"), (0, "time", "day"), (2, "weather", "fog")))])
    # Another dataset's datums are other rows, even at the same index.
    backend.write_batches([_facts(dataset_id="other", rows=((0, "weather", "hail"),))])

    assert _stored_facts(backend) == [
        ("ds", 0, "time", "day"),
        ("ds", 0, "weather", "rain"),
        ("ds", 1, "weather", "sun"),
        ("ds", 2, "weather", "fog"),
        ("other", 0, "weather", "hail"),
    ]
    # Writing everything again adds nothing.
    backend.write_batches([_facts(rows=((0, "weather", "x"), (1, "weather", "x"), (2, "weather", "x")))])
    assert len(_stored_facts(backend)) == 5


def test_a_dataset_table_keeps_the_first_batchs_rows_of_each_key_within_a_write(
    backend: ParquetBackend,
) -> None:
    backend.write_batches(
        [
            _facts(rows=((0, "weather", "rain"), (1, "weather", "sun"))),
            _facts(rows=((0, "weather", "snow"), (2, "weather", "fog"))),
        ]
    )
    assert _stored_facts(backend) == [
        ("ds", 0, "weather", "rain"),
        ("ds", 1, "weather", "sun"),
        ("ds", 2, "weather", "fog"),
    ]


def test_a_batch_keeps_all_its_rows_of_a_key(backend: ParquetBackend) -> None:
    # Within a write, rows of a key are kept by batch, so one run's repeated key is not cut to one row.
    backend.write_batches([_facts(rows=((0, "weather", "rain"), (0, "weather", "wet")))])
    backend.write_batches([_facts(rows=((0, "weather", "snow"),))])
    assert _stored_facts(backend) == [("ds", 0, "weather", "rain"), ("ds", 0, "weather", "wet")]


class _SplitFactsRun(BatchRun):
    def extract_per_example(self) -> list[RecordBatch]:
        rows = ((0, "weather", "rain"), (0, "weather", "wet"))
        return [*super().extract_per_example(), _facts(rows=rows[:1]), _facts(rows=rows[1:])]


def test_a_runs_rows_are_kept_however_it_splits_them_into_batches(tmp_path) -> None:
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    store.write([_run(run_type=_SplitFactsRun)])
    assert store.query_sql("SELECT value FROM batch_dataset_facts ORDER BY value").rows() == [("rain",), ("wet",)]


class _FactsRun(BatchRun):
    def extract_per_example(self) -> list[RecordBatch]:
        return [*super().extract_per_example(), _facts(rows=((0, "weather", self.capability_id),))]


def test_dataset_table_rows_are_written_once_per_dataset_by_the_first_run(tmp_path) -> None:
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    first, second, third = (
        _FactsRun(
            capability_id=capability_id,
            config=CapabilityConfigBase(),
            dataset_metadata=[{"id": "ds"}],
            model_metadata=[],
            metric_metadata=[],
            outputs=BatchOutputs(n=3),
        )
        for capability_id in ("first", "second", "third")
    )
    receipt = store.write_with_receipt([first, second])
    store.write([third])

    facts = store.query_sql("SELECT value FROM batch_dataset_facts")
    assert facts.rows() == [("first",)]
    # Every run still has its own per-example rows, and its payload is its aggregate table.
    runs = store.query_sql("SELECT DISTINCT run_uid FROM batch_per_datum")["run_uid"].to_list()
    assert sorted(runs) == sorted([first.run_uid, second.run_uid, third.run_uid])
    assert set(receipt.run_table_files[first.run_uid]) == {"batch_aggregate"}
    assert "/batch_aggregate/" in store.get_run_uri(first.run_uid)


class _OtherDatasetFactsRun(BatchRun):
    def extract_per_example(self) -> list[RecordBatch]:
        return [*super().extract_per_example(), _facts(dataset_id="not-the-runs", rows=((0, "weather", "x"),))]


def test_a_run_writes_dataset_table_rows_only_for_its_own_datasets(tmp_path) -> None:
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    with pytest.raises(ValueError, match=r"for datasets \['not-the-runs'\], which the run did not use"):
        store.write([_run(run_type=_OtherDatasetFactsRun)])
    assert store.list_tables() == []


class _DatasetPayloadRun(BatchRun):
    def extract(self) -> list[BaseRecord]:
        facts = _DatasetFact(
            dataset_id="ds", datum_index=0, datum_id="d0", datum_id_scheme="index", fact="f", value="v"
        )
        return [*super().extract(), facts]  # type: ignore[list-item]


def test_extract_cannot_return_dataset_table_rows(tmp_path) -> None:
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    with pytest.raises(TypeError, match=r"extract\(\) must return BaseRecord rows, got \['_DatasetFact'\]"):
        store.write([_run(run_type=_DatasetPayloadRun)])
    assert store.list_tables() == []
