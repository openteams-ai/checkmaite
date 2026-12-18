from pathlib import Path

import polars as pl
import pytest
from fsspec import AbstractFileSystem
from fsspec.implementations.local import LocalFileSystem
from fsspec.implementations.memory import MemoryFileSystem

from checkmaite.core.analytics_store._schema import BaseRecord, RunRecord
from checkmaite.core.analytics_store._storage import StorageWriteReceipt
from checkmaite.core.analytics_store._storage._parquet import (
    _OBJECT_STORE_PROTOCOLS,
    ParquetBackend,
    _is_object_store,
)


class MetricRecord(BaseRecord, table_name="metrics"):
    dataset_id: str
    metric_name: str
    metric_value: float


class CleaningRecord(BaseRecord, table_name="cleaning"):
    dataset_id: str
    duplicate_count: int
    outlier_ratio: float
    note: str | None = None


@pytest.fixture
def backend(tmp_path) -> ParquetBackend:
    return ParquetBackend(str(tmp_path / "store"))


def _metric(
    run_uid: str = "abc123", dataset_id: str = "ds1", name: str = "accuracy", value: float = 0.95
) -> MetricRecord:
    return MetricRecord(run_uid=run_uid, dataset_id=dataset_id, metric_name=name, metric_value=value)


def _run_row(run_uid: str = "abc123", table: str = "metrics") -> RunRecord:
    """The ``runs`` row that names ``table`` as the run's payload table, as AnalyticsStore writes it."""
    return RunRecord(
        run_uid=run_uid, capability_id="cap1", capability_table=table, entity_type="dataset", entity_id="ds1"
    )


def _cleaning(run_uid: str = "abc123", dataset_id: str = "ds1", dup: int = 5, ratio: float = 0.1) -> CleaningRecord:
    return CleaningRecord(run_uid=run_uid, dataset_id=dataset_id, duplicate_count=dup, outlier_ratio=ratio)


def test_write_and_query_single_table(backend: ParquetBackend) -> None:
    backend.write([_metric(), _metric(run_uid="def456", value=0.88)])

    result = backend.query_sql("SELECT * FROM metrics ORDER BY metric_value")
    assert result.shape[0] == 2
    assert result["metric_value"].to_list() == [0.88, 0.95]


def test_write_and_query_multiple_tables(backend: ParquetBackend) -> None:
    backend.write([_metric(), _cleaning()])

    result_m = backend.query_sql("SELECT * FROM metrics")
    result_c = backend.query_sql("SELECT * FROM cleaning")
    assert result_m.shape[0] == 1
    assert result_c.shape[0] == 1
    assert result_c["duplicate_count"].to_list() == [5]


def test_cross_table_join(backend: ParquetBackend) -> None:
    backend.write(
        [
            _metric(run_uid="r1", dataset_id="ds1", value=0.9),
            _metric(run_uid="r2", dataset_id="ds2", value=0.8),
            _cleaning(run_uid="r1", dataset_id="ds1", dup=3),
            _cleaning(run_uid="r2", dataset_id="ds2", dup=10),
        ]
    )

    result = backend.query_sql("""
        SELECT m.metric_value, c.duplicate_count
        FROM metrics m
        JOIN cleaning c ON m.dataset_id = c.dataset_id
        ORDER BY m.metric_value
    """)
    assert result.shape[0] == 2
    assert result["duplicate_count"].to_list() == [10, 3]


def test_write_across_multiple_calls(backend: ParquetBackend) -> None:
    """Data from separate write() calls is visible in a single query."""
    backend.write([_metric(run_uid="r1", value=0.9)])
    backend.write([_metric(run_uid="r2", value=0.8)])

    result = backend.query_sql("SELECT * FROM metrics")
    assert result.shape[0] == 2


def test_sql_filtering(backend: ParquetBackend) -> None:
    backend.write(
        [
            _metric(run_uid="r1", name="accuracy", value=0.9),
            _metric(run_uid="r2", name="precision", value=0.85),
            _metric(run_uid="r3", name="accuracy", value=0.7),
        ]
    )

    result = backend.query_sql("SELECT * FROM metrics WHERE metric_name = 'accuracy'")
    assert result.shape[0] == 2


def test_sql_aggregation(backend: ParquetBackend) -> None:
    backend.write(
        [
            _metric(run_uid="r1", name="accuracy", value=0.9),
            _metric(run_uid="r2", name="accuracy", value=0.8),
        ]
    )

    result = backend.query_sql("SELECT AVG(metric_value) AS avg_val FROM metrics")
    assert abs(result["avg_val"][0] - 0.85) < 1e-9


def test_run_records_queryable(backend: ParquetBackend) -> None:
    """RunRecord (now a BaseRecord subclass) writes to the runs table and is queryable."""
    run_rec = RunRecord(
        run_uid="r1",
        capability_id="cap1",
        capability_table="metrics",
        entity_type="dataset",
        entity_id="ds1",
    )
    backend.write([_metric(run_uid="r1"), run_rec])

    result = backend.query_sql("""
        SELECT m.metric_value, r.capability_id, r.entity_type, r.entity_id
        FROM metrics m
        JOIN runs r ON m.run_uid = r.run_uid
        WHERE r.entity_id = 'ds1'
    """)
    assert result.shape[0] == 1
    assert result["metric_value"][0] == 0.95
    assert result["capability_id"][0] == "cap1"
    assert result["entity_type"][0] == "dataset"
    assert result["entity_id"][0] == "ds1"


def test_datetime_preserved(backend: ParquetBackend) -> None:
    """created_at should survive write → read as a datetime, not a string."""
    backend.write([_metric()])

    result = backend.query_sql("SELECT created_at FROM metrics")
    assert result.dtypes[0] == pl.Datetime or result.dtypes[0].is_(pl.Datetime)


def test_runs_table_deduplicates_same_mapping_across_writes(backend: ParquetBackend) -> None:
    dataset_row = RunRecord(
        run_uid="same",
        capability_id="cap1",
        capability_table="metrics",
        entity_type="dataset",
        entity_id="ds1",
    )

    backend.write([dataset_row])
    backend.write([dataset_row])

    result = backend.query_sql("SELECT run_uid, entity_type, entity_id FROM runs")
    assert result.shape[0] == 1


def test_runs_table_preserves_distinct_run_events_for_same_mapping(backend: ParquetBackend) -> None:
    first = RunRecord(
        run_uid="same",
        capability_id="cap1",
        capability_table="metrics",
        entity_type="dataset",
        entity_id="ds1",
        run_event_id="invoke-1",
    )
    second = RunRecord(
        run_uid="same",
        capability_id="cap1",
        capability_table="metrics",
        entity_type="dataset",
        entity_id="ds1",
        run_event_id="invoke-2",
    )

    backend.write([first])
    backend.write([second])

    result = backend.query_sql("SELECT run_event_id FROM runs ORDER BY run_event_id")
    assert result["run_event_id"].to_list() == ["invoke-1", "invoke-2"]


def test_runs_table_preserves_explicit_run_event_after_default_mapping(backend: ParquetBackend) -> None:
    default_event = RunRecord(
        run_uid="same",
        capability_id="cap1",
        capability_table="metrics",
        entity_type="dataset",
        entity_id="ds1",
    )
    explicit_event = RunRecord(
        run_uid="same",
        capability_id="cap1",
        capability_table="metrics",
        entity_type="dataset",
        entity_id="ds1",
        run_event_id="invoke-1",
    )

    backend.write([default_event])
    backend.write([explicit_event])

    result = backend.query_sql("SELECT run_event_id FROM runs ORDER BY run_event_id")
    assert result["run_event_id"].to_list() == ["invoke-1", None]


def test_runs_table_drops_default_mapping_after_explicit_run_event(backend: ParquetBackend) -> None:
    explicit_event = RunRecord(
        run_uid="same",
        capability_id="cap1",
        capability_table="metrics",
        entity_type="dataset",
        entity_id="ds1",
        run_event_id="invoke-1",
    )
    default_event = RunRecord(
        run_uid="same",
        capability_id="cap1",
        capability_table="metrics",
        entity_type="dataset",
        entity_id="ds1",
    )

    backend.write([explicit_event])
    backend.write([default_event])

    result = backend.query_sql("SELECT run_event_id FROM runs")
    assert result["run_event_id"].to_list() == ["invoke-1"]


def test_runs_table_preserves_distinct_mappings_for_same_run_uid(backend: ParquetBackend) -> None:
    dataset_row = RunRecord(
        run_uid="same",
        capability_id="cap1",
        capability_table="metrics",
        entity_type="dataset",
        entity_id="ds1",
    )
    model_row = RunRecord(
        run_uid="same",
        capability_id="cap1",
        capability_table="metrics",
        entity_type="model",
        entity_id="m1",
    )

    backend.write([dataset_row])
    backend.write([model_row])

    result = backend.query_sql("SELECT entity_type, entity_id FROM runs ORDER BY entity_type")
    assert result.shape[0] == 2
    assert result["entity_type"].to_list() == ["dataset", "model"]
    assert result["entity_id"].to_list() == ["ds1", "m1"]


def test_runs_table_deduplicates_same_mapping_within_single_write(backend: ParquetBackend) -> None:
    dataset_row = RunRecord(
        run_uid="same",
        capability_id="cap1",
        capability_table="metrics",
        entity_type="dataset",
        entity_id="ds1",
    )

    backend.write([dataset_row, dataset_row])

    result = backend.query_sql("SELECT run_uid, entity_type, entity_id FROM runs")
    assert result.shape[0] == 1


def test_deduplication_by_run_uid(backend: ParquetBackend) -> None:
    backend.write([_metric(run_uid="r1", value=0.9)])
    backend.write([_metric(run_uid="r1", value=0.99)])  # same run_uid, different value

    result = backend.query_sql("SELECT * FROM metrics")
    assert result.shape[0] == 1
    assert result["metric_value"][0] == 0.9  # first write wins


def test_deduplication_idempotent_within_single_write(backend: ParquetBackend) -> None:
    """First write with duplicate run_uids should write all (dedup is cross-call only)."""
    backend.write([_metric(run_uid="r1", value=0.9), _metric(run_uid="r1", value=0.99)])

    result = backend.query_sql("SELECT * FROM metrics")
    # Both rows written because dedup only checks existing files, not within-batch
    assert result.shape[0] == 2


def test_schema_mismatch_raises(backend: ParquetBackend) -> None:
    """Writing a record whose column type conflicts with existing data raises TypeError."""

    class VersionedMetricRecord(BaseRecord, table_name="versioned_metrics"):
        dataset_id: str
        metric_name: str
        metric_value: float

    backend.write([VersionedMetricRecord(run_uid="r1", dataset_id="ds1", metric_name="acc", metric_value=0.5)])

    # A later version of the same record class, with an incompatible field type
    class VersionedMetricRecord(BaseRecord, table_name="versioned_metrics"):
        dataset_id: str
        metric_name: str
        metric_value: int  # was float

    bad = VersionedMetricRecord(run_uid="r2", dataset_id="ds1", metric_name="acc", metric_value=1)
    with pytest.raises(TypeError, match="Schema mismatch"):
        backend.write([bad])


def test_schema_evolution_optional_field_within_batch(backend: ParquetBackend) -> None:
    """Optional fields work correctly when mixed None/non-None values are in the same batch.

    Within a single write() call, Polars infers the column as String (not Null)
    because at least one row has a non-None value.
    """
    rec1 = CleaningRecord(run_uid="r1", dataset_id="ds1", duplicate_count=5, outlier_ratio=0.1, note="first")
    rec2 = CleaningRecord(run_uid="r2", dataset_id="ds2", duplicate_count=3, outlier_ratio=0.05)
    backend.write([rec1, rec2])

    result = backend.query_sql("SELECT * FROM cleaning ORDER BY run_uid")
    assert result.shape[0] == 2
    notes = result.sort("run_uid")["note"].to_list()
    assert notes[0] == "first"
    assert notes[1] is None


def test_schema_evolution_null_then_string_allowed(backend: ParquetBackend) -> None:
    """Existing Null column (all-None) accepts a subsequent String write.

    CheckMAITE versions before records were cast to their declared types wrote
    an all-None column as Null; this file is written as they did.
    """
    old_file = backend.path / "cleaning" / "0_00000000.parquet"
    old_file.parent.mkdir(parents=True)
    pl.DataFrame([_cleaning(run_uid="r1").model_dump(mode="python")]).write_parquet(str(old_file))
    assert pl.read_parquet_schema(str(old_file))["note"] == pl.Null

    rec = CleaningRecord(run_uid="r2", dataset_id="ds2", duplicate_count=0, outlier_ratio=0.0, note="hello")
    backend.write([rec])

    result = backend.query_sql("SELECT run_uid, note FROM cleaning ORDER BY run_uid")
    assert result.shape[0] == 2
    assert result["note"].to_list() == [None, "hello"]


def test_schema_evolution_string_then_null_allowed(backend: ParquetBackend) -> None:
    """Existing String column accepts a new batch where that column is all-None."""
    rec1 = CleaningRecord(run_uid="r1", dataset_id="ds1", duplicate_count=5, outlier_ratio=0.1, note="first")
    backend.write([rec1])

    rec2 = CleaningRecord(run_uid="r2", dataset_id="ds2", duplicate_count=0, outlier_ratio=0.0)
    backend.write([rec2])  # should not raise

    result = backend.query_sql("SELECT run_uid, note FROM cleaning ORDER BY run_uid")
    assert result.shape[0] == 2
    assert result["note"].to_list() == ["first", None]


def test_idempotent_write_with_optional_none_does_not_raise(backend: ParquetBackend) -> None:
    """Re-writing a deduplicated record with an all-None optional column must not
    raise a schema mismatch error."""
    rec = CleaningRecord(run_uid="r1", dataset_id="ds1", duplicate_count=5, outlier_ratio=0.1, note="hello")
    backend.write([rec])

    # Re-write the same run_uid but with note=None.
    # This must not raise, and the row count must stay at 1 (deduplicated).
    dup = CleaningRecord(run_uid="r1", dataset_id="ds1", duplicate_count=5, outlier_ratio=0.1)
    backend.write([dup])

    result = backend.query_sql("SELECT * FROM cleaning")
    assert result.shape[0] == 1


class ScoreRecord(BaseRecord, table_name="scores"):
    score: float | None = None
    class_name: str | None = None


def _write_scores_with_an_all_null_file(backend: ParquetBackend) -> list[Path]:
    """Write one ``scores`` file whose optional columns are all null, then one with values."""
    backend.write([ScoreRecord(run_uid="r1")])
    backend.write([ScoreRecord(run_uid="r2", score=0.5, class_name="cat")])

    files = sorted((backend.path / "scores").glob("*.parquet"), key=str)
    assert len(files) == 2
    return files


def test_an_all_null_column_keeps_its_declared_type(backend: ParquetBackend) -> None:
    """A column that holds only nulls in one write is written with its declared type, not ``Null``.

    Otherwise reading the table folder directly, with a pyarrow dataset or a
    Polars glob scan, fails ("Unsupported cast from double to null") when the
    file with the ``Null`` column comes first.
    """
    files = _write_scores_with_an_all_null_file(backend)
    # Read the files in both orders, so that the one written first comes first once.
    for ordered in (files, files[::-1]):
        direct = pl.scan_parquet([str(file) for file in ordered]).collect()
        assert sorted(direct["score"].to_list(), key=str) == [0.5, None]

    for file in files:
        schema = pl.read_parquet_schema(str(file))
        assert schema["score"] == pl.Float64
        assert schema["class_name"] == pl.String


def test_an_all_null_column_reads_in_a_pyarrow_dataset(backend: ParquetBackend) -> None:
    """A pyarrow dataset over the table folder reads a file with an all-null column in either order."""
    ds = pytest.importorskip("pyarrow.dataset")

    files = _write_scores_with_an_all_null_file(backend)
    for ordered in (files, files[::-1]):
        table = ds.dataset([str(file) for file in ordered], format="parquet").to_table()
        assert sorted(table.column("class_name").to_pylist(), key=str) == [None, "cat"]


def test_a_column_null_in_its_first_hundred_rows_is_written(backend: ParquetBackend) -> None:
    records = [ScoreRecord(run_uid="r", score=float(i)) for i in range(100)]
    backend.write([*records, ScoreRecord(run_uid="r", score=1.0, class_name="cat")])
    names = backend.query_sql("SELECT class_name FROM scores WHERE class_name IS NOT NULL")
    assert names["class_name"].to_list() == ["cat"]


def test_get_run_uri(backend: ParquetBackend) -> None:
    backend.write([_metric(run_uid="abc123"), _run_row()])

    uri = backend.get_run_uri("abc123")
    assert uri.endswith(".parquet")
    assert "#" not in uri


def test_write_with_receipt_tracks_run_table_files(backend: ParquetBackend) -> None:
    receipt = backend.write_with_receipt([_metric(run_uid="abc123"), _run_row()])

    assert hasattr(receipt, "table_files") is False
    assert set(receipt.run_table_files) == {"abc123"}
    resolved = receipt.resolve_run_uri("abc123")
    assert resolved is not None
    assert resolved.endswith(".parquet")
    assert "#" not in resolved


def test_write_with_receipt_excludes_runs_table_from_run_uri_resolution(backend: ParquetBackend) -> None:
    receipt = backend.write_with_receipt(
        [
            _metric(run_uid="abc123"),
            RunRecord(
                run_uid="abc123",
                capability_id="cap1",
                capability_table="metrics",
                entity_type="dataset",
                entity_id="ds1",
            ),
        ]
    )

    assert receipt.run_table_files == {"abc123": {"metrics": receipt.resolve_run_uri("abc123")}}


def test_storage_write_receipt_resolve_run_uri_returns_none_for_runs_only_entry() -> None:
    receipt = StorageWriteReceipt(run_table_files={"abc123": {}})

    assert receipt.resolve_run_uri("abc123") is None


def test_storage_write_receipt_resolve_run_uri_raises_for_multiple_payload_tables() -> None:
    receipt = StorageWriteReceipt(
        run_table_files={
            "abc123": {
                "metrics": "file:///tmp/metrics.parquet",
                "cleaning": "file:///tmp/cleaning.parquet",
            }
        }
    )

    with pytest.raises(ValueError, match="multiple payload tables present"):
        receipt.resolve_run_uri("abc123")


def test_get_run_uri_ignores_runs_table_only_data(backend: ParquetBackend) -> None:
    backend.write(
        [
            RunRecord(
                run_uid="abc123",
                capability_id="cap1",
                capability_table="metrics",
                entity_type="dataset",
                entity_id="ds1",
            )
        ]
    )

    with pytest.raises(ValueError, match="not found in parquet store"):
        backend.get_run_uri("abc123")


def test_the_payload_table_is_the_one_the_runs_row_names(backend: ParquetBackend) -> None:
    receipt = backend.write_with_receipt([_metric(), _cleaning(), _run_row(table="cleaning")])

    assert set(receipt.run_table_files["abc123"]) == {"cleaning"}
    assert "/cleaning/" in backend.get_run_uri("abc123")


def test_get_run_uri_rejects_a_run_whose_runs_rows_name_several_tables(backend: ParquetBackend) -> None:
    backend.write([_metric(), _cleaning(), _run_row(table="metrics"), _run_row(table="cleaning")])

    with pytest.raises(ValueError, match="several payload tables"):
        backend.get_run_uri("abc123")


def test_a_receipt_names_no_table_without_a_runs_row_in_the_same_call(backend: ParquetBackend) -> None:
    assert backend.write_with_receipt([_metric()]).run_table_files == {}


def test_get_run_uri_skips_tables_without_run_uid(backend: ParquetBackend) -> None:
    table_dir = backend.path / "external"
    table_dir.mkdir(parents=True)
    pl.DataFrame({"value": [1]}).write_parquet(str(table_dir / "data.parquet"))

    with pytest.raises(ValueError, match="not found in parquet store"):
        backend.get_run_uri("abc123")


def test_list_tables_empty(backend: ParquetBackend) -> None:
    assert backend.list_tables() == []
    assert backend.path.name == "store"


def test_list_tables_after_write(backend: ParquetBackend) -> None:
    backend.write([_metric(), _cleaning()])
    tables = sorted(backend.list_tables())
    assert tables == ["cleaning", "metrics"]


def test_describe_table(backend: ParquetBackend) -> None:
    backend.write([_metric()])
    schema = backend.describe_table("metrics")
    assert "run_uid" in schema
    assert "metric_value" in schema
    assert "metric_name" in schema


def test_describe_table_nonexistent_raises(backend: ParquetBackend) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        backend.describe_table("no_such_table")


def test_describe_table_empty_directory_raises(backend: ParquetBackend) -> None:
    (backend.path / "empty").mkdir(parents=True)

    with pytest.raises(ValueError, match="Could not read schema"):
        backend.describe_table("empty")


def test_write_empty_list(backend: ParquetBackend) -> None:
    """Writing an empty list is a no-op."""
    backend.write([])
    assert backend.list_tables() == []


def test_query_empty_store(backend: ParquetBackend) -> None:
    """Querying before any writes returns an empty DataFrame."""
    result = backend.query_sql("SELECT 1")
    assert result.is_empty()


def test_query_ignores_empty_table_directories(backend: ParquetBackend) -> None:
    (backend.path / "empty").mkdir(parents=True)

    result = backend.query_sql("SELECT 1 AS value")

    assert result["value"].to_list() == [1]


def test_query_invalid_sql_raises(backend: ParquetBackend) -> None:
    backend.write([_metric()])
    with pytest.raises(ValueError, match="SQL query failed"):
        backend.query_sql("SELECT * FROM nonexistent_table")


def _write_old_schema_file(base: Path, table: str, row: dict) -> None:
    """A file written before a record gained a field: it lacks the new column."""
    (base / table).mkdir(parents=True)
    pl.DataFrame([row]).write_parquet(base / table / "0000000000000_oldschema.parquet")


_OLD_MAITE_ROW = {
    "run_uid": "old",
    "dataset_id": "d",
    "model_id": "m",
    "metric_id": "x",
    "output_key": "a",
    "output_value": 0.1,
    "scope": "overall",
    "class_name": None,
}


def test_a_new_column_keeps_deduplication_and_lookup_working(tmp_path: Path) -> None:
    from checkmaite.core._common.maite_evaluation_capability import MaiteEvaluationRecord

    _write_old_schema_file(tmp_path, "maite_evaluation", _OLD_MAITE_ROW)
    backend = ParquetBackend(str(tmp_path))
    record = MaiteEvaluationRecord(
        run_uid="new", dataset_id="d", model_id="m", metric_id="x", output_key="a", output_value=0.2, is_primary=True
    )

    backend.write([record, _run_row("new", "maite_evaluation"), _run_row("old", "maite_evaluation")])
    backend.write([record])

    counts = backend.query_sql(
        "SELECT run_uid, COUNT(*) AS n, MAX(is_primary) AS primary FROM maite_evaluation GROUP BY run_uid ORDER BY run_uid"
    )
    assert counts.rows() == [("new", 1, True), ("old", 1, None)]
    assert "/maite_evaluation/" in backend.get_run_uri("new")
    assert backend.get_run_uri("old").endswith("_oldschema.parquet")
    assert "is_primary" in backend.describe_table("maite_evaluation")


def test_a_new_column_in_the_nrtk_table_keeps_deduplication(tmp_path: Path) -> None:
    from checkmaite.core._common.nrtk_robustness_capability import NrtkRobustnessRecord

    old_row = {
        "run_uid": "old",
        "dataset_id": "d",
        "model_id": "m",
        "metric_id": "x",
        "perturber_class": "BrightnessPerturber",
        "perturber_type": "Brightness Perturber",
        "theta_key": "factor",
        "theta_index": 0,
        "theta_value": 0.5,
        "metric_key": "map_50",
        "metric_value": 0.1,
        "is_primary": True,
    }
    _write_old_schema_file(tmp_path, "nrtk_robustness", old_row)
    backend = ParquetBackend(str(tmp_path))
    record = NrtkRobustnessRecord(**{**old_row, "run_uid": "new", "baseline_value": 0.2})

    backend.write([record])
    backend.write([record])

    rows = backend.query_sql("SELECT run_uid, baseline_value FROM nrtk_robustness ORDER BY run_uid").rows()
    assert rows == [("new", 0.2), ("old", None)]


def test_a_failed_write_leaves_no_file_that_breaks_later_writes(tmp_path: Path, monkeypatch) -> None:
    from checkmaite.core._common.maite_evaluation_capability import MaiteEvaluationRecord

    backend = ParquetBackend(str(tmp_path))
    record = MaiteEvaluationRecord(
        run_uid="r", dataset_id="d", model_id="m", metric_id="x", output_key="a", output_value=0.2
    )

    def crash_midway(self, file, **kwargs):
        Path(file).write_bytes(b"PAR1 truncated")
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(pl.DataFrame, "write_parquet", crash_midway)
        with pytest.raises(OSError, match="disk full"):
            backend.write([record])

    backend.write([record])
    assert backend.query_sql("SELECT COUNT(*) AS n FROM maite_evaluation").item() == 1
    assert list((tmp_path / "maite_evaluation").glob("*.parquet.tmp"))  # left behind, never read


def test_local_write_renames_completed_tmp_file(backend: ParquetBackend, mocker) -> None:
    """A local store writes each file under a ``.tmp`` name and renames it once complete.

    Readers ignore ``.tmp`` files, so a crashed or concurrent write never exposes a truncated
    ``.parquet`` file.
    """
    rename = mocker.spy(type(backend.path), "rename")
    backend.write([_metric(run_uid="r1")])
    backend.write([_metric(run_uid="r2")])

    renamed = [(call.args[0].name, call.args[1].name) for call in rename.call_args_list]
    assert renamed, "local writes must go through rename"
    assert all(src == f"{dst}.tmp" for src, dst in renamed)
    table_files = [path.name for path in (backend.path / "metrics").iterdir()]
    assert not [name for name in table_files if name.endswith(".tmp")]
    assert len(table_files) == 2


class _AliasedObjectStore(AbstractFileSystem):
    protocol = ("gcs", "gs")


def test_only_object_stores_skip_the_tmp_rename() -> None:
    """Only filesystems registering an S3, GCS or Azure protocol write final keys directly.

    The match uses every protocol the filesystem class registers, so aliases count. Local disk
    and any filesystem not on the list, such as ``memory://``, keep the ``.tmp`` + rename write,
    since such a filesystem may show a file while it is still being written.
    """
    assert _is_object_store(_AliasedObjectStore())
    assert not _is_object_store(LocalFileSystem())
    assert not _is_object_store(MemoryFileSystem())


def test_object_store_protocols_match_the_supported_remote_stores() -> None:
    """The direct-write list is the jobs layer's list of supported remote stores.

    Core keeps its own copy so it doesn't import the jobs layer; this keeps the two in sync.
    """
    from checkmaite.jobs._store import REMOTE_ARTIFACT_STORE_PROTOCOLS

    assert _OBJECT_STORE_PROTOCOLS == REMOTE_ARTIFACT_STORE_PROTOCOLS
