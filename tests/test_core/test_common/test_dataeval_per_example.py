import copy
from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl
import pytest
import torch
from dataeval.config import get_max_processes, set_max_processes

from checkmaite.core._common.dataeval_cleaning_capability import DataevalCleaningConfig, DataevalCleaningDuplicateRecord
from checkmaite.core._common.dataeval_shift_capability import (
    DataevalShiftBase,
    DataevalShiftConfig,
    DataevalShiftPerDatumRecord,
)
from checkmaite.core._common.datum_factors import DatumFactorCollector
from checkmaite.core._common.datum_ids import MetadataIdRecorder, dataset_datum_ids, recorded_datum_ids
from checkmaite.core.analytics_store import AnalyticsStore, ParquetBackend, RecordBatch
from checkmaite.core.image_classification.dataeval_cleaning_capability import DataevalCleaning as ICCleaning
from checkmaite.core.object_detection.dataeval_cleaning_capability import DataevalCleaning as ODCleaning
from checkmaite.core.object_detection.maite_evaluation_capability import MaiteEvaluation as ODMaiteEvaluation
from tests.conftest import DEFAULT_IC_DATASET_TARGETS, FakeICDataset, FakeODDataset


class _ODShift(DataevalShiftBase):
    task = "object_detection"


# These tests check the per-example tables (datum IDs, factors, joins), not embedding quality.
pytestmark = pytest.mark.usefixtures("tiny_shift_feature_extractor")


class _AccessorODDataset(FakeODDataset):
    """A dataset with DataMAITE's metadata accessor, which must be preferred over reading datums."""

    def __init__(self) -> None:
        super().__init__()
        self.datum_metadata = [{"id": f"accessor-{index}"} for index in range(len(self))]

    def __getitem__(self, index: int) -> Any:
        self.reads = getattr(self, "reads", 0) + 1
        return super().__getitem__(index)

    def get_metadata(self, index: int) -> dict[str, Any]:
        return {"id": f"accessor-{index}"}


def _varied_ic_dataset(n: int = 25) -> FakeICDataset:
    """Images of increasing brightness, one far brighter (an outlier), and two identical pairs."""
    levels = [10 + i for i in range(n)]
    levels[7] = 250
    levels[3] = levels[2]
    images = [torch.full((3, 16, 16), level, dtype=torch.uint8) for level in levels]
    images = [image.clone() for image in images]
    for image, level in zip(images, levels, strict=True):
        image[0, :8] = (level + 40) % 256  # texture, so not every image is near-identical
    targets = [DEFAULT_IC_DATASET_TARGETS[i % len(DEFAULT_IC_DATASET_TARGETS)] for i in range(n)]
    return FakeICDataset(images=images, targets=targets, datum_metadata=[{"id": f"img-{i}"} for i in range(n)])


# --- datum IDs ---------------------------------------------------------------


def test_dataset_datum_ids_prefers_the_metadata_accessor() -> None:
    dataset = _AccessorODDataset()
    assert dataset_datum_ids(dataset)[0][:2] == ["accessor-0", "accessor-1"]
    assert getattr(dataset, "reads", 0) == 0


def test_dataset_datum_ids_reads_metadata_when_there_is_no_accessor() -> None:
    dataset = FakeICDataset(datum_metadata=[{"id": f"x{i}"} for i in range(20)])
    ids, schemes = dataset_datum_ids(dataset)
    assert ids == [f"x{i}" for i in range(20)]
    assert set(schemes) == {"metadata"}


# --- cleaning ----------------------------------------------------------------


def test_ic_cleaning_per_example_tables(tmp_path) -> None:
    dataset = _varied_ic_dataset()
    run = ICCleaning().run(datasets=[dataset], use_cache=False)
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    store.write([run])

    per_datum = store.query_sql("SELECT * FROM dataeval_cleaning_per_datum ORDER BY datum_index")
    assert per_datum.height == len(dataset)
    assert per_datum["datum_id"].to_list() == [f"img-{i}" for i in range(len(dataset))]
    np.testing.assert_allclose(per_datum["brightness"].to_numpy(), run.outputs.image_stats.vis_stats.brightness)
    assert per_datum["is_outlier"].to_list() == [i in run.outputs.image_outliers for i in range(len(dataset))]
    assert per_datum["is_outlier"][7]
    assert per_datum["is_exact_duplicate"].sum() == sum(len(g) for g in run.outputs.duplicates.exact or [])

    outliers = store.query_sql("SELECT datum_id, box_index, metric_name FROM dataeval_cleaning_outliers")
    assert set(outliers["datum_id"]) == {f"img-{i}" for i in run.outputs.image_outliers}
    assert outliers["box_index"].null_count() == outliers.height

    duplicates = store.query_sql("SELECT kind, group_id, datum_id FROM dataeval_cleaning_duplicates ORDER BY datum_id")
    assert ("exact", 0, "img-2") in duplicates.rows()
    assert ("exact", 0, "img-3") in duplicates.rows()

    # The aggregate row is a GROUP BY over the per-datum rows.
    aggregate = store.query_sql("SELECT image_outlier_count, mean_brightness FROM dataeval_cleaning").row(0)
    assert aggregate[0] == per_datum["is_outlier"].sum()
    assert aggregate[1] == pytest.approx(per_datum["brightness"].mean())


def test_dataeval_per_example_tables_use_string_columns() -> None:
    run = ICCleaning().run(datasets=[_varied_ic_dataset()], use_cache=False)
    frames = {batch.table_name: batch.frame for batch in run.extract_per_example()}
    duplicates = frames["dataeval_cleaning_duplicates"]
    assert duplicates.schema["kind"] == pl.String()
    assert frames["dataeval_cleaning_outliers"].schema["metric_name"] == pl.String()
    for frame in frames.values():
        assert frame.schema["dataset_id"] == pl.String()
        assert frame.schema["datum_id"] == pl.String()
    assert DataevalShiftPerDatumRecord.polars_schema()["reference_dataset_id"] == pl.String()
    with pytest.raises(ValueError, match="kind"):
        RecordBatch.from_columns(
            DataevalCleaningDuplicateRecord,
            {**{name: duplicates[name] for name in duplicates.columns}, "kind": "similar"},
        )


def test_cleaning_ids_are_correct_with_dataeval_worker_processes() -> None:
    """DataEval computes image statistics in worker processes; datum IDs are taken in this process."""
    dataset = _varied_ic_dataset()
    previous = get_max_processes()
    set_max_processes(2)
    try:
        run = ICCleaning().run(datasets=[dataset], use_cache=False)
    finally:
        set_max_processes(previous)
    assert run.outputs.datum_ids == [f"img-{i}" for i in range(len(dataset))]
    assert run.extract_per_example()[0].frame["datum_id"].to_list() == run.outputs.datum_ids


def test_od_cleaning_box_outliers_name_their_box() -> None:
    run = ODCleaning().run(datasets=[FakeODDataset()], use_cache=False)
    assert run.outputs.box_stats is not None
    source = run.outputs.box_stats.source_index[4]
    outputs = run.outputs.model_copy(update={"box_outliers": {4: {"width": 5.0}}})
    batches = {
        batch.table_name: batch.frame for batch in run.model_copy(update={"outputs": outputs}).extract_per_example()
    }

    outlier = batches["dataeval_cleaning_outliers"].row(0, named=True)
    assert (outlier["datum_index"], outlier["box_index"]) == (source.item, source.target)
    assert outlier["metric_name"] == "width"


def test_cleaning_per_example_can_be_turned_off() -> None:
    run = ICCleaning().run(
        datasets=[_varied_ic_dataset()], config=DataevalCleaningConfig(per_example=False), use_cache=False
    )
    assert run.outputs.datum_ids is None
    assert run.extract_per_example() == []


# --- shift -------------------------------------------------------------------


def test_shift_per_datum_and_join_with_detection_failures(
    tmp_path, fake_od_model_default, fake_od_metric_default
) -> None:
    reference = FakeODDataset()
    evaluation = _AccessorODDataset()
    evaluation.metadata = {**evaluation.metadata, "id": "evaluation"}
    shift = _ODShift().run(datasets=[reference, copy.deepcopy(evaluation)], use_cache=False)
    evaluation_run = ODMaiteEvaluation().run(
        models=[fake_od_model_default], datasets=[evaluation], metrics=[fake_od_metric_default], use_cache=False
    )
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    store.write([shift, evaluation_run])

    per_datum = store.query_sql("SELECT * FROM dataeval_shift_per_datum ORDER BY datum_index")
    ood = shift.outputs.ood.ood_knn
    assert per_datum["is_ood"].to_list() == ood.is_ood.tolist()
    np.testing.assert_allclose(per_datum["instance_score"].to_numpy(), ood.instance_score)
    assert per_datum["datum_id"].to_list() == [f"accessor-{i}" for i in range(len(evaluation))]
    assert set(per_datum["dataset_id"]) == {"evaluation"}

    joined = store.query_sql(
        """
        SELECT s.datum_id, s.is_ood, s.instance_score, COUNT(*) AS missed
        FROM maite_evaluation_od_per_box b
        JOIN dataeval_shift_per_datum s
          ON s.datum_id = b.datum_id AND s.datum_id_scheme = b.datum_id_scheme
        WHERE b.outcome = 'fn'
        GROUP BY s.datum_id, s.is_ood, s.instance_score
        """
    )
    assert joined.height == len(evaluation)
    assert set(joined["missed"]) == {2}


class _CountingODDataset(FakeODDataset):
    """A dataset without get_metadata that counts how often each datum is read."""

    def __init__(self) -> None:
        super().__init__()
        self.datum_metadata = [{"id": f"img-{index}"} for index in range(len(self))]
        self.reads = [0] * len(self)

    def __getitem__(self, index: int) -> Any:
        self.reads[index] += 1
        return super().__getitem__(index)


def test_shift_records_datum_ids_while_embedding() -> None:
    evaluation = _CountingODDataset()
    run = _ODShift().run(datasets=[FakeODDataset(), evaluation], use_cache=False)
    assert run.outputs.evaluation_datum_ids == [f"img-{i}" for i in range(len(evaluation))]
    assert run.outputs.evaluation_datum_id_schemes == ["metadata"] * len(evaluation)
    # Drift and OOD each embed the evaluation datums once; identifying them adds no read.
    reads = list(evaluation.reads)
    unrecorded = _CountingODDataset()
    _ODShift().run(
        datasets=[FakeODDataset(), unrecorded], config=DataevalShiftConfig(per_example=False), use_cache=False
    )
    assert reads == unrecorded.reads


def test_recorded_datum_ids_reads_datums_the_recorder_missed() -> None:
    dataset = _CountingODDataset()
    recorder = MetadataIdRecorder(dataset)
    recorder[0]
    recorder[-1]
    assert recorder.metadata_ids() is None
    ids, schemes = recorded_datum_ids(dataset, recorder)
    assert ids == [f"img-{i}" for i in range(len(dataset))]
    assert schemes == ["metadata"] * len(dataset)
    for index in range(len(dataset)):
        recorder[index]
    assert recorder.metadata_ids() == ids
    assert recorder.metadata == dataset.metadata


def test_dataset_datum_ids_reads_no_metadata_for_content_ids() -> None:
    class ContentDataset(_CountingODDataset):
        def datum_content_id(self, index: int) -> str:
            return f"content-{index}"

    dataset = ContentDataset()
    ids, schemes = dataset_datum_ids(dataset, use_content_id=True)
    assert ids == [f"content-{i}" for i in range(len(dataset))]
    assert set(schemes) == {"content"}
    assert sum(dataset.reads) == 0


def test_shift_per_example_can_be_turned_off() -> None:
    run = _ODShift().run(
        datasets=[FakeODDataset(), FakeODDataset()], config=DataevalShiftConfig(per_example=False), use_cache=False
    )
    assert run.outputs.evaluation_datum_ids is None
    assert run.extract_per_example() == []


def test_dataset_datum_ids_logs_the_metadata_fallback(caplog: pytest.LogCaptureFixture) -> None:
    import logging

    with caplog.at_level(logging.INFO, logger="checkmaite.core._common.datum_ids"):
        dataset_datum_ids(FakeICDataset())
    assert "per_example=False" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="checkmaite.core._common.datum_ids"):
        dataset_datum_ids(_AccessorODDataset())
    assert caplog.text == ""


# --- datum factors -----------------------------------------------------------


def _weather(index: int) -> dict[str, Any]:
    return {"weather": "rain" if index % 2 else "sun", "camera": {"make": f"make-{index % 3}"}}


def _factors(store: AnalyticsStore, dataset_id: str) -> list[tuple[int, str, str]]:
    return store.query_sql(
        f"SELECT datum_index, factor, value_str FROM datum_factors WHERE dataset_id = '{dataset_id}' "  # noqa: S608
        "ORDER BY datum_index, factor"
    ).rows()


def test_cleaning_writes_datum_factors_joined_on_dataset_and_datum(tmp_path) -> None:
    dataset = _varied_ic_dataset()
    dataset.datum_metadata = [{"id": f"img-{i}", **_weather(i)} for i in range(len(dataset))]
    run = ICCleaning().run(datasets=[dataset], use_cache=False)
    assert run.outputs.datum_factors is not None
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    store.write([run])

    factors = _factors(store, dataset.metadata["id"])
    assert len(factors) == 2 * len(dataset)
    assert factors[:2] == [(0, "camera.make", "make-0"), (0, "weather", "sun")]
    by_weather = store.query_sql(
        "SELECT f.value_str AS weather, COUNT(*) AS images, SUM(CAST(c.is_outlier AS INTEGER)) AS outliers "
        "FROM dataeval_cleaning_per_datum c "
        "JOIN datum_factors f ON f.dataset_id = c.dataset_id AND f.datum_index = c.datum_index "
        "WHERE f.factor = 'weather' GROUP BY f.value_str ORDER BY f.value_str"
    )
    # Image 7, the outlier, is taken in the rain.
    assert by_weather.rows() == [("rain", 12, 1), ("sun", 13, 0)]


def test_cleaning_warns_of_skipped_factors_and_respects_per_example() -> None:
    dataset = _varied_ic_dataset()
    dataset.datum_metadata = [{"id": f"img-{i}", "weather": "sun", "tags": ["a"]} for i in range(len(dataset))]
    with pytest.warns(UserWarning, match="'tags' were not recorded in datum_factors"):
        run = ICCleaning().run(datasets=[dataset], use_cache=False)
    assert run.outputs.datum_factors is not None
    assert set(run.outputs.datum_factors["factor"]) == {"weather"}

    off = ICCleaning().run(datasets=[dataset], config=DataevalCleaningConfig(per_example=False), use_cache=False)
    assert off.outputs.datum_factors is None
    assert off.extract_per_example() == []


class _FactorODDataset(_CountingODDataset):
    """A dataset without get_metadata whose datums have factors."""

    def __init__(self) -> None:
        super().__init__()
        self.datum_metadata = [{"id": f"img-{index}", **_weather(index)} for index in range(len(self))]


class _FactorAccessorODDataset(_AccessorODDataset):
    """A dataset with get_metadata whose datums have factors."""

    def get_metadata(self, index: int) -> dict[str, Any]:
        return {"id": f"accessor-{index}", **_weather(index)}


def test_shift_records_factors_while_embedding() -> None:
    evaluation = _FactorODDataset()
    run = _ODShift().run(datasets=[FakeODDataset(), evaluation], use_cache=False)
    factors = run.outputs.evaluation_datum_factors
    assert factors is not None
    rows = sorted(zip(factors["datum_index"], factors["factor"], factors["value_str"], strict=True))
    assert rows == sorted(
        (index, name, value)
        for index in range(len(evaluation))
        for name, value in (("weather", _weather(index)["weather"]), ("camera.make", _weather(index)["camera"]["make"]))
    )
    # Recording the factors adds no read of a datum.
    unrecorded = _CountingODDataset()
    _ODShift().run(
        datasets=[FakeODDataset(), unrecorded], config=DataevalShiftConfig(per_example=False), use_cache=False
    )
    assert evaluation.reads == unrecorded.reads


def test_shift_reads_factors_with_get_metadata(tmp_path) -> None:
    evaluation = _FactorAccessorODDataset()
    evaluation.metadata = {**evaluation.metadata, "id": "evaluation"}
    run = _ODShift().run(datasets=[FakeODDataset(), evaluation], use_cache=False)
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    store.write([run])
    # Only the evaluation dataset's datums are in the per-datum table, so only its factors are written.
    assert {row[0] for row in store.query_sql("SELECT DISTINCT dataset_id FROM datum_factors").rows()} == {"evaluation"}
    joined = store.query_sql(
        "SELECT f.value_str, COUNT(*) AS n FROM dataeval_shift_per_datum s "
        "JOIN datum_factors f ON f.dataset_id = s.dataset_id AND f.datum_index = s.datum_index "
        "WHERE f.factor = 'weather' GROUP BY f.value_str ORDER BY f.value_str"
    )
    assert joined["n"].sum() == len(evaluation)


def test_shift_and_cleaning_store_times_read_back_from_the_run_cache(tmp_path) -> None:
    # A time with a time zone keeps its UTC instant in value_time, through each capability's run cache.
    taken = [datetime(2026, 3, 1, 12, index, tzinfo=UTC) for index in range(25)]
    cleaned = _varied_ic_dataset()
    cleaned.datum_metadata = [{"id": f"img-{i}", "taken": taken[i]} for i in range(len(cleaned))]
    evaluation = _FactorODDataset()
    evaluation.metadata = {**evaluation.metadata, "id": "evaluation"}
    evaluation.datum_metadata = [{"id": f"img-{i}", "taken": taken[i]} for i in range(len(evaluation))]
    runs = []
    for run_once, field in (
        (lambda: ICCleaning().run(datasets=[cleaned]), "datum_factors"),
        (lambda: _ODShift().run(datasets=[FakeODDataset(), evaluation]), "evaluation_datum_factors"),
    ):
        first = run_once()
        reads = list(evaluation.reads)
        cached = run_once()
        assert cached.outputs is not first.outputs
        assert getattr(cached.outputs, field) == getattr(first.outputs, field)
        runs.append(cached)
    # The second Shift run came from the run cache: it read no datum.
    assert evaluation.reads == reads
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    store.write(runs)
    for dataset_id, count in ((cleaned.metadata["id"], len(cleaned)), ("evaluation", len(evaluation))):
        times = store.query_sql(
            f"SELECT value_str, value_time FROM datum_factors WHERE dataset_id = '{dataset_id}' "  # noqa: S608
            "ORDER BY datum_index"
        ).rows()
        assert times == [(taken[i].isoformat(), taken[i]) for i in range(count)]


def test_recorded_datum_ids_fills_in_the_factors_of_missed_datums() -> None:
    dataset = _FactorODDataset()
    collector = DatumFactorCollector()
    recorder = MetadataIdRecorder(dataset, factors=collector)
    recorder[1]
    recorded_datum_ids(dataset, recorder, factors=collector)
    columns = collector.columns()
    assert sorted(set(columns["datum_index"])) == list(range(len(dataset)))
    assert len(columns["factor"]) == 2 * len(dataset)


def test_shift_per_example_off_records_no_factors() -> None:
    run = _ODShift().run(
        datasets=[FakeODDataset(), _FactorODDataset()],
        config=DataevalShiftConfig(per_example=False),
        use_cache=False,
    )
    assert run.outputs.evaluation_datum_factors is None


def test_factors_of_a_dataset_are_written_once_by_whichever_capability_sees_it_first(
    tmp_path, fake_od_model_default, fake_od_metric_default
) -> None:
    evaluation = _FactorAccessorODDataset()
    evaluation.metadata = {**evaluation.metadata, "id": "evaluation"}
    shift = _ODShift().run(datasets=[FakeODDataset(), copy.deepcopy(evaluation)], use_cache=False)
    cleaning = ODCleaning().run(datasets=[copy.deepcopy(evaluation)], use_cache=False)
    evaluation_run = ODMaiteEvaluation().run(
        models=[fake_od_model_default], datasets=[evaluation], metrics=[fake_od_metric_default], use_cache=False
    )
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    store.write([shift])
    store.write([cleaning, evaluation_run])

    factors = _factors(store, "evaluation")
    assert len(factors) == 2 * len(evaluation)
    # Only the first write, Shift's, added datum_factors rows.
    assert len(list((tmp_path / "store" / "datum_factors").glob("*.parquet"))) == 1
