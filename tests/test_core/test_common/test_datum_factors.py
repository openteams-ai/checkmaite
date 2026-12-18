import warnings
from datetime import UTC, date, datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest

from checkmaite.core._common.datum_factors import (
    DatumFactorCollector,
    DatumFactorRecord,
    _flat_factor,
    datum_factor_batch,
    flat_metadata,
    warn_skipped_factors,
)
from checkmaite.core.analytics_store import AnalyticsStore, DatasetRecord, ParquetBackend
from checkmaite.core.image_classification.maite_evaluation_capability import MaiteEvaluation as ICMaiteEvaluation
from tests.conftest import FakeICDataset, FakeICMetric

# --- flattening and collecting -------------------------------------------------


def test_huge_integer_factors() -> None:
    assert _flat_factor(10**400) == (str(10**400), None, None)
    assert _flat_factor(10**5000) is None  # more digits than Python turns into text


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (True, ("true", 1.0, None)),
        (np.bool_(False), ("false", 0.0, None)),
        (1, ("1", 1.0, None)),
        (np.int64(3), ("3", 3.0, None)),
        (float("nan"), ("nan", None, None)),
        ("rain", ("rain", None, None)),
        ([1], None),
        (None, None),
    ],
)
def test_flat_factor(value: Any, expected: tuple[str, float | None, datetime | None] | None) -> None:
    assert _flat_factor(value) == expected


_NOON_UTC = datetime(2026, 3, 1, 12, tzinfo=UTC)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        # A time with a time zone is an instant: in UTC, as text and as a time.
        (_NOON_UTC, ("2026-03-01T12:00:00+00:00", None, _NOON_UTC)),
        (
            datetime(2026, 3, 1, 13, 30, tzinfo=timezone(timedelta(hours=1, minutes=30))),
            ("2026-03-01T12:00:00+00:00", None, _NOON_UTC),
        ),
        (pd.Timestamp("2026-03-01 07:00", tz="America/New_York"), ("2026-03-01T12:00:00+00:00", None, _NOON_UTC)),
        # A time without a time zone, or a date, is text only, as given.
        (datetime(2026, 3, 1, 12, 0, 5), ("2026-03-01T12:00:05", None, None)),
        (pd.Timestamp("2026-03-01 12:00:05"), ("2026-03-01T12:00:05", None, None)),
        (np.datetime64("2026-03-01T12:00:05.250"), ("2026-03-01T12:00:05.250", None, None)),
        (np.datetime64("2026-03-01T12:00:05.000000001"), ("2026-03-01T12:00:05.000000001", None, None)),
        (np.datetime64("2026-03-01"), ("2026-03-01", None, None)),
        (date(2026, 3, 1), ("2026-03-01", None, None)),
        # Not-a-time is missing, like None.
        (pd.NaT, None),
        (np.datetime64("NaT", "ns"), None),
    ],
)
def test_flat_times(value: Any, expected: tuple[str, None, datetime | None] | None) -> None:
    flat = _flat_factor(value)
    assert flat == expected
    if flat is not None and flat[2] is not None:
        assert flat[2].utcoffset() == timedelta(0)


def test_a_pandas_timestamp_keeps_its_nanoseconds_as_text() -> None:
    flat = _flat_factor(pd.Timestamp("2026-03-01 07:00:00.000000500", tz="America/New_York"))
    assert flat is not None
    assert flat[0] == "2026-03-01T12:00:00.000000500+00:00"
    collector = DatumFactorCollector()
    collector.add(0, {"taken": flat[2]})
    # Cached, and so stored, to the microsecond.
    assert collector.columns()["value_time"] == [1_772_366_400_000_000]


def test_times_are_collected_as_utc_microseconds_and_not_skipped() -> None:
    collector = DatumFactorCollector()
    collector.add_all(
        [
            {"taken": datetime(2026, 3, 1, 13, tzinfo=timezone(timedelta(hours=1))), "day": date(2026, 3, 1)},
            {"taken": np.datetime64("2026-03-01T12:00"), "gps": {"fix_time": pd.NaT}},
            {"taken": None},
        ]
    )
    columns = collector.columns()
    rows = list(
        zip(columns["datum_index"], columns["factor"], columns["value_str"], columns["value_time"], strict=True)
    )
    assert rows == [
        (0, "taken", "2026-03-01T12:00:00+00:00", 1_772_366_400_000_000),
        (0, "day", "2026-03-01", None),
        (1, "taken", "2026-03-01T12:00", None),
    ]
    assert columns["value_num"] == [None, None, None]
    assert collector.skipped == []


def _rows(collector: DatumFactorCollector) -> list[tuple[int, str, str | None, float | None]]:
    columns = collector.columns()
    assert columns["value_time"] == [None] * len(columns["datum_index"])
    return list(zip(columns["datum_index"], columns["factor"], columns["value_str"], columns["value_num"], strict=True))


def test_the_collector_keeps_the_first_metadata_of_each_datum() -> None:
    collector = DatumFactorCollector()
    collector.add(1, {"id": "b", "weather": "sun"})
    collector.add(0, {"id": "a", "weather": "rain", "camera": {"make": "X"}})
    # A datum read again, as by a pass that reads some datums twice, is ignored.
    collector.add(1, {"id": "b", "weather": "snow", "tags": ["x"]})
    assert _rows(collector) == [
        (1, "weather", "sun", None),
        (0, "weather", "rain", None),
        (0, "camera.make", "X", None),
    ]
    # Skipped names come only from metadata that was kept.
    assert collector.skipped == []


def test_the_collector_skips_ids_non_mappings_and_records_skipped_names() -> None:
    collector = DatumFactorCollector()
    collector.add_all(
        [
            {"id": "a", "altitude": 3, "tags": ["day"], "gps": {"track": [1, 2], "fix": None}, 7: "not a name"},
            None,
            "not a mapping",
        ]
    )
    assert _rows(collector) == [(0, "altitude", "3", 3.0)]
    assert collector.skipped == ["gps.track", "tags"]
    # A non-mapping datum counts as seen, so later metadata for it is ignored too.
    collector.add(1, {"weather": "rain"})
    assert _rows(collector) == [(0, "altitude", "3", 3.0)]


def test_flat_metadata_names_fields_as_datum_factors_does() -> None:
    metadata = {
        "id": "a",
        "weather": "rain",
        "camera": {"make": "X", "id": "c1", "lens": {"mm": 35}, 7: "seven", "tags": ["a"], "empty": {}},
        "altitude": None,
        8: "not a name",
    }
    assert flat_metadata(metadata) == {
        "weather": "rain",
        "camera.make": "X",
        "camera.id": "c1",
        "camera.lens.mm": 35,
        "camera.7": "seven",
        "camera.tags": ["a"],
        "altitude": None,
    }
    assert flat_metadata(None) == {}
    assert flat_metadata("not a mapping") == {}


def test_the_less_nested_of_two_fields_with_one_name_wins() -> None:
    # The top-level key wins whichever comes first.
    assert flat_metadata({"camera": {"make": "B"}, "camera.make": "A"}) == {"camera.make": "A"}
    assert flat_metadata({"camera.make": "A", "camera": {"make": "B", "model": "M"}}) == {
        "camera.make": "A",
        "camera.model": "M",
    }
    assert flat_metadata({"a": {"b": {"c": 3}}, "a.b": {"c": 2}}) == {"a.b.c": 2}
    # Equally nested: the first wins.
    assert flat_metadata({"a.b": {"c": 1}, "a": {"b.c": 2}}) == {"a.b.c": 1}
    # The winner decides even when it has no row: a missing or skipped value hides the other.
    assert flat_metadata({"camera": {"make": "B"}, "camera.make": None}) == {"camera.make": None}


def test_the_collector_has_one_row_per_name_with_the_flat_metadata_value() -> None:
    collector = DatumFactorCollector()
    collector.add_all(
        [
            {"camera": {"make": "B"}, "camera.make": "A"},
            {"camera.make": ["list"], "camera": {"make": "B", "model": "M"}},
            {"camera.make": None, "camera": {"make": "B"}},
        ]
    )
    assert _rows(collector) == [(0, "camera.make", "A", None), (1, "camera.model", "M", None)]
    assert collector.skipped == ["camera.make"]


def test_collector_columns_are_copies() -> None:
    collector = DatumFactorCollector()
    collector.add(0, {"weather": "rain"})
    columns = collector.columns()
    columns["factor"].append("changed")
    assert collector.columns()["factor"] == ["weather"]


def test_skipped_factors_warn_once_with_every_name() -> None:
    with pytest.warns(UserWarning, match="'a', 'b' were not recorded in datum_factors"):
        warn_skipped_factors(["b", "a", "b"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_skipped_factors([])


def test_a_factor_batch_names_each_datum() -> None:
    collector = DatumFactorCollector()
    collector.add_all([{"id": "a", "weather": "rain"}, {"id": "b"}, {"id": "c", "weather": "sun", "speed": 2.5}])
    batch = datum_factor_batch(
        collector.columns(),
        dataset_id="ds",
        datum_ids=["a", "b", "c"],
        datum_id_schemes=["metadata"] * 3,
    )
    assert batch is not None
    assert batch.record_type is DatumFactorRecord
    rows = batch.frame.select("dataset_id", "datum_index", "datum_id", "factor", "value_str", "value_num").rows()
    assert rows == [
        ("ds", 0, "a", "weather", "rain", None),
        ("ds", 2, "c", "weather", "sun", None),
        ("ds", 2, "c", "speed", "2.5", 2.5),
    ]
    assert batch.frame.schema["value_time"] == pl.Datetime("us", "UTC")
    assert batch.frame["value_time"].null_count() == 3
    empty = DatumFactorCollector().columns()
    assert datum_factor_batch(empty, dataset_id="ds", datum_ids=[], datum_id_schemes=[]) is None


def test_a_factor_batch_has_utc_times() -> None:
    collector = DatumFactorCollector()
    collector.add_all([{"taken": _NOON_UTC}, {"taken": datetime(2026, 3, 1, 12)}])
    batch = datum_factor_batch(
        collector.columns(), dataset_id="ds", datum_ids=["a", "b"], datum_id_schemes=["index"] * 2
    )
    assert batch is not None
    assert batch.frame.schema["value_time"] == DatumFactorRecord.polars_schema()["value_time"]
    assert batch.frame["value_time"].to_list() == [_NOON_UTC, None]


def test_columns_cached_without_value_time_have_null_times() -> None:
    # Columns cached before value_time was added: their runs skipped dates and times.
    columns = {"datum_index": [0, 1], "factor": ["weather"] * 2, "value_str": ["rain", "sun"], "value_num": [None] * 2}
    batch = datum_factor_batch(columns, dataset_id="ds", datum_ids=["a", "b"], datum_id_schemes=["index"] * 2)
    assert batch is not None
    assert batch.frame["value_time"].to_list() == [None, None]
    assert batch.frame.schema["value_time"] == pl.Datetime("us", "UTC")


def test_datum_factors_is_a_dataset_table() -> None:
    assert issubclass(DatumFactorRecord, DatasetRecord)
    assert DatumFactorRecord.dedupe_key == ("dataset_id", "datum_index", "factor")
    # No run_uid, so a join on it fails instead of finding the first run's factors only.
    assert "run_uid" not in DatumFactorRecord.polars_schema()
    assert "augmentation_id" not in DatumFactorRecord.polars_schema()


# --- written once per dataset ----------------------------------------------------


def _dataset() -> FakeICDataset:
    metadata = [{"id": f"img-{i}", "weather": "rain" if i < 10 else "sun", "altitude": i} for i in range(20)]
    return FakeICDataset(datum_metadata=metadata)


def test_factors_are_written_once_per_dataset_and_join_on_dataset_and_datum(tmp_path, fake_ic_model_default) -> None:
    dataset = _dataset()
    capability = ICMaiteEvaluation()
    first = capability.run(models=[fake_ic_model_default], datasets=[dataset], metrics=[FakeICMetric()])
    other_metric = FakeICMetric(metric_metadata={"id": "other-metric"})
    second = capability.run(models=[fake_ic_model_default], datasets=[dataset], metrics=[other_metric])
    assert first.run_uid != second.run_uid

    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    store.write([first])
    store.write([second])

    factors = store.query_sql("SELECT datum_index, factor FROM datum_factors")
    # 20 datums with two factors each, written once.
    assert factors.height == 40
    assert "run_uid" not in store.describe_table("datum_factors")
    with pytest.raises(Exception, match="run_uid"):
        store.query_sql("SELECT * FROM maite_evaluation_datums p JOIN datum_factors f ON f.run_uid = p.run_uid")

    # Every run's datums find their factors through the dataset, not the run.
    joined = store.query_sql(
        "SELECT p.run_uid, COUNT(*) AS n, SUM(CASE WHEN f.value_str = 'rain' THEN 1 ELSE 0 END) AS rain "
        "FROM maite_evaluation_datums p "
        "JOIN datum_factors f ON f.dataset_id = p.dataset_id AND f.datum_index = p.datum_index "
        "WHERE f.factor = 'weather' "
        "GROUP BY p.run_uid ORDER BY p.run_uid"
    )
    assert sorted(joined.rows()) == sorted([(first.run_uid, 20, 10), (second.run_uid, 20, 10)])


def test_two_runs_on_a_dataset_in_one_write_store_its_factors_once(tmp_path, fake_ic_model_default) -> None:
    dataset = _dataset()
    capability = ICMaiteEvaluation()
    runs = [
        capability.run(models=[fake_ic_model_default], datasets=[dataset], metrics=[metric])
        for metric in (FakeICMetric(), FakeICMetric(metric_metadata={"id": "other-metric"}))
    ]
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    store.write(runs)
    assert store.query_sql("SELECT COUNT(*) AS n FROM datum_factors")["n"].item() == 40


# --- dates and times through the store ---------------------------------------------


def test_times_are_stored_and_queried_in_utc(tmp_path, fake_ic_model_default) -> None:
    berlin = timezone(timedelta(hours=1))
    metadata = [
        {
            "id": f"img-{i}",
            # Aware times on two days, given in UTC+1; noon UTC on 1 March for even datums.
            "captured_at": datetime(2026, 3, 1 + i % 2, 13, tzinfo=berlin),
            "local": datetime(2026, 3, 1, 8, i),
            "day": date(2026, 3, 1),
            "frame_time": np.datetime64("2026-03-01T08:00"),
            "logged": pd.Timestamp("2026-03-01 12:00", tz="UTC"),
        }
        for i in range(20)
    ]
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*not recorded in datum_factors")
        run = ICMaiteEvaluation().run(
            models=[fake_ic_model_default],
            datasets=[FakeICDataset(datum_metadata=metadata)],
            metrics=[FakeICMetric()],
            use_cache=False,
        )
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    store.write([run])

    rows = store.query_sql(
        "SELECT factor, value_str, value_num, value_time FROM datum_factors WHERE datum_index = 0 ORDER BY factor"
    ).rows()
    assert rows == [
        ("captured_at", "2026-03-01T12:00:00+00:00", None, _NOON_UTC),
        ("day", "2026-03-01", None, None),
        ("frame_time", "2026-03-01T08:00", None, None),
        ("local", "2026-03-01T08:00:00", None, None),
        ("logged", "2026-03-01T12:00:00+00:00", None, _NOON_UTC),
    ]

    # The documented queries: filter on a UTC timestamp, and group by a part of the UTC time.
    later = store.query_sql(
        "SELECT datum_index, value_time FROM datum_factors "
        "WHERE factor = 'captured_at' "
        "AND CAST(value_time AS TIMESTAMP) >= TIMESTAMP '2026-03-02 00:00:00' "
        "ORDER BY datum_index"
    )
    assert later["datum_index"].to_list() == list(range(1, 20, 2))
    by_day = store.query_sql(
        "SELECT EXTRACT(day FROM f.value_time) AS utc_day, EXTRACT(hour FROM f.value_time) AS utc_hour, "
        "COUNT(*) AS n "
        "FROM maite_evaluation_datums d "
        "JOIN datum_factors f ON f.dataset_id = d.dataset_id AND f.datum_index = d.datum_index "
        "WHERE f.factor = 'captured_at' "
        "GROUP BY utc_day, utc_hour ORDER BY utc_day"
    )
    assert by_day.rows() == [(1, 12, 10), (2, 12, 10)]

    # The query in docs/explanations/per_example_results.md, as written there.
    documented = store.query_sql(
        """
        SELECT EXTRACT(hour FROM value_time) AS utc_hour, COUNT(*) AS datums
        FROM datum_factors
        WHERE factor = 'captured_at'
          AND CAST(value_time AS TIMESTAMP) >= TIMESTAMP '2026-03-01 00:00:00'
        GROUP BY utc_hour
        ORDER BY utc_hour
        """
    )
    assert documented.rows() == [(12, 20)]


def test_times_read_back_from_the_run_cache(fake_ic_model_default) -> None:
    metadata = [{"id": f"img-{i}", "taken": datetime(2026, 3, 1, 12, i, tzinfo=UTC)} for i in range(20)]
    kwargs = {
        "models": [fake_ic_model_default],
        "datasets": [FakeICDataset(datum_metadata=metadata)],
        "metrics": [FakeICMetric()],
    }
    first = ICMaiteEvaluation().run(**kwargs)
    cached = ICMaiteEvaluation().run(**kwargs)
    assert first.outputs.per_example is not None
    assert cached.outputs.per_example is not None
    assert cached.outputs.per_example is not first.outputs.per_example
    times = cached.outputs.per_example.tables["datum_factors"]["value_time"]
    assert times == first.outputs.per_example.tables["datum_factors"]["value_time"]
    assert times[1] - times[0] == 60_000_000
    batch = next(b for b in cached.extract_per_example() if b.record_type is DatumFactorRecord)
    assert batch.frame["value_time"][0] == datetime(2026, 3, 1, 12, tzinfo=UTC)
