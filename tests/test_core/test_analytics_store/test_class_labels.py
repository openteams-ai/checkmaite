import pytest

from checkmaite.core.analytics_store import (
    AnalyticsStore,
    BaseRecord,
    ClassLabelRecord,
    ParquetBackend,
    PerExampleRecord,
    RecordBatch,
)
from checkmaite.core.capability_core import (
    CapabilityConfigBase,
    CapabilityOutputsBase,
    CapabilityRunBase,
    RunDatasetMetadata,
    RunModelMetadata,
)


class LabelPayloadRecord(BaseRecord, table_name="label_payload"):
    value: float


class LabelPerDatumRecord(PerExampleRecord, table_name="label_per_datum"):
    dataset_id: str
    model_id: str
    true_label: int
    predicted_label: int


class LabelOutputs(CapabilityOutputsBase):
    value: float = 0.5
    with_payload: bool = True


class LabelRun(CapabilityRunBase[CapabilityConfigBase, LabelOutputs]):
    def extract(self) -> list[BaseRecord]:
        if not self.outputs.with_payload:
            return []
        return [LabelPayloadRecord(run_uid=self.run_uid, value=self.outputs.value)]

    def extract_per_example(self) -> list[RecordBatch]:
        return [
            RecordBatch.from_columns(
                LabelPerDatumRecord,
                {
                    "run_uid": self.run_uid,
                    "datum_index": [0, 1],
                    "datum_id": ["a", "b"],
                    "datum_id_scheme": "index",
                    "dataset_id": self.dataset_metadata[0]["id"],
                    "model_id": self.model_metadata[0]["id"],
                    "true_label": [0, 1],
                    "predicted_label": [1, 1],
                },
            )
        ]


def _run(
    datasets: list[RunDatasetMetadata] | None = None,
    models: list[RunModelMetadata] | None = None,
    *,
    with_payload: bool = True,
) -> LabelRun:
    return LabelRun(
        capability_id="label-capability",
        config=CapabilityConfigBase(),
        dataset_metadata=datasets if datasets is not None else [{"id": "ds-1", "index2label": {0: "cat", 1: "dog"}}],
        model_metadata=models if models is not None else [{"id": "model-1", "index2label": {1: "DOG", 0: "CAT"}}],
        metric_metadata=[],
        outputs=LabelOutputs(with_payload=with_payload),
    )


@pytest.fixture
def store(tmp_path) -> AnalyticsStore:
    return AnalyticsStore(ParquetBackend(str(tmp_path / "store")))


def _labels(store: AnalyticsStore) -> list[tuple]:
    return store.query_sql(
        "SELECT run_uid, source, entity_id, class_index, class_name FROM class_labels "
        "ORDER BY source, entity_id, class_index"
    ).rows()


def test_the_store_writes_each_dataset_and_model_index2label(store: AnalyticsStore) -> None:
    run = _run()
    store.write([run])

    assert _labels(store) == [
        (run.run_uid, "dataset", "ds-1", 0, "cat"),
        (run.run_uid, "dataset", "ds-1", 1, "dog"),
        (run.run_uid, "model", "model-1", 0, "CAT"),
        (run.run_uid, "model", "model-1", 1, "DOG"),
    ]
    schema = store.describe_table("class_labels")
    assert (schema["source"], schema["class_index"], schema["class_name"]) == ("String", "Int64", "String")


def test_entity_id_tells_the_datasets_of_a_run_apart(store: AnalyticsStore) -> None:
    run = _run(datasets=[{"id": "ref", "index2label": {0: "cat"}}, {"id": "eval", "index2label": {0: "kitten"}}])
    store.write([run])

    rows = store.query_sql("SELECT entity_id, class_name FROM class_labels WHERE source = 'dataset'").rows()
    assert sorted(rows) == [("eval", "kitten"), ("ref", "cat")]


def test_runs_without_index2label_write_no_rows(store: AnalyticsStore) -> None:
    store.write([_run(datasets=[{"id": "ds-1"}], models=[{"id": "model-1"}])])

    assert "class_labels" not in store.list_tables()
    assert "label_payload" in store.list_tables()


def test_runs_without_runs_rows_write_no_class_labels(store: AnalyticsStore) -> None:
    with pytest.warns(UserWarning, match="were not written"):
        store.write([_run(with_payload=False)])

    assert "class_labels" not in store.list_tables()


def test_class_labels_are_deduplicated_within_and_across_writes(store: AnalyticsStore) -> None:
    run = _run()
    store.write([run, run])
    store.write([run])

    assert len(_labels(store)) == 4


def test_class_labels_are_not_a_run_payload(store: AnalyticsStore) -> None:
    run = _run()
    receipt = store.write_with_receipt([run])

    assert "/label_payload/" in store.get_run_uri(run.run_uid)
    assert receipt.resolve_run_uri(run.run_uid) == store.get_run_uri(run.run_uid)


def test_class_labels_name_per_example_labels(store: AnalyticsStore) -> None:
    """The query in the analytics store tables reference works."""
    store.write([_run()])

    result = store.query_sql("""
        SELECT p.datum_id, t.class_name AS true_class, m.class_name AS predicted_class
        FROM label_per_datum p
        JOIN class_labels t
          ON t.run_uid = p.run_uid AND t.entity_id = p.dataset_id
          AND t.class_index = p.true_label
        JOIN class_labels m
          ON m.run_uid = p.run_uid AND m.entity_id = p.model_id
          AND m.class_index = p.predicted_label
        WHERE t.source = 'dataset' AND m.source = 'model'
        ORDER BY p.datum_id
    """)

    assert result.rows() == [("a", "cat", "DOG"), ("b", "dog", "DOG")]


def test_source_is_dataset_or_model() -> None:
    with pytest.raises(ValueError, match="source"):
        ClassLabelRecord(run_uid="r", source="metric", entity_id="m", class_index=0, class_name="x")  # type: ignore[arg-type]


def test_runs_rows_are_written_after_their_versions_and_class_labels(store: AnalyticsStore) -> None:
    # The first run has no class labels, so the second run's are first seen after the first run's runs rows.
    runs = [_run(datasets=[{"id": "ds-0"}], models=[{"id": "model-0"}]), _run()]

    tables = list(dict.fromkeys(record.table_name for record in store._collect_records(runs)))

    assert tables[0] == "label_payload"
    assert tables[-1] == "runs"
    assert "class_labels" in tables


def test_rewrites_are_deduplicated_with_other_runs_stored(store: AnalyticsStore) -> None:
    first, second = _run(), _run(datasets=[{"id": "ds-2", "index2label": {0: "cat"}}])
    store.write([first])
    store.write([second])
    store.write([first, second])

    assert store.query_sql("SELECT COUNT(*) FROM label_payload").item() == 2
    assert store.query_sql("SELECT COUNT(*) FROM label_per_datum").item() == 4
    assert store.query_sql("SELECT COUNT(*) FROM class_labels").item() == 7
    runs = store.query_sql("SELECT run_uid, COUNT(*) AS n FROM runs GROUP BY run_uid").rows()
    assert len(runs) == 2
