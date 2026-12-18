import copy
import re
import warnings
from typing import Any

import numpy as np
import polars as pl
import pydantic
import pytest
import torch

from checkmaite.core._common.detection_target import DetectionTarget
from checkmaite.core._common.maite_evaluation_capability import NO_NUMERIC_RESULT_KEY, MaiteEvaluationBase
from checkmaite.core._common.per_example_evaluation import PerExampleMetric, build_record_batches
from checkmaite.core.analytics_store import AnalyticsStore, ParquetBackend
from checkmaite.core.image_classification._per_example_evaluation import ICPerExampleMetric
from checkmaite.core.image_classification.maite_evaluation_capability import MaiteEvaluation as ICMaiteEvaluation
from checkmaite.core.object_detection._per_example_evaluation import (
    MaiteEvaluationODPerBoxRecord,
    ODPerExampleMetric,
    box_iou,
    match_detections,
)
from checkmaite.core.object_detection.maite_evaluation_capability import MaiteEvaluation as ODMaiteEvaluation
from checkmaite.core.object_detection.maite_evaluation_capability import MaiteEvaluationConfig as ODConfig
from tests.conftest import (
    DEFAULT_IC_DATASET_TARGETS,
    DEFAULT_IC_METRIC_RESPONSE,
    DEFAULT_IC_MODEL_PREDICTIONS,
    FakeICDataset,
    FakeICMetric,
    FakeICModel,
    FakeODModel,
)

OUTCOMES = ("tp", "fp_duplicate", "fp_class", "fp_localization", "fp_background", "fn")

# --- matching ----------------------------------------------------------------

GT_BOXES = np.array([[0, 0, 10, 10], [20, 20, 30, 30], [50, 50, 60, 60]], dtype=float)
GT_LABELS = np.array([1, 2, 1])
PRED_BOXES = np.array(
    [
        [0, 0, 10, 10],  # tp on gt 0
        [0, 0, 10, 9],  # duplicate of gt 0
        [20, 20, 30, 30],  # right place, wrong class (gt 1 is class 2)
        [50, 50, 58, 53],  # same class as gt 2, IoU 0.24
        [80, 80, 90, 90],  # nothing there
    ],
    dtype=float,
)
PRED_LABELS = np.array([1, 1, 1, 1, 3])
PRED_SCORES = np.array([0.9, 0.8, 0.7, 0.6, 0.5])


def test_box_iou() -> None:
    iou = box_iou(np.array([[0, 0, 10, 10]], dtype=float), np.array([[5, 0, 15, 10], [20, 20, 21, 21]], dtype=float))
    np.testing.assert_allclose(iou, [[1 / 3, 0.0]])
    assert box_iou(np.zeros((0, 4)), GT_BOXES).shape == (0, 3)


def test_match_detections_classifies_every_error() -> None:
    match = match_detections(PRED_BOXES, PRED_LABELS, PRED_SCORES, GT_BOXES, GT_LABELS, 0.5)

    assert [OUTCOMES[code] for code in match["pred_outcome"]] == [
        "tp",
        "fp_duplicate",
        "fp_class",
        "fp_localization",
        "fp_background",
    ]
    assert match["pred_other"].tolist() == [0, 0, 1, 2, -1]
    np.testing.assert_allclose(match["pred_iou"][:4], [1.0, 0.9, 1.0, 0.24])
    assert np.isnan(match["pred_iou"][4])
    assert match["gt_match"].tolist() == [0, -1, -1]
    np.testing.assert_allclose(match["gt_iou"][0], 1.0)


def test_match_detections_prefers_higher_scores_regardless_of_order() -> None:
    # The lower-scored detection comes first but must not take the match.
    match = match_detections(PRED_BOXES[[1, 0]], PRED_LABELS[[1, 0]], np.array([0.1, 0.9]), GT_BOXES, GT_LABELS, 0.5)
    assert [OUTCOMES[code] for code in match["pred_outcome"]] == ["fp_duplicate", "tp"]
    assert match["gt_match"].tolist() == [1, -1, -1]


def test_match_detections_with_no_boxes() -> None:
    empty = match_detections(np.zeros((0, 4)), np.zeros(0, int), np.zeros(0), GT_BOXES, GT_LABELS, 0.5)
    assert empty["gt_match"].tolist() == [-1, -1, -1]
    no_gt = match_detections(PRED_BOXES, PRED_LABELS, PRED_SCORES, np.zeros((0, 4)), np.zeros(0, int), 0.5)
    assert set(no_gt["pred_outcome"].tolist()) == {OUTCOMES.index("fp_background")}


def test_outcomes_do_not_depend_on_a_score_threshold() -> None:
    """Filtering detections by score never changes the outcome of the ones kept."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        n_gt, n_pred = rng.integers(0, 6), rng.integers(0, 12)
        gt = rng.uniform(0, 50, (n_gt, 2))
        gt_boxes = np.hstack([gt, gt + rng.uniform(5, 20, (n_gt, 2))])
        jitter = rng.uniform(-4, 4, (n_pred, 4))
        source = rng.integers(0, max(n_gt, 1), n_pred)
        pred_boxes = (gt_boxes[source] if n_gt else np.tile([0, 0, 10, 10], (n_pred, 1))) + jitter
        pred_labels, gt_labels = rng.integers(0, 2, n_pred), rng.integers(0, 2, n_gt)
        scores = rng.uniform(0, 1, n_pred)
        full = match_detections(pred_boxes, pred_labels, scores, gt_boxes, gt_labels, 0.5)
        for threshold in (0.25, 0.5, 0.75):
            kept = np.flatnonzero(scores >= threshold)
            part = match_detections(pred_boxes[kept], pred_labels[kept], scores[kept], gt_boxes, gt_labels, 0.5)
            np.testing.assert_array_equal(part["pred_outcome"], full["pred_outcome"][kept])
            matched_scores = np.where(full["gt_match"] >= 0, np.append(scores, -1.0)[full["gt_match"]], -1.0)
            detected_full = matched_scores >= threshold
            np.testing.assert_array_equal(part["gt_match"] >= 0, detected_full)


# --- collecting metrics ------------------------------------------------------


def _od_target(boxes: np.ndarray, labels: np.ndarray, scores: np.ndarray) -> DetectionTarget:
    return DetectionTarget(boxes=torch.as_tensor(boxes), labels=torch.as_tensor(labels), scores=torch.as_tensor(scores))


def test_od_metric_columns() -> None:
    metric = ODPerExampleMetric(iou_threshold=0.5, min_score=0.55, score_threshold=0.75)
    prediction = _od_target(PRED_BOXES, PRED_LABELS, PRED_SCORES)
    target = _od_target(GT_BOXES, GT_LABELS, np.ones(3))
    metric.update([prediction], [target], [{"id": "img-a", "weather": "rain"}])
    result = metric.compute()

    per_box = result["tables"]["maite_evaluation_od_per_box"]
    # The 0.5-scored detection is below min_score and left out.
    assert per_box["box_index"].tolist() == [0, 1, 2, 3, 0, 1, 2]
    assert per_box["kind"].tolist() == [0, 0, 0, 0, 1, 1, 1]
    assert [OUTCOMES[code] for code in per_box["outcome"]] == [
        "tp",
        "fp_duplicate",
        "fp_class",
        "fp_localization",
        "tp",
        "fn",
        "fn",
    ]
    assert per_box["outcome_box_index"].tolist() == [0, 0, 1, 2, 0, -1, -1]
    np.testing.assert_allclose(per_box["score"][:5], [0.9, 0.8, 0.7, 0.6, 0.9])

    per_datum = result["tables"]["maite_evaluation_od_per_datum"]
    assert {name: values.tolist() for name, values in per_datum.items() if name != "mean_tp_iou"} == {
        "datum_index": [0],
        "n_gt": [3],
        "n_pred": [2],
        "tp": [1],
        "fp": [1],
        "fn": [2],
    }
    assert result["metadata_ids"] == ["img-a"]
    assert result["tables"]["datum_factors"]["factor"] == ["weather"]


def test_od_metric_uses_largest_class_score() -> None:
    metric = ODPerExampleMetric(iou_threshold=0.5, min_score=0.0, score_threshold=0.5)
    prediction = _od_target(GT_BOXES[:1], np.array([1]), np.array([[0.1, 0.8, 0.1]]))
    metric.update([prediction], [_od_target(GT_BOXES[:1], np.array([1]), np.ones(1))], [{"id": 0}])
    per_box = metric.compute()["tables"]["maite_evaluation_od_per_box"]
    np.testing.assert_allclose(per_box["score"], [0.8, 0.8])


def _single_box_run(prediction_box: list[float], label: int = 1, min_score: float | None = 0.0) -> dict[str, Any]:
    metric = ODPerExampleMetric(iou_threshold=0.5, min_score=min_score, score_threshold=0.5)
    prediction = _od_target(np.array([prediction_box]), np.array([label]), np.array([0.9]))
    target = _od_target(np.array([[0.0, 0.0, 1.0, 1.0]]), np.array([label]), np.ones(1))
    metric.update([prediction], [target], [{"id": "img"}])
    return metric.compute()


def _per_box_frame(result: dict[str, Any], min_score: float | None = 0.0) -> pl.DataFrame:
    _datums, batch = build_record_batches(
        run_uid="r",
        dataset_id="ds",
        model_id="m",
        datum_ids=["img"],
        datum_id_schemes=["metadata"],
        tables={"maite_evaluation_od_per_box": result["tables"]["maite_evaluation_od_per_box"]},
        settings={"iou_threshold": 0.5, "min_score": min_score},
        metric_type=ODPerExampleMetric,
    )
    return batch.frame


def test_outcome_box_index_names_the_box_that_decided_the_outcome() -> None:
    metric = ODPerExampleMetric(iou_threshold=0.5, min_score=0.0, score_threshold=0.5)
    prediction = _od_target(PRED_BOXES, PRED_LABELS, PRED_SCORES)
    metric.update([prediction], [_od_target(GT_BOXES, GT_LABELS, np.ones(3))], [{"id": "img"}])
    frame = _per_box_frame(metric.compute())
    rows = frame.select("kind", "box_index", "outcome", "outcome_box_index").rows()
    assert rows == [
        # A detection's matched ground-truth box, or the one that decided its false positive.
        ("prediction", 0, "tp", 0),
        ("prediction", 1, "fp_duplicate", 0),
        ("prediction", 2, "fp_class", 1),
        ("prediction", 3, "fp_localization", 2),
        ("prediction", 4, "fp_background", None),
        # A ground-truth box's matched detection.
        ("ground_truth", 0, "tp", 0),
        ("ground_truth", 1, "fn", None),
        ("ground_truth", 2, "fn", None),
    ]


def test_stored_boxes_and_ious_explain_the_outcome() -> None:
    # IoU 0.49999999 is just below the threshold: a float32 cache would round it, and x1, to 0.5.
    frame = _per_box_frame(_single_box_run([0.0, 0.0, 0.49999999, 1.0]))
    prediction = frame.filter(pl.col("kind") == "prediction").row(0, named=True)
    assert prediction["outcome"] == "fp_localization"
    assert prediction["x1"] == 0.49999999
    assert prediction["iou"] == pytest.approx(0.49999999, abs=1e-12)
    assert prediction["iou"] < 0.5


def test_large_labels_are_not_wrapped() -> None:
    frame = _per_box_frame(_single_box_run([0.0, 0.0, 1.0, 1.0], label=2**31))
    assert frame["label"].to_list() == [2**31, 2**31]
    assert frame["outcome"].to_list() == ["tp", "tp"]


def test_built_batches_use_string_columns() -> None:
    frame = _per_box_frame(_single_box_run([0.0, 0.0, 1.0, 1.0]))
    assert dict(frame.schema) == MaiteEvaluationODPerBoxRecord.polars_schema()
    for name in ("outcome", "kind", "datum_id_scheme", "run_uid", "dataset_id", "model_id", "datum_id"):
        assert frame.schema[name] == pl.String()
    assert frame["kind"].to_list() == ["prediction", "ground_truth"]


def test_build_record_batches_rejects_unknown_schemes() -> None:
    with pytest.raises(ValueError, match="datum_id_scheme"):
        build_record_batches(
            run_uid="r",
            dataset_id="ds",
            model_id="m",
            datum_ids=["img"],
            datum_id_schemes=["hash"],
            tables={
                "datum_factors": {
                    "datum_index": np.array([0]),
                    "factor": ["a"],
                    "value_str": ["x"],
                    "value_num": [None],
                }
            },
            settings={},
            metric_type=PerExampleMetric,
        )


def test_counting_threshold_must_not_be_below_the_retention_floor() -> None:
    with pytest.raises(ValueError, match="min_score"):
        ODPerExampleMetric(iou_threshold=0.5, min_score=0.8, score_threshold=0.5)
    with pytest.raises(pydantic.ValidationError, match="per_example_min_score .* must not exceed"):
        ODConfig(per_example_min_score=0.8, per_example_score_threshold=0.5)
    config = ODConfig(per_example_min_score=0.5, per_example_score_threshold=0.5)
    assert config.per_example_min_score == config.per_example_score_threshold


@pytest.mark.parametrize(
    ("field", "value"),
    [("per_example_iou_threshold", 0.75), ("per_example_min_score", 0.1), ("per_example_score_threshold", 0.6)],
)
def test_od_per_example_settings_are_rejected_without_per_example(field: str, value: float) -> None:
    with pytest.raises(pydantic.ValidationError, match=rf"{field} \({value}\) has no effect unless per_example=True"):
        ODConfig(per_example=False, **{field: value})
    assert getattr(ODConfig(**{field: value}), field) == value
    with pytest.raises(
        pydantic.ValidationError,
        match=r"per_example_iou_threshold \(0\.75\), per_example_min_score \(0\.1\) have no effect unless",
    ):
        ODConfig(per_example=False, per_example_iou_threshold=0.75, per_example_min_score=0.1)


def test_od_per_example_settings_at_their_defaults_are_allowed_without_per_example(
    fake_od_model_default, fake_od_dataset_default, fake_od_metric_default
) -> None:
    config = ODConfig(
        per_example=False, per_example_iou_threshold=0.5, per_example_min_score=None, per_example_score_threshold=0.5
    )
    assert config == ODConfig(per_example=False)
    run = ODMaiteEvaluation().run(
        models=[fake_od_model_default],
        datasets=[fake_od_dataset_default],
        metrics=[fake_od_metric_default],
        config=config,
        use_cache=False,
    )
    assert run.outputs.per_example is None


def test_detections_with_negative_scores_are_kept_by_default(
    tmp_path, fake_od_dataset_default, fake_od_metric_default
) -> None:
    # Raw logits: the date detection of the default dataset, scored below zero.
    logit = DetectionTarget(
        boxes=torch.tensor([[301.84, 74.94, 351.46, 226.38]]), labels=torch.tensor([4]), scores=torch.tensor([-2.5])
    )
    run = ODMaiteEvaluation().run(
        models=[FakeODModel(prediction_data=[logit])],
        datasets=[fake_od_dataset_default],
        metrics=[fake_od_metric_default],
        use_cache=False,
    )
    assert run.config.per_example_min_score is None
    assert run.outputs.per_example is not None
    assert run.outputs.per_example.settings["min_score"] is None
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    store.write([run])
    detections = store.query_sql(
        "SELECT score, outcome, min_score FROM maite_evaluation_od_per_box WHERE kind = 'prediction'"
    )
    assert detections.rows() == [(-2.5, "tp", None)] * len(fake_od_dataset_default)


def test_a_set_min_score_still_drops_detections_below_it() -> None:
    prediction = _od_target(PRED_BOXES[:3], PRED_LABELS[:3], np.array([2.0, -0.5, -3.0]))
    target = _od_target(GT_BOXES, GT_LABELS, np.ones(3))
    kept: dict[float | None, list[int]] = {}
    for min_score in (None, -1.0, 0.0):
        per_box = _od_run(prediction, target, min_score=min_score)["tables"]["maite_evaluation_od_per_box"]
        kept[min_score] = per_box["box_index"][per_box["kind"] == 0].tolist()
    assert kept == {None: [0, 1, 2], -1.0: [0, 1], 0.0: [0]}


def test_no_min_score_is_null_in_the_settings_and_metric_id() -> None:
    assert ODConfig().per_example_min_score is None
    assert ODConfig(per_example_min_score=-5.0).per_example_min_score == -5.0
    metric = ODMaiteEvaluation()._per_example_metric(ODConfig())
    assert metric.min_score is None
    assert metric.settings == {"iou_threshold": 0.5, "min_score": None, "score_threshold": 0.5}
    # JSON null in the hashed settings, so the ID is deterministic and differs from a floor of 0.
    assert metric.metadata["id"] == "checkmaite.per-example.object_detection.v1:" + _digest(
        {"schema": 1, "iou_threshold": 0.5, "min_score": None, "score_threshold": 0.5}
    )
    assert metric.metadata["id"] == ODMaiteEvaluation()._per_example_metric(ODConfig()).metadata["id"]
    floored = ODPerExampleMetric(iou_threshold=0.5, min_score=0.0, score_threshold=0.5)
    assert metric.metadata["id"] != floored.metadata["id"]


def test_metric_id_depends_on_settings() -> None:
    first = ODPerExampleMetric(iou_threshold=0.5, min_score=0.0, score_threshold=0.5)
    second = ODPerExampleMetric(iou_threshold=0.75, min_score=0.0, score_threshold=0.5)
    assert first.metadata["id"] != second.metadata["id"]
    assert first.metadata["id"].startswith("checkmaite.per-example.object_detection.v1:")


def test_ic_metric_handles_index_targets_and_one_class() -> None:
    metric = ICPerExampleMetric()
    metric.update([torch.tensor([2.0])], [torch.tensor(0)], [{"id": 1}])
    table = metric.compute()["tables"]["maite_evaluation_ic_per_datum"]
    assert table["correct"].tolist() == [True]
    assert np.isnan(table["margin"][0])


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("rain", ("rain", None)),
        (True, ("true", 1.0)),
        (3, ("3", 3.0)),
        (np.float32(1.5), ("1.5", 1.5)),
        (float("nan"), ("nan", None)),
    ],
)
def test_flat_factors(value: Any, expected: tuple[str, float | None]) -> None:
    metric = ICPerExampleMetric()
    metric.update([torch.tensor([1.0, 0.0])], [torch.tensor([1.0, 0.0])], [{"id": 0, "f": value, "nested": [1]}])
    factors = metric.compute()["tables"]["datum_factors"]
    assert factors["factor"] == ["f"]
    assert (factors["value_str"][0], factors["value_num"][0]) == expected


# --- capability --------------------------------------------------------------


def _ic_dataset(**kwargs: Any) -> FakeICDataset:
    metadata = [{"id": f"img-{i}", "weather": "rain" if i < 10 else "sun", "altitude": i} for i in range(20)]
    return FakeICDataset(datum_metadata=metadata, **kwargs)


def test_ic_per_example_results_reach_the_store(tmp_path, fake_ic_model_default) -> None:
    run = ICMaiteEvaluation().run(
        models=[fake_ic_model_default], datasets=[_ic_dataset()], metrics=[FakeICMetric()], use_cache=False
    )
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    store.write([run])

    rows = store.query_sql("SELECT * FROM maite_evaluation_ic_per_datum ORDER BY datum_index")
    expected_predicted = [int(torch.argmax(p)) for p in DEFAULT_IC_MODEL_PREDICTIONS]
    expected_true = [int(torch.argmax(t)) for t in DEFAULT_IC_DATASET_TARGETS]
    assert rows["predicted_label"].to_list() == expected_predicted
    assert rows["true_label"].to_list() == expected_true
    assert rows["datum_id"].to_list() == [f"img-{i}" for i in range(20)]
    assert set(rows["datum_id_scheme"]) == {"metadata"}
    assert rows["augmentation_id"].null_count() == 20
    assert rows["model_id"].unique().to_list() == ["fake_ic_model"]
    np.testing.assert_allclose(
        rows["predicted_score"].to_numpy(), [float(p.max()) for p in DEFAULT_IC_MODEL_PREDICTIONS], rtol=1e-6
    )

    by_factor = store.query_sql(
        """
        SELECT f.value_str AS weather, AVG(CAST(p.correct AS DOUBLE)) AS accuracy, COUNT(*) AS n
        FROM maite_evaluation_ic_per_datum p
        JOIN datum_factors f ON f.dataset_id = p.dataset_id AND f.datum_index = p.datum_index
        WHERE f.factor = 'weather'
        GROUP BY f.value_str ORDER BY f.value_str
        """
    )
    # Images 13 and 17 are misclassified.
    assert by_factor.rows() == [("rain", 1.0, 10), ("sun", 0.8, 10)]
    altitude = store.query_sql("SELECT value_num FROM datum_factors WHERE factor = 'altitude' ORDER BY datum_index")
    assert altitude["value_num"].to_list() == [float(i) for i in range(20)]
    # Per-example tables never become the run's payload URI.
    assert "/maite_evaluation/" in store.get_run_uri(run.run_uid)


def test_class_labels_name_the_ic_per_datum_labels(tmp_path, fake_ic_model_default) -> None:
    """The class_labels query in the analytics store tables reference works on a real run."""
    dataset = _ic_dataset()
    run = ICMaiteEvaluation().run(
        models=[fake_ic_model_default], datasets=[dataset], metrics=[FakeICMetric()], use_cache=False
    )
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    store.write([run])

    named = store.query_sql(
        """
        SELECT p.datum_id, p.true_label, l.class_name AS true_class
        FROM maite_evaluation_ic_per_datum p
        JOIN class_labels l
          ON l.run_uid = p.run_uid AND l.entity_id = p.dataset_id
          AND l.class_index = p.true_label
        WHERE l.source = 'dataset'
        ORDER BY p.datum_index
        """
    )
    index2label = dataset.metadata["index2label"]
    assert named.height == 20
    assert named["true_class"].to_list() == [index2label[label] for label in named["true_label"]]


class _TaskWithoutPerExampleResults(ICMaiteEvaluation):
    """Stands in for a task, such as a plugin task, that adds no per-example tables of its own."""

    def _per_example_metric(self, config):
        return MaiteEvaluationBase._per_example_metric(self, config)


def test_every_task_gets_datum_ids_and_factors(tmp_path, fake_ic_model_default) -> None:
    capability = _TaskWithoutPerExampleResults()
    run = capability.run(
        models=[fake_ic_model_default], datasets=[_ic_dataset()], metrics=[FakeICMetric()], use_cache=False
    )
    assert run.outputs.per_example is not None
    assert run.outputs.per_example.datum_ids == [f"img-{i}" for i in range(20)]
    assert set(run.outputs.per_example.tables) == {"datum_factors"}

    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    store.write([run])
    assert "maite_evaluation_ic_per_datum" not in store.list_tables()
    weather = store.query_sql(
        "SELECT datum_id, value_str FROM datum_factors WHERE factor = 'weather' ORDER BY datum_index"
    )
    assert weather["datum_id"].to_list() == [f"img-{i}" for i in range(20)]


def test_per_example_can_be_turned_off(fake_ic_model_default) -> None:
    capability = ICMaiteEvaluation()
    config = capability._create_config().model_copy(update={"per_example": False})
    run = capability.run(
        models=[fake_ic_model_default],
        datasets=[_ic_dataset()],
        metrics=[FakeICMetric()],
        config=config,
        use_cache=False,
    )
    assert run.outputs.per_example is None
    assert run.extract_per_example() == []


def test_cached_predictions_give_the_same_per_example_results(fake_ic_model_default) -> None:
    capability = ICMaiteEvaluation()
    dataset = _ic_dataset()
    first = capability.run(models=[fake_ic_model_default], datasets=[dataset], metrics=[FakeICMetric()])
    other_metric = FakeICMetric(metric_metadata={"id": "another-metric"})
    second = capability.run(models=[fake_ic_model_default], datasets=[dataset], metrics=[other_metric])

    assert first.run_uid != second.run_uid
    assert first.outputs.per_example == second.outputs.per_example
    assert first.outputs.per_example is not None


def test_content_ids_are_not_used_yet(fake_ic_model_default) -> None:
    class ContentDataset(FakeICDataset):
        def datum_content_id(self, index: int) -> str:
            raise AssertionError("content IDs read the whole image, so no capability computes them yet")

    run = ICMaiteEvaluation().run(
        models=[fake_ic_model_default], datasets=[ContentDataset()], metrics=[FakeICMetric()], use_cache=False
    )
    assert run.outputs.per_example is not None
    assert run.outputs.per_example.datum_ids[:2] == ["0", "1"]
    assert set(run.outputs.per_example.datum_id_schemes) == {"metadata"}


def test_od_per_example_results_reach_the_store(
    tmp_path, fake_od_model_default, fake_od_dataset_default, fake_od_metric_default
) -> None:
    run = ODMaiteEvaluation().run(
        models=[fake_od_model_default],
        datasets=[fake_od_dataset_default],
        metrics=[fake_od_metric_default],
        use_cache=False,
    )
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    store.write([run])
    n_images = len(fake_od_dataset_default)

    per_box = store.query_sql(
        "SELECT kind, outcome, COUNT(*) AS n FROM maite_evaluation_od_per_box GROUP BY kind, outcome ORDER BY kind, outcome"
    )
    counts = {(kind, outcome): n for kind, outcome, n in per_box.rows()}
    assert sum(n for (kind, _), n in counts.items() if kind == "prediction") == 3 * n_images
    assert sum(n for (kind, _), n in counts.items() if kind == "ground_truth") == 3 * n_images
    assert counts[("prediction", "tp")] == n_images  # the date detection
    assert counts[("prediction", "fp_class")] == n_images  # eggplant on the banana
    assert counts[("ground_truth", "tp")] == n_images

    per_datum = store.query_sql("SELECT * FROM maite_evaluation_od_per_datum")
    assert per_datum.height == n_images
    assert per_datum["score_threshold"].unique().to_list() == [0.5]
    assert per_datum["iou_threshold"].unique().to_list() == [0.5]
    # 0.9 and 0.7 detections count at the default 0.5 score threshold.
    assert per_datum.select("n_gt", "n_pred", "tp", "fp", "fn").unique().rows() == [(3, 2, 1, 1, 2)]


def test_od_per_example_tables_of_two_runs_join_and_group(
    tmp_path, fake_od_model_default, fake_od_dataset_default, fake_od_metric_default
) -> None:
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    capability = ODMaiteEvaluation()
    kwargs = {
        "models": [fake_od_model_default],
        "datasets": [fake_od_dataset_default],
        "metrics": [fake_od_metric_default],
    }
    first = capability.run(**kwargs, use_cache=False)
    second = capability.run(**kwargs, config=ODConfig(per_example_iou_threshold=0.75), use_cache=False)
    store.write([first])
    store.write([second])
    store.write([first])  # a no-op
    n_images = len(fake_od_dataset_default)

    # Per-example run_uid joins the runs table.
    by_run = store.query_sql(
        """
        SELECT p.run_uid, r.entity_id AS model, p.outcome, COUNT(*) AS n
        FROM maite_evaluation_od_per_box p
        JOIN runs r ON p.run_uid = r.run_uid
        WHERE r.entity_type = 'model' AND p.kind = 'ground_truth'
        GROUP BY p.run_uid, r.entity_id, p.outcome
        ORDER BY p.run_uid, p.outcome
        """
    )
    assert set(by_run["run_uid"]) == {first.run_uid, second.run_uid}
    assert by_run.group_by("run_uid").agg(pl.col("n").sum())["n"].to_list() == [3 * n_images] * 2
    # Stored as text, outcomes sort alphabetically, not in the Literal's order.
    assert by_run.filter(pl.col("run_uid") == first.run_uid)["outcome"].to_list() == ["fn", "tp"]

    # Within a run, rows join on (run_uid, datum_index); per-box rows are keyed by kind and box_index too.
    keyed = store.query_sql(
        """
        SELECT b.run_uid, b.datum_index, b.kind, b.box_index, COUNT(*) AS n
        FROM maite_evaluation_od_per_box b
        JOIN maite_evaluation_od_per_datum d ON b.run_uid = d.run_uid AND b.datum_index = d.datum_index
        GROUP BY b.run_uid, b.datum_index, b.kind, b.box_index
        HAVING COUNT(*) > 1
        """
    )
    assert keyed.is_empty()


def test_od_per_example_settings_do_not_change_postprocessor_identity() -> None:
    capability = ODMaiteEvaluation()
    base = ODConfig(confidence_threshold=0.1)
    changed = base.model_copy(update={"per_example_iou_threshold": 0.75, "per_example_min_score": 0.2})
    assert capability._cpu_prediction_postprocessor(base)[1] == capability._cpu_prediction_postprocessor(changed)[1]


def _documented_queries() -> list[str]:
    """The SQL expressions of the ``store.query_sql`` calls of the per-example section of the save & query guide.

    An expression may be an f-string naming ``run``, ``run_a``, ``run_b``, ``shift_run`` or
    ``cleaning_run``; :func:`_sql` evaluates it.
    """
    import ast
    import re
    from pathlib import Path

    guide = Path(__file__).parents[3] / "docs" / "get-started" / "saving_querying_results.md"
    section = guide.read_text().split("## 4. Per-example results", 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"```python\n(.*?)```", section, flags=re.DOTALL)
    queries = []
    for block in blocks:
        call = ast.parse(block).body[0].value  # type: ignore[attr-defined]
        queries.append(ast.unparse(call.args[0]))
    return queries


def _sql(query: str, **runs: Any) -> str:
    """The SQL of a documented query, with the guide's run names set to ``runs``."""
    # The guide's own code, from this repository.
    return eval(query, {}, runs)  # noqa: S307


@pytest.mark.usefixtures("tiny_shift_feature_extractor")  # the queries need Shift's table, not real embeddings
def test_documented_per_example_queries_run(
    tmp_path, fake_ic_model_default, fake_od_model_default, fake_od_dataset_default, fake_od_metric_default
) -> None:
    from checkmaite.core._common.dataeval_shift_capability import DataevalShiftBase
    from checkmaite.core.image_classification.dataeval_cleaning_capability import DataevalCleaning

    class ODShift(DataevalShiftBase):
        task = "object_detection"

    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    ic_dataset = _ic_dataset()
    ic_run = ICMaiteEvaluation().run(models=[fake_ic_model_default], datasets=[ic_dataset], metrics=[FakeICMetric()])
    od_run = ODMaiteEvaluation().run(
        models=[fake_od_model_default], datasets=[fake_od_dataset_default], metrics=[fake_od_metric_default]
    )
    shift_run = ODShift().run(datasets=[fake_od_dataset_default, fake_od_dataset_default])
    cleaning_run = DataevalCleaning().run(datasets=[ic_dataset])
    store.write([ic_run, od_run, shift_run, cleaning_run])

    queries = _documented_queries()
    assert len(queries) == 8
    runs = [{"run": ic_run}] * 2 + [{"run": od_run}] * 3 + [{"run_a": ic_run, "run_b": ic_run}]
    runs += [{"run": od_run, "shift_run": shift_run}, {"run": ic_run, "cleaning_run": cleaning_run}]
    results = [store.query_sql(_sql(query, **names)) for query, names in zip(queries, runs, strict=True)]
    assert results[0].height == 2  # the two misclassified images
    assert results[1].filter(results[1]["factor"] == "weather")["accuracy"].to_list() == [0.8, 1.0]
    assert results[3].height > 0
    assert results[6]["missed"].sum() > 0
    assert results[7]["images"].sum() == len(ic_dataset)


def test_per_example_results_survive_the_run_cache(
    fake_od_model_default, fake_od_dataset_default, fake_od_metric_default
) -> None:
    capability = ODMaiteEvaluation()
    kwargs = {
        "models": [fake_od_model_default],
        "datasets": [fake_od_dataset_default],
        "metrics": [fake_od_metric_default],
    }
    first = capability.run(**kwargs)
    cached = capability.run(**kwargs)

    assert cached.outputs.per_example == first.outputs.per_example
    assert [
        batch.frame.drop("created_at").equals(other.frame.drop("created_at"))
        for batch, other in zip(cached.extract_per_example(), first.extract_per_example(), strict=True)
    ] == [True, True, True]


def test_per_example_settings_are_part_of_the_run_uid(fake_ic_model_default) -> None:
    capability = ICMaiteEvaluation()
    default = capability._create_config()
    assert default.per_example is True

    def uid(config):
        return ICMaiteEvaluation._RUN_TYPE.compute_uid(
            capability_id=capability.id,
            config=config,
            dataset_metadata=[{"id": "ds"}],
            model_metadata=[{"id": "m"}],
            metric_metadata=[{"id": "metric"}],
            versions=capability.cache_versions(),
        )

    assert (
        len(
            {
                uid(default),
                uid(default.model_copy(update={"per_example": False})),
            }
        )
        == 2
    )


# --- review round 2 ------------------------------------------------------------


def _ic_run(predictions: list[Any], targets: list[Any]) -> dict[str, Any]:
    metric = ICPerExampleMetric()
    metric.update(predictions, targets, [{"id": i} for i in range(len(predictions))])
    return metric.compute()


def _od_run(prediction: Any, target: Any, **settings: float | None) -> dict[str, Any]:
    metric = ODPerExampleMetric(**{"iou_threshold": 0.5, "min_score": 0.0, "score_threshold": 0.5, **settings})
    empty = _od_target(np.zeros((0, 4)), np.zeros(0, int), np.zeros(0))
    metric.update([empty, prediction], [empty, target], [{}, {}])
    return metric.compute()


def test_bfloat16_and_float8_tensors_are_converted() -> None:
    scores = torch.tensor([0.1, 0.7, 0.2])
    result = _ic_run([scores.to(torch.bfloat16)], [torch.tensor(1)])
    table = result["tables"]["maite_evaluation_ic_per_datum"]
    assert result["failure"] is None
    assert table["predicted_label"].tolist() == [1]
    assert table["predicted_score"][0] == float(scores.to(torch.bfloat16).float()[1])

    prediction = DetectionTarget(
        boxes=torch.as_tensor(PRED_BOXES).to(torch.bfloat16),
        labels=torch.as_tensor(PRED_LABELS),
        scores=torch.as_tensor(PRED_SCORES).to(torch.bfloat16),
    )
    per_box = _od_run(prediction, _od_target(GT_BOXES, GT_LABELS, np.ones(3)))["tables"]["maite_evaluation_od_per_box"]
    # Every coordinate and score here is exact in bfloat16 but 0.7, 0.6 and 0.5, which round.
    assert [OUTCOMES[code] for code in per_box["outcome"][:5]] == [
        "tp",
        "fp_duplicate",
        "fp_class",
        "fp_localization",
        "fp_background",
    ]
    np.testing.assert_allclose(per_box["score"][:5], PRED_SCORES, rtol=1e-2)


def _failure(result: dict[str, Any]) -> str:
    assert result["tables"] == {}
    assert result["metadata_ids"] == []
    assert result["failure"] is not None
    return result["failure"]


@pytest.mark.parametrize(
    ("prediction", "target", "reason"),
    [
        (torch.tensor([0.1, float("nan"), 0.2]), torch.tensor(1), "NaN or \\+inf score"),
        (torch.tensor([float("nan")] * 3), torch.tensor(1), "NaN or \\+inf score"),
        (torch.tensor([0.1, float("inf"), 0.2]), torch.tensor(1), "NaN or \\+inf score"),
        (torch.tensor([0.1, 0.7, 0.2]), torch.tensor(1.9), "1.9 is not a whole number"),
        (torch.tensor([0.1, 0.7, 0.2]), torch.tensor(3), "not a class index in \\[0, 3\\)"),
        (torch.tensor([0.1, 0.7, 0.2]), torch.tensor(-1), "not a class index"),
        (torch.tensor([0.1, 0.7, 0.2]), torch.zeros(3), "no single largest value"),
        (torch.tensor([0.1, 0.7, 0.2]), torch.tensor([1.0, 0.0]), "has 2 values; expected a class index or 3"),
        (torch.zeros((2, 3)), torch.tensor(1), "shape \\(2, 3\\)"),
        (torch.zeros(0), torch.tensor(0), "0 scores"),
    ],
)
def test_malformed_ic_inputs_stop_collection(prediction: Any, target: Any, reason: str) -> None:
    good = torch.tensor([0.1, 0.7, 0.2])
    failure = _failure(_ic_run([good, prediction], [torch.tensor(1), target]))
    assert failure.startswith("datum 1: ")
    assert re.search(reason, failure)


def test_valid_ic_edge_cases() -> None:
    result = _ic_run(
        [
            torch.tensor([-3.0, float("-inf"), -1.0]),  # logits, one masked
            torch.tensor([[0.1, 0.7, 0.2]]),  # (1, n_classes)
            torch.tensor([0.1, 0.7, 0.2]),
            torch.tensor([0.5, 0.2, 0.3]),
        ],
        [torch.tensor(2.0), torch.tensor([0.05, 0.9, 0.05]), torch.tensor([[0, 0, 1]]), np.int64(0)],
    )
    table = result["tables"]["maite_evaluation_ic_per_datum"]
    assert table["true_label"].tolist() == [2, 1, 2, 0]
    assert table["predicted_label"].tolist() == [2, 1, 1, 0]
    assert table["true_label_score"].tolist() == pytest.approx([-1.0, 0.7, 0.2, 0.5])


def test_ic_class_count_must_not_change_between_batches() -> None:
    metric = ICPerExampleMetric()
    metric.update([torch.tensor([0.1, 0.9])], [torch.tensor(1)], [{}])
    metric.update([torch.tensor([0.1, 0.9, 0.0])], [torch.tensor(1)], [{}])
    assert _failure(metric.compute()) == "datum 1: the prediction has 3 scores; expected 2"


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"boxes": np.array([[0, 0, float("nan"), 1]])}, "NaN or infinite coordinate"),
        ({"scores": np.array([float("inf")])}, "NaN or infinite score"),
        ({"scores": np.array([float("nan")])}, "NaN or infinite score"),
        ({"labels": np.array([1.9])}, "not a whole number"),
        ({"labels": np.array([-1])}, "negative label"),
        ({"boxes": np.array([[0, 0, 1]])}, "shape \\(1, 3\\)"),
        ({"labels": np.array([1, 1])}, "1 boxes but 2 labels"),
        ({"scores": np.array([0.9, 0.8])}, "scores of shape \\(2,\\)"),
        ({"scores": np.zeros((1, 0))}, "scores of shape \\(1, 0\\)"),
    ],
)
def test_malformed_od_predictions_stop_collection(change: dict[str, np.ndarray], reason: str) -> None:
    fields = {"boxes": np.array([[0.0, 0.0, 1.0, 1.0]]), "labels": np.array([1]), "scores": np.array([0.9]), **change}
    target = _od_target(np.array([[0.0, 0.0, 1.0, 1.0]]), np.array([1]), np.ones(1))
    failure = _failure(_od_run(_od_target(**fields), target))
    assert failure.startswith("datum 1: ")
    assert re.search(reason, failure)


def test_malformed_od_targets_stop_collection() -> None:
    prediction = _od_target(np.array([[0.0, 0.0, 1.0, 1.0]]), np.array([1]), np.array([0.9]))
    failure = _failure(_od_run(prediction, _od_target(np.array([[0.0, 0.0, 1.0, 1.0]]), np.array([2.5]), np.ones(1))))
    assert failure == "datum 1: the ground truth have a label that is not a whole number"
    # Low scores are valid and left out by min_score; empty boxes may come in any empty shape.
    valid = _od_run(prediction, _od_target(np.zeros(0), np.zeros(0), np.zeros(0)), min_score=0.95, score_threshold=0.95)
    assert valid["failure"] is None
    assert "maite_evaluation_od_per_box" not in valid["tables"]
    assert valid["tables"]["maite_evaluation_od_per_datum"]["n_pred"].tolist() == [0, 0]


def test_unexpected_errors_name_the_datum_and_stop_collection() -> None:
    metric = ODPerExampleMetric(iou_threshold=0.5, min_score=0.0, score_threshold=0.5)
    good = _od_target(GT_BOXES, GT_LABELS, np.ones(3))
    metric.update([good, object()], [good, good], [{"id": "a", "f": 1}, {"id": "b"}])
    metric.update([good], [good], [{"id": "c"}])  # ignored after the failure
    failure = _failure(metric.compute())
    assert failure.startswith("datum 1: AttributeError")


def test_compute_errors_are_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    metric = ICPerExampleMetric()
    metric.update([torch.tensor([0.1, 0.9])], [torch.tensor(1)], [{}])

    def broken(_self: Any) -> Any:
        raise MemoryError("out of memory")

    monkeypatch.setattr(ICPerExampleMetric, "_compute", broken)
    assert _failure(metric.compute()) == "compute: MemoryError: out of memory"


def _bad_ic_dataset() -> FakeICDataset:
    targets = list(DEFAULT_IC_DATASET_TARGETS)
    targets[5] = torch.tensor(1.9)
    return FakeICDataset(targets=targets)


def test_failed_per_example_collection_leaves_the_evaluation_alone(tmp_path, fake_ic_model_default) -> None:
    with pytest.warns(UserWarning, match=r"Per-example results were not recorded .*: datum 5: the target label 1\.9"):
        run = ICMaiteEvaluation().run(
            models=[fake_ic_model_default], datasets=[_bad_ic_dataset()], metrics=[FakeICMetric()], use_cache=False
        )
    assert run.outputs.per_example is None
    (metric_result,) = run.outputs.metrics.values()
    assert metric_result.scalar_values == pytest.approx(
        {key: float(value) for key, value in DEFAULT_IC_METRIC_RESPONSE.items() if key != "per_class_flag"}
    )
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    store.write([run])
    assert "maite_evaluation" in store.list_tables()
    assert "maite_evaluation_datums" not in store.list_tables()


def test_failed_collection_with_a_nan_prediction(fake_ic_dataset_default) -> None:
    predictions = list(DEFAULT_IC_MODEL_PREDICTIONS)
    predictions[3] = torch.full_like(predictions[3], float("nan"))
    model = FakeICModel(prediction_data=predictions)
    with pytest.warns(UserWarning, match="datum 3: the prediction has a NaN"):
        run = ICMaiteEvaluation().run(
            models=[model], datasets=[fake_ic_dataset_default], metrics=[FakeICMetric()], use_cache=False
        )
    assert run.outputs.per_example is None
    assert run.outputs.metrics


@pytest.mark.parametrize("field", ["per_example_iou_threshold", "per_example_min_score", "per_example_score_threshold"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_thresholds_must_be_finite(field: str, value: float) -> None:
    with pytest.raises(pydantic.ValidationError):
        ODConfig(**{field: value})
    settings = {
        "iou_threshold": 0.5,
        "min_score": 0.0,
        "score_threshold": 0.5,
        field.removeprefix("per_example_"): value,
    }
    with pytest.raises(ValueError, match="must be finite"):
        ODPerExampleMetric(**settings)


def _assert_same_tables(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    assert actual.keys() == expected.keys()
    for table, columns in expected.items():
        assert actual[table].keys() == columns.keys()
        for name, values in columns.items():
            if isinstance(values, np.ndarray):
                np.testing.assert_array_equal(actual[table][name], values)
            else:
                assert actual[table][name] == values


def test_computed_results_do_not_change_with_later_updates() -> None:
    metric = ODPerExampleMetric(iou_threshold=0.5, min_score=0.0, score_threshold=0.5)
    prediction = _od_target(PRED_BOXES, PRED_LABELS, PRED_SCORES)
    target = _od_target(GT_BOXES, GT_LABELS, np.ones(3))
    metric.update([prediction], [target], [{"id": "a", "weather": "rain"}])
    first = metric.compute()
    snapshot = copy.deepcopy(first)
    metric.update([prediction], [target], [{"id": "b", "weather": "sun"}])
    second = metric.compute()

    _assert_same_tables(first["tables"], snapshot["tables"])
    assert first["metadata_ids"] == ["a"]
    for result in (first, second):
        for columns in result["tables"].values():
            assert len({len(values) for values in columns.values()}) == 1
    assert second["tables"]["datum_factors"]["value_str"] == ["rain", "sun"]
    assert len(second["tables"]["maite_evaluation_od_per_datum"]["datum_index"]) == 2
    # compute() can be called again and gives the same columns.
    _assert_same_tables(metric.compute()["tables"], second["tables"])


def test_equal_ious_match_the_first_ground_truth_box() -> None:
    # The detection overlaps both ground-truth boxes with IoU 1/3; pycocotools would take the last.
    gt_boxes = np.array([[0.0, 0.0, 10.0, 10.0], [10.0, 0.0, 20.0, 10.0]])
    match = match_detections(
        np.array([[5.0, 0.0, 15.0, 10.0]]), np.array([1]), np.array([0.9]), gt_boxes, np.array([1, 1]), 0.3
    )
    assert match["gt_match"].tolist() == [0, -1]


def _matrix_match_detections(pred_boxes, pred_labels, pred_scores, gt_boxes, gt_labels, iou_threshold):
    """The matching before it was done in blocks: the whole IoU matrix at once, kept as a reference."""
    n_pred, n_gt = len(pred_scores), len(gt_labels)
    ious = box_iou(pred_boxes, gt_boxes)
    same_class = pred_labels[:, None] == gt_labels[None, :]
    overlaps = ious >= iou_threshold
    gt_match = np.full(n_gt, -1, dtype=np.int64)
    pred_outcome = np.full(n_pred, OUTCOMES.index("fp_background"), dtype=np.int8)
    pred_other = np.full(n_pred, -1, dtype=np.int64)
    pred_iou = np.full(n_pred, np.nan)
    for pred in np.argsort(-pred_scores, kind="stable"):
        row = ious[pred]
        candidates = same_class[pred] & overlaps[pred] & (gt_match < 0)
        if candidates.any():
            gt = int(np.argmax(np.where(candidates, row, -1.0)))
            gt_match[gt] = pred
            outcome = 0
        elif (mask := same_class[pred] & overlaps[pred]).any():
            gt, outcome = int(np.argmax(np.where(mask, row, -1.0))), 1
        elif (mask := overlaps[pred]).any():
            gt, outcome = int(np.argmax(np.where(mask, row, -1.0))), 2
        elif (mask := same_class[pred] & (row >= 0.1)).any():
            gt, outcome = int(np.argmax(np.where(mask, row, -1.0))), 3
        else:
            continue
        pred_outcome[pred] = outcome
        pred_other[pred] = gt
        pred_iou[pred] = row[gt]
    matched = gt_match >= 0
    gt_iou = np.full(n_gt, np.nan)
    gt_iou[matched] = ious[gt_match[matched], np.flatnonzero(matched)]
    return {
        "pred_outcome": pred_outcome,
        "pred_other": pred_other,
        "pred_iou": pred_iou,
        "gt_match": gt_match,
        "gt_iou": gt_iou,
    }


@pytest.mark.parametrize("block_size", [1, 7, 1 << 16])
def test_blockwise_matching_equals_the_matrix_matching(monkeypatch: pytest.MonkeyPatch, block_size: int) -> None:
    from checkmaite.core.object_detection import _per_example_evaluation as per_example_evaluation

    monkeypatch.setattr(per_example_evaluation, "_IOU_BLOCK_SIZE", block_size)
    rng = np.random.default_rng(1)
    for _ in range(300):
        n_gt, n_pred = int(rng.integers(0, 15)), int(rng.integers(0, 40))
        corner = rng.integers(0, 6, (n_gt, 2)) * 5.0  # on a grid, so boxes repeat and IoUs tie
        gt_boxes = np.hstack([corner, corner + rng.integers(1, 4, (n_gt, 2)) * 5.0])
        source = rng.integers(0, max(n_gt, 1), n_pred)
        base = gt_boxes[source] if n_gt else np.tile([0.0, 0.0, 10.0, 10.0], (n_pred, 1))
        pred_boxes = base + rng.choice([0.0, 0.0, 2.5, -5.0], (n_pred, 4))
        pred_boxes[:, 2:] = np.maximum(pred_boxes[:, 2:], pred_boxes[:, :2])
        gt_labels, pred_labels = rng.integers(0, 3, n_gt), rng.integers(0, 3, n_pred)
        scores = rng.choice([0.2, 0.5, 0.5, 0.9], n_pred)  # tied scores
        args = (pred_boxes, pred_labels, scores, gt_boxes, gt_labels, float(rng.choice([0.3, 0.5, 0.75])))
        expected = _matrix_match_detections(*args)
        actual = match_detections(*args)
        assert actual.keys() == expected.keys()
        for name in expected:
            np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)


def test_empty_images_keep_no_per_box_arrays() -> None:
    metric = ODPerExampleMetric(iou_threshold=0.5, min_score=0.0, score_threshold=0.5)
    empty = _od_target(np.zeros((0, 4)), np.zeros(0, int), np.zeros(0))
    full = _od_target(GT_BOXES, GT_LABELS, np.ones(3))
    for _ in range(100):
        metric.update([empty, empty], [empty, empty], [{}, {}])
    metric.update([full], [full], [{}])
    assert len(metric._columns["maite_evaluation_od_per_box"]["datum_index"]) == 1
    result = metric.compute()
    per_datum = result["tables"]["maite_evaluation_od_per_datum"]
    assert per_datum["datum_index"].tolist() == list(range(201))
    assert per_datum["datum_index"].dtype == np.int64
    assert per_datum["mean_tp_iou"].dtype == np.float64
    assert per_datum["tp"].tolist() == [0] * 200 + [3]
    assert np.isnan(per_datum["mean_tp_iou"][:200]).all()
    assert result["tables"]["maite_evaluation_od_per_box"]["datum_index"].tolist() == [200] * 6


def test_margin_is_the_gap_between_the_two_largest_scores() -> None:
    rng = np.random.default_rng(2)
    scores = rng.standard_normal((50, 7))
    scores[0, [2, 5]] = 3.0  # tied largest
    table = _ic_run(list(scores), [0] * 50)["tables"]["maite_evaluation_ic_per_datum"]
    top_two = np.sort(scores, axis=1)[:, -2:]
    np.testing.assert_array_equal(table["margin"], top_two[:, 1] - top_two[:, 0])
    assert table["margin"][0] == 0.0


def test_od_settings_are_read_only() -> None:
    metric = ODPerExampleMetric(iou_threshold=0.5, min_score=0.1, score_threshold=0.5)
    for name in ("iou_threshold", "min_score", "score_threshold"):
        with pytest.raises(AttributeError):
            setattr(metric, name, 0.9)
    with pytest.raises(TypeError):
        metric._settings["iou_threshold"] = 0.9  # type: ignore[index]
    assert (metric.iou_threshold, metric.min_score, metric.score_threshold) == (0.5, 0.1, 0.5)


def test_per_box_rows_record_the_retention_floor() -> None:
    frame = _per_box_frame(_single_box_run([0.0, 0.0, 1.0, 1.0]))
    assert frame["min_score"].to_list() == [0.0, 0.0]
    # With no floor, the default, it is null.
    unfloored = _per_box_frame(_single_box_run([0.0, 0.0, 1.0, 1.0], min_score=None), min_score=None)
    assert unfloored["min_score"].to_list() == [None, None]
    assert unfloored.schema["min_score"] == pl.Float64()


def test_every_run_lists_its_datums(tmp_path, fake_ic_model_default) -> None:
    # A task with no tables of its own, and datums with no factors.
    run = _TaskWithoutPerExampleResults().run(
        models=[fake_ic_model_default], datasets=[FakeICDataset()], metrics=[FakeICMetric()], use_cache=False
    )
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    store.write([run])
    assert "datum_factors" not in store.list_tables()
    datums = store.query_sql("SELECT * FROM maite_evaluation_datums ORDER BY datum_index")
    assert datums["datum_index"].to_list() == list(range(20))
    assert datums["datum_id"].to_list() == [str(i) for i in range(20)]
    assert set(datums["model_id"]) == {"fake_ic_model"}
    assert set(datums["run_uid"]) == {run.run_uid}


# --- review round 3 ------------------------------------------------------------


def test_a_run_whose_metrics_have_no_numeric_values_keeps_its_per_example_rows(tmp_path, fake_ic_model_default) -> None:
    metric = FakeICMetric(calculated_metrics={"confusion": np.eye(2)}, return_key="confusion")
    run = ICMaiteEvaluation().run(
        models=[fake_ic_model_default], datasets=[_ic_dataset()], metrics=[metric], use_cache=False
    )
    assert run.outputs.per_example is not None
    # The metric has one marker record, so the run gets runs rows.
    [record] = run.extract()
    assert (record.output_key, record.output_value, record.scope, record.is_primary) == (
        NO_NUMERIC_RESULT_KEY,
        None,
        "overall",
        False,
    )
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*were not written")
        receipt = store.write_with_receipt([run])
    assert receipt.resolve_run_uri(run.run_uid) == store.get_run_uri(run.run_uid)
    assert store.query_sql("SELECT DISTINCT entity_type FROM runs ORDER BY entity_type")["entity_type"].to_list() == [
        "dataset",
        "metric",
        "model",
    ]
    assert {"maite_evaluation_ic_per_datum", "datum_factors", "maite_evaluation_datums"} <= set(store.list_tables())
    datums = store.query_sql("SELECT COUNT(*) AS n FROM maite_evaluation_datums")["n"][0]
    assert datums == 20


def test_failing_datum_ids_leave_the_evaluation_alone(fake_ic_model_default) -> None:
    class BrokenMetadata(FakeICDataset):
        """Datum metadata without an ``id``, so it is looked up with get_metadata, which fails."""

        def get_metadata(self, index: int) -> dict[str, Any]:
            raise OSError("metadata unreadable")

    dataset = BrokenMetadata(datum_metadata=[{"weather": "rain"} for _ in range(20)])
    with pytest.warns(UserWarning, match="identifying datums: OSError: metadata unreadable"):
        run = ICMaiteEvaluation().run(
            models=[fake_ic_model_default], datasets=[dataset], metrics=[FakeICMetric()], use_cache=False
        )
    assert run.outputs.per_example is None
    assert run.outputs.metrics


def _per_example_outputs(**changes: Any) -> Any:
    from checkmaite.core._common.maite_evaluation_capability import MaiteEvaluationPerExample

    fields: dict[str, Any] = {
        "task": "image_classification",
        "datum_ids": ["a", "b"],
        "datum_id_schemes": ["metadata", "index"],
        "tables": {"t": {"datum_index": np.array([0, 1]), "value": np.array([np.nan, 1.0])}},
        **changes,
    }
    return MaiteEvaluationPerExample(**fields)


def test_per_example_outputs_compare_the_same_both_ways() -> None:
    as_array = _per_example_outputs()
    as_list = _per_example_outputs(tables={"t": {"datum_index": [0, 1], "value": [float("nan"), 1.0]}})
    assert as_array == as_list
    assert as_list == as_array
    with_none = _per_example_outputs(
        tables={"t": {"datum_index": [0, 1], "value": np.array([None, "x"], dtype=object)}}
    )
    assert with_none == with_none.model_copy()
    assert with_none != as_array
    assert as_array != with_none
    assert with_none == with_none


def test_per_example_outputs_are_checked_for_shape() -> None:
    with pytest.raises(pydantic.ValidationError, match="datum_ids has 2 entries but datum_id_schemes has 1"):
        _per_example_outputs(datum_id_schemes=["metadata"])
    with pytest.raises(pydantic.ValidationError, match="datum_id_schemes"):
        _per_example_outputs(datum_id_schemes=["metadata", "hash"])
    with pytest.raises(pydantic.ValidationError, match="'t' have different lengths"):
        _per_example_outputs(tables={"t": {"datum_index": np.array([0, 1]), "boxes": np.zeros((3, 4))}})
    # A table of any name is accepted, and (n, 4) columns count rows.
    _per_example_outputs(tables={"any": {"datum_index": [0, 1], "boxes": np.zeros((2, 4))}})


def test_per_example_outputs_validate_after_the_run_cache(fake_ic_model_default, monkeypatch) -> None:
    from checkmaite.core._common import maite_evaluation_capability

    measured: list[int] = []
    column_length = maite_evaluation_capability._column_length

    def counting(values: Any) -> int:
        measured.append(column_length(values))
        return measured[-1]

    monkeypatch.setattr(maite_evaluation_capability, "_column_length", counting)
    capability = ICMaiteEvaluation()
    kwargs = {"models": [fake_ic_model_default], "datasets": [_ic_dataset()], "metrics": [FakeICMetric()]}
    first = capability.run(**kwargs)
    measured.clear()
    cached = capability.run(**kwargs)
    assert cached.outputs.per_example is not first.outputs.per_example
    assert cached.outputs.per_example == first.outputs.per_example
    # Read back from the run cache, the outputs went through the length checks again.
    assert 20 in measured


def test_settings_are_json_scalars_checked_when_the_metric_is_made() -> None:
    metric = PerExampleMetric(matching="hungarian", top_k=5, strict=True, threshold=0.5)
    outputs = _per_example_outputs(settings=metric.settings)
    assert outputs.settings == {"matching": "hungarian", "top_k": 5, "strict": True, "threshold": 0.5}
    assert [type(value) for value in outputs.settings.values()] == [str, int, bool, float]
    for bad in ([1], float("nan")):
        with pytest.raises(TypeError, match="must be a bool, int, finite float, str or None"):
            PerExampleMetric(bad=bad)
    # None is a setting that is not set, a JSON null.
    unset = PerExampleMetric(floor=None)
    assert _per_example_outputs(settings=unset.settings).settings == {"floor": None}
    assert unset.metadata["id"] == PerExampleMetric(floor=None).metadata["id"] != PerExampleMetric().metadata["id"]


def test_builtin_metric_ids_do_not_change_with_setting_types() -> None:
    # The ID hashes the settings as given; built-in settings come from the config as floats, as before.
    metric = ODPerExampleMetric(iou_threshold=0.5, min_score=0.0, score_threshold=0.5)
    assert metric.metadata["id"] == "checkmaite.per-example.object_detection.v1:" + _digest(
        {"schema": 1, "iou_threshold": 0.5, "min_score": 0.0, "score_threshold": 0.5}
    )
    assert metric.settings == {"iou_threshold": 0.5, "min_score": 0.0, "score_threshold": 0.5}


def _digest(payload: dict[str, Any]) -> str:
    import hashlib
    import json

    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def test_a_task_has_one_per_example_metric() -> None:
    from checkmaite.core._common.per_example_evaluation import _METRICS_BY_TASK

    assert _METRICS_BY_TASK["object_detection"] is ODPerExampleMetric
    assert _METRICS_BY_TASK["image_classification"] is ICPerExampleMetric
    with pytest.raises(ValueError, match="'object_detection', which already has one"):

        class _Copy(PerExampleMetric):
            task = "object_detection"

    assert _METRICS_BY_TASK["object_detection"] is ODPerExampleMetric

    # A subclass that does not name a task itself is not registered.
    class _Tuned(ODPerExampleMetric):
        pass

    assert _METRICS_BY_TASK["object_detection"] is ODPerExampleMetric


def test_a_run_finds_its_tables_through_its_task() -> None:
    from checkmaite.core._common.per_example_evaluation import per_example_metric_type

    assert per_example_metric_type("object_detection", ["maite_evaluation_od_per_box"]) is ODPerExampleMetric
    # A task without a metric of its own writes only datum_factors, with the base class.
    assert per_example_metric_type("no_such_task", ["datum_factors"]) is PerExampleMetric
    # A task whose metric was never imported cannot have its tables read as the base class's.
    with pytest.raises(ValueError, match="no per-example metric is registered for the task. Import"):
        per_example_metric_type("no_such_task", ["datum_factors", "no_such_task_per_datum"])


def test_building_batches_for_a_table_the_metric_does_not_write_names_both() -> None:
    with pytest.raises(ValueError, match="no_such_table are not written by ICPerExampleMetric"):
        build_record_batches(
            run_uid="r",
            dataset_id="d",
            model_id="m",
            datum_ids=["0"],
            datum_id_schemes=["index"],
            tables={"no_such_table": {"datum_index": np.array([0])}},
            settings={},
            metric_type=ICPerExampleMetric,
        )
    with pytest.raises(ValueError, match="maite_evaluation_od_per_box are not written by PerExampleMetric"):
        build_record_batches(
            run_uid="r",
            dataset_id="d",
            model_id="m",
            datum_ids=["0"],
            datum_id_schemes=["index"],
            tables={"maite_evaluation_od_per_box": {"datum_index": np.array([0])}},
            settings={},
            metric_type=PerExampleMetric,
        )


def test_per_example_outputs_record_their_task(fake_ic_model_default) -> None:
    run = ICMaiteEvaluation().run(
        models=[fake_ic_model_default], datasets=[_ic_dataset()], metrics=[FakeICMetric()], use_cache=False
    )
    assert run.outputs.per_example is not None
    assert run.outputs.per_example.task == "image_classification"
    assert run.outputs.per_example != run.outputs.per_example.model_copy(update={"task": "object_detection"})
    with pytest.raises(pydantic.ValidationError, match="task"):
        _per_example_outputs(task=None)


# --- nested datum metadata -------------------------------------------------------


def test_nested_metadata_is_flattened_into_dotted_factors() -> None:
    metric = PerExampleMetric()
    metadata = [
        {
            "id": "a",
            "camera": {"make": "X", "lens": {"mm": 35, "coated": True}},
            "tags": ["day"],
            "embedding": np.zeros(3),
            "gps": {"fix": None, "track": [1, 2]},
            "missing": None,
        },
        {"id": "b", "camera": {"make": "Y"}},
    ]
    metric.update([0, 0], [0, 0], metadata)
    result = metric.compute()

    factors = result["tables"]["datum_factors"]
    rows = sorted(zip(factors["datum_index"].tolist(), factors["factor"], factors["value_str"], strict=True))
    assert rows == [
        (0, "camera.lens.coated", "true"),
        (0, "camera.lens.mm", "35"),
        (0, "camera.make", "X"),
        (1, "camera.make", "Y"),
    ]
    # Lists and arrays are skipped and named, at any depth; None is a missing value, not a skipped one.
    assert result["skipped_factors"] == ["embedding", "gps.track", "tags"]


def test_skipped_factors_are_warned_about_once_per_run(tmp_path, fake_ic_model_default) -> None:
    metadata = [{"id": f"img-{i}", "camera": {"make": "X" if i % 2 else "Y"}, "boxes": [i]} for i in range(20)]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run = ICMaiteEvaluation().run(
            models=[fake_ic_model_default],
            datasets=[FakeICDataset(datum_metadata=metadata)],
            metrics=[FakeICMetric()],
            use_cache=False,
        )
    skipped = [str(w.message) for w in caught if "not recorded in datum_factors" in str(w.message)]
    assert len(skipped) == 1
    assert "'boxes'" in skipped[0]

    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    store.write([run])
    makes = store.query_sql("SELECT value_str FROM datum_factors WHERE factor = 'camera.make' ORDER BY datum_index")
    assert makes["value_str"].to_list() == ["Y", "X"] * 10
    assert "boxes" not in set(store.query_sql("SELECT DISTINCT factor FROM datum_factors")["factor"])


def test_flat_metadata_gives_no_skipped_factor_warning(fake_ic_model_default) -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*not recorded in datum_factors")
        ICMaiteEvaluation().run(
            models=[fake_ic_model_default], datasets=[_ic_dataset()], metrics=[FakeICMetric()], use_cache=False
        )


# --- review round 3 ------------------------------------------------------------


def _stored_factors(store: AnalyticsStore) -> list[tuple[Any, ...]]:
    return store.query_sql(
        "SELECT datum_index, datum_id, datum_id_scheme, factor, value_str, value_num, value_time "
        "FROM datum_factors ORDER BY datum_index, factor"
    ).rows()


def test_replayed_predictions_store_the_same_datum_factors(tmp_path, fake_ic_model_default) -> None:
    from datetime import UTC, datetime, timedelta, timezone

    # By default the prediction cache keeps datum metadata as JSON: the time would come back as text, the
    # NaN would be dropped and the bytes would come back as a string.
    captured = datetime(2026, 3, 1, 12, tzinfo=timezone(timedelta(hours=1)))
    metadata = [
        {"id": f"img-{i}", "captured_at": captured, "score": float("nan") if i == 0 else 0.5, "raw": b"ab"}
        for i in range(20)
    ]
    dataset = FakeICDataset(datum_metadata=metadata)
    capability = ICMaiteEvaluation()
    fresh = capability.run(models=[fake_ic_model_default], datasets=[dataset], metrics=[FakeICMetric()])
    # Another metric reuses the cached predictions, and the metadata cached with them.
    replayed = capability.run(
        models=[fake_ic_model_default],
        datasets=[dataset],
        metrics=[FakeICMetric(metric_metadata={"id": "another-metric"})],
    )
    assert fresh.run_uid != replayed.run_uid
    assert fresh.outputs.per_example == replayed.outputs.per_example

    rows = []
    for run in (fresh, replayed):
        store = AnalyticsStore(ParquetBackend(str(tmp_path / run.run_uid)))
        store.write([run])
        rows.append(_stored_factors(store))
    assert rows[0] == rows[1]
    assert (0, "img-0", "metadata", "captured_at", "2026-03-01T11:00:00+00:00", None, captured.astimezone(UTC)) in (
        rows[1]
    )
    assert (0, "img-0", "metadata", "score", "nan", None, None) in rows[1]
    assert not [row for row in rows[1] if row[3] == "raw"]


def _subset(dataset: FakeICDataset, start: int) -> FakeICDataset:
    """A subset of ``dataset`` under the same dataset ``id``, as a DataEval ``View`` keeps it."""
    return FakeICDataset(
        images=dataset.images[start:],
        targets=dataset.targets[start:],
        datum_metadata=dataset.datum_metadata[start:],
        dataset_metadata=dataset.metadata,
    )


@pytest.mark.parametrize("subset_first", [False, True])
def test_a_subset_under_its_parents_dataset_id_is_rejected(tmp_path, fake_ic_model_default, subset_first) -> None:
    parent = _ic_dataset()
    datasets = [parent, _subset(parent, 10)]
    if subset_first:
        datasets.reverse()
    # Different metrics, since the two runs would otherwise have the same run_uid, and be written once.
    first, second = (
        ICMaiteEvaluation().run(
            models=[fake_ic_model_default],
            datasets=[ds],
            metrics=[FakeICMetric(metric_metadata={"id": f"metric-{i}"})],
            use_cache=False,
        )
        for i, ds in enumerate(datasets)
    )
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    store.write([first])
    stored = _stored_factors(store)
    with pytest.raises(ValueError, match=r"datum 0 of dataset .* different metadata IDs .*needs its own id"):
        store.write([second])
    # The stored rows are left as they were.
    assert _stored_factors(store) == stored

    # Written in one call, the runs' batches are checked against each other.
    with pytest.raises(ValueError, match="needs its own id"):
        AnalyticsStore(ParquetBackend(str(tmp_path / "together"))).write([first, second])


def test_the_same_datums_under_index_ids_are_not_compared(tmp_path, fake_ic_model_default) -> None:
    # Without metadata IDs a datum's ID is its position, which cannot tell a subset from its parent.
    parent = FakeICDataset(datum_metadata=[{"weather": "rain" if i < 10 else "sun"} for i in range(20)])
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    for dataset in (parent, _subset(parent, 10)):
        store.write(
            [
                ICMaiteEvaluation().run(
                    models=[fake_ic_model_default], datasets=[dataset], metrics=[FakeICMetric()], use_cache=False
                )
            ]
        )
    assert len(_stored_factors(store)) == 20


def test_the_per_example_schema_version_is_part_of_the_run_uid(fake_ic_model_default) -> None:
    class NextVersion(PerExampleMetric):
        schema_version = PerExampleMetric.schema_version + 1

    class NextVersionEvaluation(ICMaiteEvaluation):
        def _per_example_metric(self, config):
            return NextVersion()

    kwargs = {"models": [fake_ic_model_default], "datasets": [_ic_dataset()], "metrics": [FakeICMetric()]}
    current = ICMaiteEvaluation().run(**kwargs)
    bumped = NextVersionEvaluation().run(**kwargs)
    assert bumped.config.per_example_metric_id == NextVersion().metadata["id"]
    assert current.run_uid != bumped.run_uid
    # The run cache returns each under its own UID.
    assert ICMaiteEvaluation().run(**kwargs).run_uid == current.run_uid
    assert NextVersionEvaluation().run(**kwargs).run_uid == bumped.run_uid

    # A value passed in is replaced, and a run without per-example results hashes no metric ID.
    config = ICMaiteEvaluation._create_config().model_copy(
        update={"per_example": False, "per_example_metric_id": "made-up"}
    )
    off = ICMaiteEvaluation().run(**kwargs, config=config)
    assert off.config.per_example_metric_id is None
    assert "per_example_metric_id" not in off.config.model_dump(mode="json")


@pytest.mark.parametrize(
    ("datum_index", "message"),
    [
        (np.array([[0], [1]]), "must be 1-D"),
        (np.array([0.0, 1.0]), "must hold integers"),
        (np.array([True, False]), "must hold integers"),
        (np.array([0, 2]), "values from 0 to 2, but the run has 2 datum"),
        (np.array([-1, 0]), "values from -1 to 0"),
    ],
)
def test_per_example_datum_indices_must_name_the_runs_datums(datum_index, message) -> None:
    with pytest.raises(pydantic.ValidationError, match=message):
        _per_example_outputs(tables={"t": {"datum_index": datum_index, "value": np.array([1.0, 2.0])}})
    with pytest.raises(pydantic.ValidationError, match="'t' has no datum_index column"):
        _per_example_outputs(tables={"t": {"value": np.array([1.0, 2.0])}})
    # An empty table needs no integer type.
    _per_example_outputs(tables={"t": {"datum_index": [], "value": []}})


def test_decoded_columns_cannot_replace_the_columns_that_identify_a_row(monkeypatch) -> None:
    from checkmaite.core._common import per_example_evaluation
    from checkmaite.core._common.per_example_evaluation import EvaluationPerExampleRecord

    monkeypatch.setattr(per_example_evaluation, "_METRICS_BY_TASK", dict(per_example_evaluation._METRICS_BY_TASK))

    class ReplacingRecord(EvaluationPerExampleRecord, table_name="test_replacing_per_datum"):
        value: float

    class Replacing(PerExampleMetric):
        records = (ReplacingRecord,)

        @classmethod
        def decode_columns(cls, record_type, columns):
            return {**columns, "datum_id": ["other"]}

    with pytest.raises(ValueError, match=r"decode_columns\(\) returned column\(s\) datum_id"):
        build_record_batches(
            run_uid="r",
            dataset_id="d",
            model_id="m",
            datum_ids=["a"],
            datum_id_schemes=["metadata"],
            tables={"test_replacing_per_datum": {"datum_index": np.array([0]), "value": np.array([1.0])}},
            settings={},
            metric_type=Replacing,
        )


def test_text_that_is_not_utf8_is_skipped_not_stored(tmp_path, fake_ic_model_default) -> None:
    metadata = [{"id": f"img-{i}", "note": "bad\ud800", "bad\udc00name": "x", "weather": "rain"} for i in range(20)]
    with pytest.warns(UserWarning, match=r"'bad\\udc00name', 'note' were not recorded"):
        run = ICMaiteEvaluation().run(
            models=[fake_ic_model_default],
            datasets=[FakeICDataset(datum_metadata=metadata)],
            metrics=[FakeICMetric()],
            use_cache=False,
        )
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))
    store.write([run])
    assert set(store.query_sql("SELECT DISTINCT factor FROM datum_factors")["factor"]) == {"weather"}

    # A datum ID that is not UTF-8 stops per-example collection, with a warning, rather than the write.
    with pytest.warns(UserWarning, match=r"(?s)Per-example results were not recorded.*not valid UTF-8"):
        run = ICMaiteEvaluation().run(
            models=[fake_ic_model_default],
            datasets=[FakeICDataset(datum_metadata=[{"id": f"\ud800{i}"} for i in range(20)])],
            metrics=[FakeICMetric()],
            use_cache=False,
        )
    assert run.outputs.per_example is None
    assert run.outputs.metrics


def test_a_capability_may_name_its_task_by_alias(monkeypatch, fake_ic_model_default) -> None:
    from checkmaite.core._common import per_example_evaluation
    from checkmaite.core._common.per_example_evaluation import EvaluationPerExampleRecord

    # The metric below registers itself for image classification, in place of the built-in one, only for this test.
    monkeypatch.setattr(
        per_example_evaluation,
        "_METRICS_BY_TASK",
        {
            task: metric
            for task, metric in per_example_evaluation._METRICS_BY_TASK.items()
            if task != "image_classification"
        },
    )

    class AliasRecord(EvaluationPerExampleRecord, table_name="test_alias_per_datum"):
        seen: int

    class AliasMetric(PerExampleMetric):
        task = "image_classification"
        records = (AliasRecord,)

        def _update_batch(self, indices, predictions, targets):
            self._append("test_alias_per_datum", datum_index=indices, seen=np.ones(len(indices), dtype=np.int64))

    class AliasEvaluation(ICMaiteEvaluation):
        task = "ic"

        def _per_example_metric(self, config):
            return AliasMetric()

    run = AliasEvaluation().run(
        models=[fake_ic_model_default], datasets=[_ic_dataset()], metrics=[FakeICMetric()], use_cache=False
    )
    assert run.outputs.per_example is not None
    assert run.outputs.per_example.task == "image_classification"
    tables = {batch.table_name: batch.frame.height for batch in run.extract_per_example()}
    assert tables["test_alias_per_datum"] == 20


# --- review of the IC and OD per-example tables ---------------------------------


def test_one_class_vector_targets_are_one_hot() -> None:
    metric = ICPerExampleMetric()
    targets = [torch.tensor([1.0]), torch.tensor([[1.0]]), torch.tensor(0), np.int64(0)]
    metric.update([torch.tensor([2.0])] * 4, targets, [{"id": i, "f": "x"} for i in range(4)])
    result = metric.compute()
    assert result["failure"] is None
    assert result["tables"]["maite_evaluation_ic_per_datum"]["true_label"].tolist() == [0, 0, 0, 0]
    assert result["tables"]["datum_factors"]["factor"] == ["f"] * 4
    # A scalar is still a class index, and a one-value vector is one with more classes.
    assert "not a class index in [0, 1)" in _failure(_ic_run([torch.tensor([2.0])] * 2, [torch.tensor(0), np.int64(1)]))
    table = _ic_run([torch.tensor([0.1, 0.2, 0.7])], [torch.tensor([2])])["tables"]["maite_evaluation_ic_per_datum"]
    assert table["true_label"].tolist() == [2]


@pytest.mark.parametrize(
    ("prediction", "target", "reason"),
    [
        (np.ma.masked_array([0.1, 0.9, 0.2], mask=[0, 1, 0]), np.int64(1), "prediction is a NumPy masked array"),
        (np.array([0.1, 0.9, 0.2]), np.ma.masked_array(1), "target is a NumPy masked array"),
    ],
)
def test_masked_ic_arrays_are_malformed(prediction: Any, target: Any, reason: str) -> None:
    failure = _failure(_ic_run([np.array([0.1, 0.9, 0.2]), prediction], [np.int64(1), target]))
    assert failure.startswith("datum 1: ")
    assert reason in failure


@pytest.mark.parametrize("field", ["boxes", "labels", "scores"])
def test_masked_od_arrays_are_malformed(field: str) -> None:
    fields: dict[str, Any] = {"boxes": np.array([[0.0, 0.0, 1.0, 1.0]]), "labels": np.array([1]), "scores": np.ones(1)}
    fields[field] = np.ma.masked_array(fields[field])
    target = _od_target(np.array([[0.0, 0.0, 1.0, 1.0]]), np.array([1]), np.ones(1))
    failure = _failure(_od_run(DetectionTarget(**fields), target))
    assert failure.startswith("datum 1: ")
    assert "NumPy masked array" in failure


@pytest.mark.parametrize("iou_threshold", [0.0, -0.5, 1.5])
def test_od_settings_changed_after_the_config_is_made_are_checked(iou_threshold: float) -> None:
    config = ODConfig()
    config.per_example_iou_threshold = iou_threshold
    with pytest.raises(ValueError, match="iou_threshold must be in \\(0, 1\\]"):
        ODMaiteEvaluation()._per_example_metric(config)
    config = ODConfig()
    config.per_example_min_score = 0.9
    with pytest.raises(ValueError, match="must not exceed"):
        ODMaiteEvaluation()._per_example_metric(config)
    config = ODConfig()
    config.per_example_score_threshold = float("nan")
    with pytest.raises(ValueError, match="must be finite"):
        ODMaiteEvaluation()._per_example_metric(config)
    assert ODPerExampleMetric(iou_threshold=1.0, min_score=0.0, score_threshold=0.5).iou_threshold == 1.0


def test_float16_class_indices_are_compared_at_full_precision() -> None:
    scores = np.zeros(21843)
    scores[21840] = 1.0
    result = _ic_run([scores], [np.float16(21840)])
    assert result["failure"] is None
    assert result["tables"]["maite_evaluation_ic_per_datum"]["true_label"].tolist() == [21840]
    # float16 rounds 21843 down to 21840, so the class count must not be converted to float16 either.
    assert "not a class index in [0, 21843)" in _failure(_ic_run([scores, scores], [np.int64(0), np.float16(21856)]))


def test_all_minus_inf_scores_are_malformed_whatever_numpy_does_on_invalid_values() -> None:
    predictions = [np.array([0.1, 0.9, 0.2]), np.full(3, -np.inf)]
    expected = "datum 1: every score of the prediction is -inf"
    assert _failure(_ic_run(predictions, [np.int64(1), np.int64(1)])) == expected
    with np.errstate(all="raise"):
        assert _failure(_ic_run(predictions, [np.int64(1), np.int64(1)])) == expected
        # One finite score among -inf ones is valid, and its margin over -inf is +inf.
        table = _ic_run([np.array([-np.inf, 0.5, -np.inf])], [np.int64(1)])["tables"]["maite_evaluation_ic_per_datum"]
    assert table["predicted_label"].tolist() == [1]
    assert table["margin"].tolist() == [np.inf]


@pytest.mark.parametrize("scores", [[[-np.inf, 0.9]], [[np.nan, 0.9]], [[np.inf, 0.9]]])
def test_every_od_class_score_must_be_finite(scores: list[list[float]]) -> None:
    prediction = _od_target(np.array([[0.0, 0.0, 1.0, 1.0]]), np.array([1]), np.array(scores))
    target = _od_target(np.array([[0.0, 0.0, 1.0, 1.0]]), np.array([1]), np.ones(1))
    assert _failure(_od_run(prediction, target)) == "datum 1: the predictions have a NaN or infinite score"


@pytest.mark.parametrize(
    "labels",
    [
        np.array([2**64 - 1], dtype=np.uint64),
        np.array([2**63], dtype=np.uint64),
        np.array([1e30]),
        np.array([2.0**63]),
        np.array([np.finfo(np.float32).max], dtype=np.float32),
    ],
)
def test_od_labels_must_fit_in_int64(labels: np.ndarray) -> None:
    box = np.array([[0.0, 0.0, 1.0, 1.0]])
    prediction = DetectionTarget(boxes=box, labels=labels, scores=np.array([0.9]))
    target = _od_target(box, np.array([1]), np.ones(1))
    assert _failure(_od_run(prediction, target)) == (
        "datum 1: the predictions have a label of 2**63 or more, too large for int64"
    )


def test_od_labels_just_below_2_63_are_kept() -> None:
    box = np.array([[0.0, 0.0, 1.0, 1.0]])
    labels = [np.array([2**63 - 1], dtype=np.uint64), np.array([2.0**62])]
    for label in labels:
        prediction = DetectionTarget(boxes=box, labels=label, scores=np.array([0.9]))
        result = _od_run(prediction, _od_target(box, np.array([1]), np.ones(1)))
        assert result["failure"] is None
        assert result["tables"]["maite_evaluation_od_per_box"]["label"][0] == int(label[0])


def test_documented_queries_answer_for_one_run_of_many(
    tmp_path, fake_od_dataset_default, fake_od_metric_default
) -> None:
    queries = _documented_queries()
    store = AnalyticsStore(ParquetBackend(str(tmp_path / "store")))

    # Two models on two datasets with index IDs: the same datum_id names different images in each.
    def one_hot(classes: list[int]) -> list[torch.Tensor]:
        return [torch.nn.functional.one_hot(torch.tensor(c), 3).float() for c in classes]

    def dataset(name: str, classes: list[int]) -> FakeICDataset:
        return FakeICDataset(
            images=[torch.ones((3, 4, 4), dtype=torch.uint8)] * 3,
            targets=one_hot(classes),
            datum_metadata=[{}] * 3,
            dataset_metadata={"id": name, "index2label": {0: "a", 1: "b", 2: "c"}},
        )

    def model(name: str, classes: list[int]) -> FakeICModel:
        return FakeICModel(model_metadata={"id": name}, prediction_data=one_hot(classes))

    first, second = dataset("first", [0, 1, 2]), dataset("second", [2, 2, 2])
    # Model A misses image 2; model B misses images 1 and 2, image 2 with another class than A.
    model_a, model_b = model("model-a", [0, 1, 0]), model("model-b", [0, 2, 1])
    runs = {
        (m, d): ICMaiteEvaluation().run(models=[mdl], datasets=[ds], metrics=[FakeICMetric()], use_cache=False)
        for m, mdl in (("a", model_a), ("b", model_b))
        for d, ds in (("first", first), ("second", second))
    }
    store.write(list(runs.values()))
    disagree = store.query_sql(_sql(queries[5], run_a=runs["a", "first"], run_b=runs["b", "first"]))
    assert disagree.select("datum_index", "true_label", "a_predicted", "b_predicted").rows() == [
        (1, 1, 1, 2),
        (2, 2, 0, 1),
    ]

    # Three OD runs whose only detection, of the date at score 0.4, is kept with no min_score and by
    # min_score 0.2, but not by 0.5.
    date = DetectionTarget(
        boxes=torch.tensor([[301.84, 74.94, 351.46, 226.38]]),
        labels=torch.tensor([4]),
        scores=torch.tensor([0.4]),
    )
    od_runs = [
        ODMaiteEvaluation().run(
            models=[FakeODModel(prediction_data=[date])],
            datasets=[fake_od_dataset_default],
            metrics=[fake_od_metric_default],
            config=ODConfig(per_example_min_score=min_score),
            use_cache=False,
        )
        for min_score in (None, 0.2, 0.5)
    ]
    store.write(od_runs)
    n_images = len(fake_od_dataset_default)
    recall = store.query_sql(_sql(queries[3]))
    assert sorted(recall.rows()) == sorted(
        (run.run_uid, label, n_images, value) for run in od_runs[:2] for label, value in ((2, 0.0), (3, 0.0), (4, 1.0))
    )
