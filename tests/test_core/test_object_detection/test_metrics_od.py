from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from maite.protocols import ArrayLike

from checkmaite.metrics.object_detection import (
    _MAP50_TORCHMETRIC_PARAMS,
    _MC_MAP50_TORCHMETRIC_PARAMS,
    TorchODMetric,
    coco_map_torch_metric_factory,
    map50_torch_metric_factory,
    multiclass_map50_torch_metric_factory,
)

_TORCHMETRICS_1_0_0_MAP_KWARGS = frozenset(
    {
        "box_format",
        "iou_type",
        "iou_thresholds",
        "rec_thresholds",
        "max_detection_thresholds",
        "class_metrics",
    }
)


@pytest.fixture
def dummy_data():
    @dataclass
    class DetectionTarget:
        boxes: ArrayLike
        labels: ArrayLike
        scores: ArrayLike

    pred = DetectionTarget(
        boxes=np.array([[10, 10, 50, 50], [20, 20, 60, 60]]),
        scores=np.array([0.9, 0.8]),
        labels=np.array([1, 1]),
    )
    target = DetectionTarget(
        boxes=np.array([[10, 10, 50, 50], [20, 20, 60, 60]]),
        scores=np.array([1.0, 1.0]),
        labels=np.array([1, 2]),
    )

    return [pred], [target]


class FakeTorchMetric:
    def __init__(self):
        self._fake_data = {}

    def compute(self):
        return self._fake_data

    def update(self, preds, targets):
        self._fake_data.update({"preds": preds, "targets": targets, "metadata": []})

    def reset(self):
        self._fake_data.clear()


def test_torch_metric_wrapper(dummy_data):
    preds, targets = dummy_data
    fake_torch_metric = FakeTorchMetric()
    metric_wrapper = TorchODMetric(fake_torch_metric, return_key=None, metric_id="fake_torch_metric")

    initial_result = metric_wrapper.compute()
    assert initial_result == fake_torch_metric.compute()

    metric_wrapper.update(preds, targets, [])
    metric_wrapper.compute()  # datums reach torchmetrics at compute(), in image order
    for result_valz in metric_wrapper._od_metric._fake_data.values():
        for detections in result_valz:
            for torch_valz in detections.values():
                assert isinstance(torch_valz, torch.Tensor)

    metric_wrapper.reset()
    assert metric_wrapper.compute() == initial_result


def test_map50_torch_metric_update(dummy_data):
    preds, targets = dummy_data
    map50_torch_metric = map50_torch_metric_factory()
    map50_torch_metric.update(preds, targets, [])  # smoke test that this runs without error


def test_map50_torch_metric_compute(dummy_data):
    preds, targets = dummy_data
    map50_torch_metric = map50_torch_metric_factory()
    map50_torch_metric.update(preds, targets, [])
    result = map50_torch_metric.compute()
    assert "map_50" in result, "Expected 'map_50' key in result"
    assert 0.0 <= result["map_50"] <= 1.0, "Expected mAP@0.5 to be between 0 and 1"


def test_map50_torch_metric_reset(dummy_data):
    preds, targets = dummy_data
    map50_torch_metric = map50_torch_metric_factory()
    map50_torch_metric.update(preds, targets, [])
    map50_torch_metric.reset()
    # calling compute before update raises warning that this could be an error,
    # but this is deliberate in this test and so we suppress
    warn_msg = (
        "The ``compute`` method of metric MeanAveragePrecision was called "
        "before the ``update`` method which may lead to errors, as metric states have "
        "not yet been updated."
    )
    with pytest.warns(UserWarning, match=warn_msg):
        result = map50_torch_metric.compute()

    # no data returns -1
    assert result["map_50"] == -1, "Expected 'map_50' to be -1 after reset"


def test_multiclass_map50_torch_metric_compute(dummy_data):
    preds, targets = dummy_data
    mc_map50_torch_metric = multiclass_map50_torch_metric_factory()
    mc_map50_torch_metric.update(preds, targets, [])
    result = mc_map50_torch_metric.compute()
    print(result)
    assert "map_50_classwise" in result, "Expected 'map_50' key in result"
    assert "per_class_flag" in result, "Expected 'per_class_flag' key in result"
    assert result["2"] == torch.tensor([0.0]), "Expected class '2' to have mAP of 0"
    assert 0.0 <= result["map_50_classwise"] <= 1.0, "Expected mAP@0.5 to be between 0 and 1"


def test_multiclass_map50_single_class():
    # torchmetrics returns 0-d `classes`/`map_per_class` tensors when only one class is present.
    box = np.array([[10.0, 10.0, 50.0, 50.0]])
    metric = multiclass_map50_torch_metric_factory()
    metric.update(
        [SimpleNamespace(boxes=box, labels=np.array([3]), scores=np.array([0.9]))],
        [SimpleNamespace(boxes=box, labels=np.array([3]), scores=np.ones(1))],
        [],
    )
    result = metric.compute()
    assert float(result["3"]) == pytest.approx(1.0)
    assert float(result["map_50_classwise"]) == pytest.approx(1.0)


def test_create_torch_od_metric_id_with_factory_functions():
    map_metric1 = map50_torch_metric_factory()

    map_metric2 = multiclass_map50_torch_metric_factory()

    assert map_metric1.metadata["id"] != map_metric2.metadata["id"]


def test_map_factory_kwargs_stay_on_torchmetrics_1_0_0_surface():
    for params in (_MAP50_TORCHMETRIC_PARAMS, _MC_MAP50_TORCHMETRIC_PARAMS):
        assert set(params) == _TORCHMETRICS_1_0_0_MAP_KWARGS


def test_map50_factories_use_cocos_101_point_grid():
    # COCO's grid, built as pycocotools builds it, so map_50 matches COCO's
    # mAP@50 (moved from an 11-point grid, which changed the metric ids).
    from pycocotools.cocoeval import Params

    assert _MAP50_TORCHMETRIC_PARAMS["rec_thresholds"] == Params(iouType="bbox").recThrs.tolist()
    assert _MC_MAP50_TORCHMETRIC_PARAMS["rec_thresholds"] == Params(iouType="bbox").recThrs.tolist()


def _jitter(boxes: np.ndarray, rng: np.random.Generator, sigma: float) -> np.ndarray:
    """Jitter xyxy boxes, swapping corners that cross so no box is inverted (the metric rejects those)."""
    return np.sort((boxes + rng.normal(0, sigma, boxes.shape)).reshape(-1, 2, 2), axis=1).reshape(-1, 4)


def test_map50_matches_coco_map_50():
    rng = np.random.default_rng(0)
    preds, targets = [], []
    for _ in range(5):
        xy = rng.uniform(0, 300, (12, 2))
        boxes = np.c_[xy, xy + rng.uniform(10, 120, (12, 2))]
        labels = rng.integers(0, 4, 12)
        targets.append(SimpleNamespace(boxes=boxes, labels=labels, scores=np.ones(12)))
        preds.append(SimpleNamespace(boxes=_jitter(boxes, rng, 8), labels=labels, scores=rng.uniform(0, 1, 12)))
    map50 = map50_torch_metric_factory()
    coco = coco_map_torch_metric_factory()
    for metric in (map50, coco):
        metric.update(preds, targets, [])
    assert float(map50.compute()["map_50"]) == pytest.approx(coco.compute()["map_50"], abs=1e-6)
