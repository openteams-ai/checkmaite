"""COCO-style and configurable OD mAP factories: parity with pycocotools, reduced outputs and input handling."""

import contextlib
import copy
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval, Params
from torchmetrics.detection import MeanAveragePrecision

from checkmaite.core.object_detection.metrics import (
    COCO_MAP_KEYS,
    MAX_OUTPUT_ELEMENTS,
    MetricInputDataError,
    TorchODMapMetric,
    coco_map_torch_metric_factory,
    map50_torch_metric_factory,
    map_torch_metric_factory,
    multiclass_map50_torch_metric_factory,
)

DATA = Path(__file__).parents[2] / "data_for_tests"
COCO_SAMPLES = {
    "coco_dataset": DATA / "coco_dataset" / "ann_file.json",
    "coco_resized_val2017": DATA / "coco_resized_val2017" / "instances_val2017_resized_6.json",
}
# Same algorithm on both sides; the only difference is float rounding of xyxy <-> xywh.
TOL = 1e-6
AREAS = ("all", "small", "medium", "large")
RAW_KEYS = {"precision", "recall", "scores", "ious", "map_per_class", "mar_100_per_class"}


@dataclass
class Detections:  # maite.protocols.object_detection.ObjectDetectionTarget
    boxes: np.ndarray
    labels: np.ndarray
    scores: np.ndarray


def _make_detections(gt: dict[str, Any], seed: int = 0) -> list[dict[str, Any]]:
    """COCO-format results derived from ``gt``: jittered hits, misses, wrong labels,
    false positives, and detections inside each crowd region (ignored only when the
    crowd flag reaches the evaluator)."""
    rng = np.random.default_rng(seed)
    cat_ids = sorted(c["id"] for c in gt["categories"])
    dets = []

    def add(image_id: int, cat: int, box: list[float], score: float) -> None:
        dets.append({"image_id": image_id, "category_id": int(cat), "bbox": [float(v) for v in box], "score": score})

    for ann in gt["annotations"]:
        x, y, w, h = ann["bbox"]
        if ann.get("iscrowd", 0):
            for _ in range(4):
                sw, sh = w * rng.uniform(0.15, 0.3), h * rng.uniform(0.15, 0.3)
                add(ann["image_id"], ann["category_id"], [x + rng.uniform(0, w - sw), y + rng.uniform(0, h - sh), sw, sh],
                    float(rng.uniform(0.3, 0.95)))  # fmt: skip
            continue
        r = rng.random()
        if r < 0.12:
            continue
        cat = int(rng.choice(cat_ids)) if r < 0.20 else ann["category_id"]
        j = rng.normal(0, 0.08, size=4) * np.array([w, h, w, h])
        add(
            ann["image_id"],
            cat,
            [x + j[0], y + j[1], max(1.0, w + j[2]), max(1.0, h + j[3])],
            float(rng.uniform(0.05, 1)),
        )
    for im in gt["images"]:
        for _ in range(3):
            w, h = rng.uniform(5, im["width"] / 3), rng.uniform(5, im["height"] / 3)
            box = [rng.uniform(0, im["width"] - w), rng.uniform(0, im["height"] - h), w, h]
            add(im["id"], int(rng.choice(cat_ids)), box, float(rng.uniform(0.0, 0.6)))
    for i, d in enumerate(dets, start=1):
        d["id"] = i
    return dets


def _pycocotools_eval(
    gt: dict[str, Any],
    dets: list[dict[str, Any]],
    *,
    iou_thresholds: list[float] | None = None,
    recall_points: int | None = None,
    max_dets: list[int] | None = None,
) -> COCOeval:
    """pycocotools evaluated and accumulated, with ``Params`` overridden where given."""
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = copy.deepcopy(gt)
        coco_gt.createIndex()
        ev = COCOeval(coco_gt, coco_gt.loadRes(copy.deepcopy(dets)), "bbox")
        if iou_thresholds is not None:
            ev.params.iouThrs = np.array(iou_thresholds)
        if recall_points is not None:
            ev.params.recThrs = np.linspace(0.0, 1.0, recall_points, endpoint=True)
        if max_dets is not None:
            ev.params.maxDets = max_dets
        ev.evaluate()
        ev.accumulate()
    return ev


def _pycocotools_stats(gt: dict[str, Any], dets: list[dict[str, Any]]) -> dict[str, float]:
    """pycocotools' own ``summarize()`` numbers, with COCO's parameters."""
    ev = _pycocotools_eval(gt, dets)
    with contextlib.redirect_stdout(io.StringIO()):
        ev.summarize()
    return dict(zip(COCO_MAP_KEYS, (float(v) for v in ev.stats), strict=True))


def _mean(values: np.ndarray) -> float:
    """pycocotools ``_summarize``: mean of the values > -1, or -1."""
    defined = values[values > -1]
    return float(np.mean(defined)) if defined.size else -1.0


def _reference(ev: COCOeval, classes: list[int]) -> dict[str, Any]:
    """Every output of the wrapper, computed from pycocotools' own accumulated arrays.

    The scalars follow pycocotools' ``summarize()``, generalised to any
    thresholds and max detections; per-class values are taken for ``classes``.
    """
    p, precision, recall = ev.params, ev.eval["precision"], ev.eval["recall"]
    ious, last = list(p.iouThrs), len(p.maxDets) - 1
    cats = [p.catIds.index(c) for c in classes]
    out: dict[str, Any] = {"map": _mean(precision[:, :, :, 0, last])}
    for thr, key in ((0.5, "map_50"), (0.75, "map_75")):
        if thr in ious:
            out[key] = _mean(precision[ious.index(thr), :, :, 0, last])
    out |= {f"map_{a}": _mean(precision[:, :, :, i, last]) for i, a in enumerate(AREAS) if i}
    out |= {f"mar_{m}": _mean(recall[:, :, 0, i]) for i, m in enumerate(p.maxDets)}
    out |= {f"mar_{a}": _mean(recall[:, :, i, last]) for i, a in enumerate(AREAS) if i}
    out["ap_by_iou"] = [_mean(precision[t, :, :, 0, last]) for t in range(len(ious))]
    out["ap_per_class"] = [_mean(precision[:, :, k, 0, last]) for k in cats]
    out["ar_per_class"] = [_mean(recall[:, k, 0, last]) for k in cats]
    out["curves"] = {
        t: [_mean(precision[ious.index(t), r, cats, 0, last]) for r in range(len(p.recThrs))] for t in ious
    }
    return out


def _xyxy(bbox: list[float]) -> list[float]:
    x, y, w, h = bbox
    return [x, y, x + w, y + h]


def _maite_batch(gt: dict[str, Any], dets: list[dict[str, Any]], *, crowd: bool = True, area: bool = True):
    """Per-image MAITE-shaped (preds, targets, metadatas), as a dataset would give them."""
    preds, targets, metadatas = [], [], []
    for im in gt["images"]:
        p = [d for d in dets if d["image_id"] == im["id"]]
        t = [a for a in gt["annotations"] if a["image_id"] == im["id"]]
        preds.append(
            Detections(
                boxes=np.array([_xyxy(d["bbox"]) for d in p]).reshape(-1, 4),
                labels=np.array([d["category_id"] for d in p], dtype=np.int64),
                scores=np.array([d["score"] for d in p]),
            )
        )
        targets.append(
            Detections(
                boxes=np.array([_xyxy(a["bbox"]) for a in t]).reshape(-1, 4),
                labels=np.array([a["category_id"] for a in t], dtype=np.int64),
                scores=np.ones(len(t)),
            )
        )
        metadata: dict[str, Any] = {"id": im["id"]}
        if crowd:
            metadata["iscrowd"] = [a.get("iscrowd", 0) for a in t]
        if area:
            metadata["area"] = [a["area"] for a in t]
        metadatas.append(metadata)
    return preds, targets, metadatas


def _as_seen_without(gt: dict[str, Any], *, crowd: bool, area: bool) -> dict[str, Any]:
    """The ground truth the evaluator sees when the metadata lacks crowd flags and/or areas."""
    gt = copy.deepcopy(gt)
    for ann in gt["annotations"]:
        if not crowd:
            ann["iscrowd"] = 0
        if not area:
            ann["area"] = float(ann["bbox"][2] * ann["bbox"][3])
    return gt


def _run(preds, targets, metadatas, metric=None) -> dict[str, Any]:
    metric = metric or coco_map_torch_metric_factory()
    metric.update(preds, targets, metadatas)
    return metric.compute()


def _assert_scalar(got: float | None, expected: float, key: str) -> None:
    if expected == -1:
        assert got is None, key
    else:
        assert got == pytest.approx(expected, abs=TOL), key


def _sample(name: str = "coco_dataset") -> tuple[dict[str, Any], list[dict[str, Any]]]:
    gt = json.loads(COCO_SAMPLES[name].read_text())
    return gt, _make_detections(gt)


# --- COCO factory ------------------------------------------------------------


@pytest.mark.parametrize("sample", COCO_SAMPLES)
@pytest.mark.parametrize(("crowd", "area"), [(True, True), (True, False), (False, True), (False, False)])
def test_coco_factory_matches_pycocotools(sample, crowd, area):
    gt, dets = _sample(sample)
    expected = _pycocotools_stats(_as_seen_without(gt, crowd=crowd, area=area), dets)

    result = _run(*_maite_batch(gt, dets, crowd=crowd, area=area))

    assert list(result)[: len(COCO_MAP_KEYS)] == list(COCO_MAP_KEYS)
    for key in COCO_MAP_KEYS:
        _assert_scalar(result[key], expected[key], key)


@pytest.mark.parametrize("sample", COCO_SAMPLES)
def test_coco_factory_arrays_match_pycocotools(sample):
    gt, dets = _sample(sample)
    result = _run(*_maite_batch(gt, dets))
    ref = _reference(_pycocotools_eval(gt, dets), result["classes"].tolist())

    assert set(result) == {
        *COCO_MAP_KEYS,
        "iou_thresholds",
        "ap_by_iou",
        "classes",
        "ap_per_class",
        "ar_per_class",
        "recall_thresholds",
        "pr_curve_iou50",
        "pr_curve_iou75",
    }
    np.testing.assert_array_equal(result["iou_thresholds"], Params(iouType="bbox").iouThrs)
    np.testing.assert_array_equal(result["recall_thresholds"], Params(iouType="bbox").recThrs)
    np.testing.assert_allclose(result["ap_by_iou"], ref["ap_by_iou"], atol=TOL)
    assert np.mean(result["ap_by_iou"]) == pytest.approx(result["map"], abs=TOL)
    np.testing.assert_allclose(result["ap_per_class"], ref["ap_per_class"], atol=TOL)
    np.testing.assert_allclose(result["ar_per_class"], ref["ar_per_class"], atol=TOL)
    np.testing.assert_allclose(result["pr_curve_iou50"], ref["curves"][0.5], atol=TOL)
    np.testing.assert_allclose(result["pr_curve_iou75"], ref["curves"][0.75], atol=TOL)


def test_crowd_and_area_metadata_change_the_result():
    # Guards the parity test above: if the metadata were silently dropped, the
    # with- and without-metadata expectations would have to coincide.
    gt, dets = _sample()
    with_meta = _run(*_maite_batch(gt, dets, crowd=True, area=True))
    without = _run(*_maite_batch(gt, dets, crowd=False, area=False))
    assert abs(with_meta["map_medium"] - without["map_medium"]) > 0.01
    assert abs(with_meta["mar_large"] - without["mar_large"]) > 0.01


def test_metadata_is_optional_per_datum():
    # A datum with crowd/area metadata and one without, in one update: the one
    # without falls back to non-crowd and box area (torchmetrics would otherwise
    # treat its missing area as 0, i.e. every box "small").
    gt, dets = _sample("coco_resized_val2017")
    preds, targets, metadatas = _maite_batch(gt, dets)
    no_meta_image = gt["images"][0]["id"]
    metadatas[0] = {"id": no_meta_image}
    seen = copy.deepcopy(gt)
    for ann in seen["annotations"]:
        if ann["image_id"] == no_meta_image:
            ann["iscrowd"] = 0
            ann["area"] = float(ann["bbox"][2] * ann["bbox"][3])

    result = _run(preds, targets, metadatas)
    expected = _pycocotools_stats(seen, dets)
    for key in COCO_MAP_KEYS:
        _assert_scalar(result[key], expected[key], key)


def test_coco_parameters_are_pycocotools_own():
    tm = coco_map_torch_metric_factory()._od_metric
    params = Params(iouType="bbox")
    assert tm.iou_thresholds == params.iouThrs.tolist()
    assert tm.rec_thresholds == params.recThrs.tolist()
    assert tm.max_detection_thresholds == params.maxDets


# --- Configurable factory ----------------------------------------------------

CONFIGS = {
    "IoU .75 only": {"iou_thresholds": [0.75], "recall_points": 101, "max_dets": [1, 10, 100]},
    "IoU .5, 11-point grid": {"iou_thresholds": [0.5], "recall_points": 11, "max_dets": [1, 10, 100]},
    "COCO IoUs, maxDets 1/10/300": {
        "iou_thresholds": np.linspace(0.5, 0.95, 10).tolist(),
        "recall_points": 101,
        "max_dets": [1, 10, 300],
    },
    "IoU .3/.5/.7, maxDets 1/5/20": {"iou_thresholds": [0.3, 0.5, 0.7], "recall_points": 41, "max_dets": [1, 5, 20]},
}


@pytest.mark.parametrize("config", CONFIGS)
def test_configurable_factory_matches_pycocotools(config):
    # These include the settings torchmetrics' own summary gets wrong (with the
    # pycocotools backend, map = -1 unless the last maxDets is 100), which is
    # why the wrapper computes everything from the extended_summary arrays.
    c = CONFIGS[config]
    gt, dets = _sample()
    metric = map_torch_metric_factory(
        iou_thresholds=c["iou_thresholds"], recall_points=c["recall_points"], max_detection_thresholds=c["max_dets"]
    )
    result = _run(*_maite_batch(gt, dets), metric=metric)
    ev = _pycocotools_eval(
        gt, dets, iou_thresholds=c["iou_thresholds"], recall_points=c["recall_points"], max_dets=c["max_dets"]
    )
    ref = _reference(ev, result["classes"].tolist())

    scalar_keys = [k for k in ref if not isinstance(ref[k], list | dict)]
    assert [k for k in result if not isinstance(result[k], np.ndarray)] == scalar_keys
    for key in scalar_keys:
        _assert_scalar(result[key], ref[key], key)
    np.testing.assert_allclose(result["ap_by_iou"], ref["ap_by_iou"], atol=TOL)
    np.testing.assert_allclose(result["ap_per_class"], ref["ap_per_class"], atol=TOL)
    np.testing.assert_allclose(result["ar_per_class"], ref["ar_per_class"], atol=TOL)
    np.testing.assert_array_equal(result["recall_thresholds"], ev.params.recThrs)
    curve_keys = sorted(k for k in result if k.startswith("pr_curve_iou"))
    assert len(curve_keys) == len(c["iou_thresholds"])  # default: a curve at every threshold
    for t in c["iou_thresholds"]:
        np.testing.assert_allclose(result[f"pr_curve_iou{t * 100:g}"], ref["curves"][t], atol=TOL)


def test_configurable_defaults_are_coco():
    gt, dets = _sample()
    batch = _maite_batch(gt, dets)
    coco = _run(*batch)
    configurable = _run(*batch, metric=map_torch_metric_factory())
    for key in COCO_MAP_KEYS:
        assert configurable[key] == coco[key], key
    assert len([k for k in configurable if k.startswith("pr_curve_iou")]) == 10


def test_chosen_pr_curves():
    gt, dets = _sample()
    metric = map_torch_metric_factory(iou_thresholds=[0.5, 0.55, 0.6], pr_curve_iou_thresholds=[0.55])
    result = _run(*_maite_batch(gt, dets), metric=metric)
    assert [k for k in result if k.startswith("pr_curve")] == ["pr_curve_iou55"]
    assert "map_75" not in result


# --- Reduced outputs ---------------------------------------------------------


@pytest.mark.parametrize("num_classes", [80, 1000])
def test_outputs_fit_the_store(num_classes):
    rng = np.random.default_rng(0)
    preds, targets = [], []
    for _ in range(4):
        n = 2 * num_classes // 4
        xy = rng.uniform(0, 500, (n, 2))
        boxes = np.c_[xy, xy + rng.uniform(4, 200, (n, 2))]
        labels = rng.integers(0, num_classes, n)
        targets.append(Detections(boxes, labels, np.ones(n)))
        jittered = boxes + rng.normal(0, 3, boxes.shape)
        jittered = np.sort(jittered.reshape(-1, 2, 2), axis=1).reshape(-1, 4)  # no inverted boxes
        preds.append(Detections(jittered, labels, rng.uniform(0, 1, n)))
    for metric in (coco_map_torch_metric_factory(), map_torch_metric_factory()):
        result = _run(preds, targets, [], metric=metric)
        assert not RAW_KEYS & set(result)
        for key, value in result.items():
            if isinstance(value, np.ndarray):
                assert value.ndim == 1, key
                assert value.size <= MAX_OUTPUT_ELEMENTS, key
            else:
                assert value is None or isinstance(value, float), key
        assert result["classes"].size == len(np.unique(np.concatenate([t.labels for t in targets])))


def test_class_without_ground_truth_is_minus_one():
    metric = coco_map_torch_metric_factory()
    gt = _single([[0, 0, 50, 50]], [1])
    pred = _single([[0, 0, 50, 50], [100, 100, 150, 150]], [1, 7], np.array([0.9, 0.8]))
    result = _run([pred], [gt], [], metric=metric)
    assert result["classes"].tolist() == [1, 7]
    assert result["ap_per_class"].tolist() == [pytest.approx(1.0), -1.0]


# --- Metric ids --------------------------------------------------------------


def test_metric_ids():
    coco = coco_map_torch_metric_factory().metadata["id"]
    default = map_torch_metric_factory().metadata["id"]
    assert coco.startswith("coco_map_")
    assert default.startswith("map_")
    assert coco == coco_map_torch_metric_factory().metadata["id"]
    assert default == map_torch_metric_factory().metadata["id"]
    # Every argument is part of the id.
    variants = [
        map_torch_metric_factory(iou_thresholds=[0.75]),
        map_torch_metric_factory(recall_points=11),
        map_torch_metric_factory(max_detection_thresholds=[1, 10, 300]),
        map_torch_metric_factory(pr_curve_iou_thresholds=[0.5]),
    ]
    ids = {default, coco, *(m.metadata["id"] for m in variants)}
    ids |= {map50_torch_metric_factory().metadata["id"], multiclass_map50_torch_metric_factory().metadata["id"]}
    assert len(ids) == len(variants) + 4


def test_equivalent_pr_curve_arguments_share_a_metric_id():
    # Order, and float noise within the matching tolerance, do not change which curves are returned.
    equivalent = ([0.5, 0.75], [0.75, 0.5], [0.5 + 1e-12, 0.75])
    metrics = [map_torch_metric_factory(pr_curve_iou_thresholds=c) for c in equivalent]
    assert len({m.metadata["id"] for m in metrics}) == 1
    assert all(list(m._curve_indices) == ["pr_curve_iou50", "pr_curve_iou75"] for m in metrics)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"iou_thresholds": []}, "iou_thresholds"),
        ({"iou_thresholds": [0.5, 0.5]}, "iou_thresholds"),
        ({"iou_thresholds": [0.75, 0.5]}, "iou_thresholds"),
        ({"iou_thresholds": [0.0]}, "iou_thresholds"),
        ({"iou_thresholds": [1.1]}, "iou_thresholds"),
        ({"recall_points": 1}, "recall_points"),
        ({"recall_points": MAX_OUTPUT_ELEMENTS + 1}, "recall_points"),
        ({"recall_points": 101.0}, "recall_points"),
        ({"max_detection_thresholds": [100]}, "max_detection_thresholds"),
        ({"max_detection_thresholds": [1, 10, 100, 1000]}, "max_detection_thresholds"),
        ({"max_detection_thresholds": [10, 1, 100]}, "max_detection_thresholds"),
        ({"max_detection_thresholds": [0, 10, 100]}, "max_detection_thresholds"),
        ({"pr_curve_iou_thresholds": [0.42]}, "PR curve IoU threshold 0.42"),
        # Both would be returned as pr_curve_iou50 (the default curves are every IoU threshold).
        ({"iou_thresholds": [0.5, 0.5000001]}, "would both be returned as 'pr_curve_iou50'"),
        ({"pr_curve_iou_thresholds": [0.5, 0.5]}, "given more than once"),
        ({"pr_curve_iou_thresholds": [0.5, 0.5 + 1e-12]}, "given more than once"),  # the same threshold
    ],
)
def test_configurable_factory_rejects_bad_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        map_torch_metric_factory(**kwargs)


# --- Edge cases and input handling -------------------------------------------


_GOOD_MAP_SETTINGS = {"extended_summary": True, "average": "macro", "box_format": "xyxy", "iou_type": "bbox"}


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("extended_summary", False),  # compute() would raise KeyError: no precision/recall arrays
        ("average", "micro"),  # compute() would raise IndexError: the class axis is collapsed
        ("box_format", "xywh"),
        ("box_format", "cxcywh"),
        ("iou_type", "segm"),
        ("iou_type", ("bbox", "segm")),
    ],
)
def test_map_metric_rejects_settings_compute_cannot_use(setting, value):
    od_metric = MeanAveragePrecision(**(_GOOD_MAP_SETTINGS | {setting: value}))
    with pytest.raises(ValueError, match=rf"{setting}=.*\(needs"):
        TorchODMapMetric(od_metric, pr_curve_iou_thresholds=(), metric_id="bad")


def test_map_metric_lists_every_wrong_setting():
    od_metric = MeanAveragePrecision(extended_summary=False, average="micro", box_format="xywh", iou_type="segm")
    with pytest.raises(ValueError) as error:
        TorchODMapMetric(od_metric, pr_curve_iou_thresholds=(), metric_id="bad")
    for setting in _GOOD_MAP_SETTINGS:
        assert f"{setting}=" in str(error.value)


def test_map_metric_accepts_the_required_settings():
    TorchODMapMetric(MeanAveragePrecision(**_GOOD_MAP_SETTINGS), pr_curve_iou_thresholds=(), metric_id="good")


def _single(boxes, labels, scores=None) -> Detections:
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return Detections(boxes, np.asarray(labels, dtype=np.int64), np.ones(len(boxes)) if scores is None else scores)


def test_undefined_area_ranges_are_none():
    # One large object, detected exactly: no small or medium ground truth.
    metric = coco_map_torch_metric_factory()
    assert isinstance(metric, TorchODMapMetric)
    metric.update([_single([[0, 0, 200, 200]], [1], np.array([0.9]))], [_single([[0, 0, 200, 200]], [1])], [])
    result = metric.compute()
    assert result["map"] == pytest.approx(1.0)
    assert result["map_large"] == pytest.approx(1.0)
    for key in ("map_small", "map_medium", "mar_small", "mar_medium"):
        assert result[key] is None, key


def test_no_ground_truth_raises():
    metric = coco_map_torch_metric_factory()
    metric.update([_single([[0, 0, 10, 10]], [1], np.array([0.5]))], [_single([], [])], [])
    with pytest.raises(MetricInputDataError, match="'map' is undefined.*no ground-truth boxes were added"):
        metric.compute()


def test_only_crowd_ground_truth_raises():
    # Ground truth was added, but crowd regions are not scored, so the error must not say there was none.
    metric = coco_map_torch_metric_factory()
    box = [[0, 0, 50, 50]]
    pred = _single(box, [1], np.array([0.9]))
    metric.update([pred, pred], [_single(box, [1]), _single([], [])], [{"iscrowd": [1]}, {}])
    with pytest.raises(MetricInputDataError, match="'map' is undefined.*every ground-truth box is a crowd region"):
        metric.compute()


@pytest.mark.parametrize("batches", [[], [([], [])]], ids=["no-update", "empty-update"])
def test_compute_with_nothing_added_raises(batches):
    # torchmetrics leaves "precision" out of its results when no images were added.
    metric = coco_map_torch_metric_factory()
    for preds, targets in batches:
        metric.update(preds, targets, [])
    with pytest.raises(MetricInputDataError, match="before any datums were added"):
        metric.compute()


def test_compute_after_reset_raises():
    metric = coco_map_torch_metric_factory()
    metric.update([_single([[0, 0, 50, 50]], [1], np.array([0.9]))], [_single([[0, 0, 50, 50]], [1])], [])
    metric.reset()
    with pytest.raises(MetricInputDataError, match="before any datums were added"):
        metric.compute()


def test_reset_clears_state():
    metric = coco_map_torch_metric_factory()
    metric.update([_single([[0, 0, 50, 50]], [1], np.array([0.9]))], [_single([[100, 100, 150, 150]], [1])], [])
    assert metric.compute()["map"] == 0.0
    metric.reset()
    metric.update([_single([[0, 0, 50, 50]], [1], np.array([0.9]))], [_single([[0, 0, 50, 50]], [1])], [])
    assert metric.compute()["map"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("metadatas", "match"),
    [
        ([{"iscrowd": [0]}], "one value per ground-truth box"),
        ([{"area": [1.0, 2.0, 3.0]}], "one value per ground-truth box"),
        ([{"iscrowd": [0, 2]}], "must be 0 or 1"),
        ([{"area": [1.0, -1.0]}], "finite and non-negative"),
        ([{"area": [1.0, float("nan")]}], "finite and non-negative"),
        # torchmetrics would swap an area of 0 for the box area; pycocotools would call it "small".
        ([{"area": [1.0, 0.0]}], "'area' values must be positive"),
        ([{}, {}], "2 datum metadata entries for 1 targets"),
    ],
)
def test_malformed_metadata_is_rejected(metadatas, match):
    target = _single([[0, 0, 10, 10], [20, 20, 40, 40]], [1, 1])
    pred = _single([[0, 0, 10, 10]], [1], np.array([0.9]))
    metric = coco_map_torch_metric_factory()
    with pytest.raises(MetricInputDataError, match=match):
        metric.update([pred], [target], metadatas)


_GOOD_BOXES = [[0, 0, 10, 10], [20, 20, 40, 40]]
_GOOD_PRED = _single([[0, 0, 10, 10]], [1], np.array([0.9]))
_GOOD_TARGET = _single(_GOOD_BOXES, [1, 1])

# Every object-detection metric shares the same input validation.
_ALL_OD_FACTORIES = pytest.mark.parametrize(
    "factory",
    [coco_map_torch_metric_factory, map_torch_metric_factory, map50_torch_metric_factory,
     multiclass_map50_torch_metric_factory],
)  # fmt: skip


@_ALL_OD_FACTORIES
@pytest.mark.parametrize(
    ("pred", "target", "match"),
    [
        (_single([[0, 0, float("nan"), 10]], [1], np.array([0.9])), _GOOD_TARGET, "non-finite"),
        (_single([[0, 0, float("inf"), 10]], [1], np.array([0.9])), _GOOD_TARGET, "non-finite"),
        (_single([[0, 0, 10, 10]], [1], np.array([float("nan")])), _GOOD_TARGET, "scores.*non-finite"),
        (_GOOD_PRED, _single([[0, 0, 10, 10], [40, 20, 20, 40]], [1, 1]), "target boxes.*inverted"),
        (_GOOD_PRED, _single([[0, 0, 10, 10], [20, 40, 40, 20]], [1, 1]), "target boxes.*inverted"),
        (_single([[10, 0, 0, 10]], [1], np.array([0.9])), _GOOD_TARGET, "prediction boxes.*inverted"),
        (Detections(np.zeros(8), np.array([1, 1]), np.array([0.9, 0.9])), _GOOD_TARGET, r"expected shape \(N, 4\)"),
        (_GOOD_PRED, Detections(np.zeros((2, 5)), np.array([1, 1]), np.ones(2)), r"expected shape \(N, 4\)"),
        (Detections(np.array([["0", "0", "1", "1"]]), np.array([1]), np.array([0.9])), _GOOD_TARGET, "numeric"),
        # Per-class (N, CLASSES) scores, which MAITE allows but torchmetrics' mAP does not.
        (_single(_GOOD_BOXES, [0, 1], np.array([[0.9, 0.1], [0.2, 0.8]])), _GOOD_TARGET, "Per-class"),
        (_single(_GOOD_BOXES, [1, 1], np.array([0.9])), _GOOD_TARGET, r"prediction scores.*shape \(2,\)"),
        (_single(_GOOD_BOXES, [1], np.array([0.9, 0.8])), _GOOD_TARGET, r"prediction labels.*shape \(2,\)"),
        (_GOOD_PRED, _single(_GOOD_BOXES, [1, 1, 1]), r"target labels.*shape \(2,\)"),
    ],
)
def test_malformed_detections_are_rejected(factory, pred, target, match):
    metric = factory()
    with pytest.raises(MetricInputDataError, match=match):
        metric.update([pred], [target], [])


@_ALL_OD_FACTORIES
def test_nan_prediction_does_not_score(factory):
    # Regression: a NaN predicted box used to score mAP 1.0 against a valid ground-truth box.
    metric = factory()
    with pytest.raises(MetricInputDataError, match="non-finite"):
        metric.update(
            [_single([[float("nan"), 0, 10, 10]], [1], np.array([0.9]))], [_single([[0, 0, 10, 10]], [1])], []
        )


@_ALL_OD_FACTORIES
def test_preds_and_targets_must_align(factory):
    metric = factory()
    with pytest.raises(MetricInputDataError, match="1 predictions for 2 targets"):
        metric.update([_GOOD_PRED], [_single([[0, 0, 10, 10]], [1]), _single([[0, 0, 10, 10]], [1])], [])


@pytest.mark.parametrize(
    "metadata",
    [{"area": ["1", "2"]}, {"iscrowd": ["0", "0"]}, {"area": [1.0, None]}, {"iscrowd": [True, False]}, {"area": "big"}],
)
def test_non_numeric_metadata_is_rejected(metadata):
    metric = coco_map_torch_metric_factory()
    with pytest.raises(MetricInputDataError, match="must be numeric"):
        metric.update([_GOOD_PRED], [_GOOD_TARGET], [metadata])


@_ALL_OD_FACTORIES
def test_empty_detections_are_accepted(factory):
    # `[]` is how a datum with no boxes arrives; it is the one shape other than (N, 4) that is allowed.
    metric = factory()
    metric.update([Detections(np.array([]), np.array([]), np.array([]))], [_single([[0, 0, 10, 10]], [1])], [])
    assert all(value == 0.0 for key, value in metric.compute().items() if key in ("map", "map_50", "map_50_classwise"))


# --- Image order -------------------------------------------------------------

# Two images with one object each and one detection each, both scored 0.9: image
# 9's detection misses, image 10's hits. pycocotools ranks equal scores in sorted
# image-id order (the miss first, so mAP 0.25); ranked the other way it is 0.50.
# 9 < 10 numerically but "10" < "9" as strings, so a string sort would also fail.
_TIE_GT_BOX = [10.0, 10.0, 50.0, 50.0]
_TIE_IMAGES = {9: [200.0, 200.0, 240.0, 240.0], 10: _TIE_GT_BOX}  # image id -> detection box


def _tie_pycocotools_map_50() -> float:
    def xywh(box):
        return [box[0], box[1], box[2] - box[0], box[3] - box[1]]

    gt = {
        "images": [{"id": i, "width": 300, "height": 300} for i in _TIE_IMAGES],
        "categories": [{"id": 1, "name": "object"}],
        "annotations": [
            {"id": i, "image_id": i, "category_id": 1, "iscrowd": 0, "bbox": xywh(_TIE_GT_BOX), "area": 1600.0}
            for i in _TIE_IMAGES
        ],
    }
    dets = [{"image_id": i, "category_id": 1, "score": 0.9, "bbox": xywh(box)} for i, box in _TIE_IMAGES.items()]
    return _pycocotools_stats(gt, dets)["map_50"]


def _tie_map_50(factory, order, ids) -> float:
    metric = factory()
    preds = [_single([_TIE_IMAGES[i]], [1], np.array([0.9])) for i in order]
    targets = [_single([_TIE_GT_BOX], [1]) for _ in order]
    metric.update(preds, targets, [{"id": ids[i]} for i in order])
    result = metric.compute()
    return float(result["map_50_classwise" if "map_50_classwise" in result else "map_50"])


@_ALL_OD_FACTORIES
@pytest.mark.parametrize("order", [[9, 10], [10, 9]], ids=["id-order", "reversed"])
def test_equal_scores_are_ranked_in_image_id_order(factory, order):
    expected = _tie_pycocotools_map_50()
    assert expected == pytest.approx(0.2525, abs=1e-4)  # the miss ranked first
    assert _tie_map_50(factory, order, {9: 9, 10: 10}) == pytest.approx(expected, abs=TOL)


@pytest.mark.parametrize("order", [[9, 10], [10, 9]], ids=["id-order", "reversed"])
def test_integer_ids_are_numpy_or_python(order):
    ids = {9: np.int64(9), 10: np.int64(10)}
    assert _tie_map_50(coco_map_torch_metric_factory, order, ids) == pytest.approx(_tie_pycocotools_map_50(), abs=TOL)


@pytest.mark.parametrize("order", [[9, 10], [10, 9]], ids=["id-order", "reversed"])
def test_string_ids_sort_as_strings(order):
    # "a" (the miss) sorts before "b" (the hit) whatever order they arrive in.
    ids = {9: "a", 10: "b"}
    assert _tie_map_50(coco_map_torch_metric_factory, order, ids) == pytest.approx(0.2525, abs=1e-4)


def test_datums_without_ids_keep_arrival_order():
    def map_50(order):
        metric = coco_map_torch_metric_factory()
        preds = [_single([_TIE_IMAGES[i]], [1], np.array([0.9])) for i in order]
        metric.update(preds, [_single([_TIE_GT_BOX], [1]) for _ in order], [])
        return metric.compute()["map_50"]

    assert map_50([9, 10]) == pytest.approx(0.2525, abs=1e-4)
    assert map_50([10, 9]) == pytest.approx(0.5050, abs=1e-4)


def test_order_holds_across_update_calls():
    # Image 10 arrives in an earlier batch than image 9; the result still follows the ids.
    metric = coco_map_torch_metric_factory()
    for i in (10, 9):
        metric.update([_single([_TIE_IMAGES[i]], [1], np.array([0.9]))], [_single([_TIE_GT_BOX], [1])], [{"id": i}])
    assert metric.compute()["map_50"] == pytest.approx(_tie_pycocotools_map_50(), abs=TOL)
    # compute() can be called again with the same result.
    assert metric.compute()["map_50"] == pytest.approx(_tie_pycocotools_map_50(), abs=TOL)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_mps_tensors_are_accepted():
    # MPS has no float64; target boxes used to be converted to float64 on their own device.
    def on_mps(det: Detections) -> Detections:
        return Detections(
            torch.as_tensor(det.boxes, dtype=torch.float32, device="mps"),
            torch.as_tensor(det.labels, dtype=torch.int64, device="mps"),
            torch.as_tensor(det.scores, dtype=torch.float32, device="mps"),
        )

    metric = coco_map_torch_metric_factory()
    box = [[0.0, 0.0, 50.0, 50.0]]
    metric.update([on_mps(_single(box, [1], np.array([0.9])))], [on_mps(_single(box, [1]))], [{"id": 1}])
    assert metric.compute()["map"] == pytest.approx(1.0)
