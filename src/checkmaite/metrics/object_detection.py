import math
from collections.abc import Mapping, Sequence
from itertools import pairwise
from numbers import Integral
from typing import Any, cast

import numpy as np
import torch
from maite.protocols import MetricMetadata
from maite.protocols import object_detection as od
from torchmetrics import Metric as TorchMetric
from torchmetrics.detection import MeanAveragePrecision

from checkmaite.core._utils import id_hash

__all__ = [
    "COCO_MAP_KEYS",
    "MAX_OUTPUT_ELEMENTS",
    "MetricInputDataError",
    "MissingTorchMetricKeyError",
    "TorchODMapMetric",
    "TorchODMetric",
    "TorchODMultiClassMap50",
    "coco_map_torch_metric_factory",
    "map50_torch_metric_factory",
    "map_torch_metric_factory",
    "multiclass_map50_torch_metric_factory",
]


class MissingTorchMetricKeyError(Exception):
    pass


class MetricInputDataError(Exception):
    pass


def _numeric_tensor(raw: Any, *, where: str) -> torch.Tensor:
    """Convert a detection field to a tensor, rejecting non-numeric input.

    Bool and complex tensors are rejected rather than reinterpreted as numbers.
    Conversion errors (ragged lists, strings) are reported as `MetricInputDataError`.
    """
    try:
        tensor = torch.as_tensor(raw)
    except (TypeError, ValueError, RuntimeError) as error:
        raise MetricInputDataError(
            f"{where}: expected a numeric array, got {type(raw).__name__} ({type(error).__name__}: {error})."
        ) from error
    if tensor.dtype == torch.bool or tensor.is_complex():
        raise MetricInputDataError(f"{where}: expected a real numeric array, got dtype {tensor.dtype}.")
    return tensor


def _validated_detections(det: od.ObjectDetectionTarget, *, where: str, scored: bool) -> dict[str, torch.Tensor]:
    """Validate one datum's detections and return the dict torchmetrics expects.

    Boxes must be `(N, 4)` xyxy with finite values and `x2 >= x1`, `y2 >= y1`.
    The shape is checked as given, never reshaped: an empty 1-D array (`[]`,
    a datum with no boxes) is the one accepted exception. Without these
    checks a NaN coordinate can score as a perfect match, and torchmetrics
    silently drops an inverted ground-truth box. Labels, and scores when
    `scored`, must hold one value per box, and scores must be finite.
    Ground-truth scores are unused and are not passed on.
    """
    boxes = _numeric_tensor(det.boxes, where=f"{where} boxes")
    if boxes.ndim == 1 and boxes.shape[0] == 0:
        boxes = boxes.reshape(0, 4)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise MetricInputDataError(f"{where} boxes: expected shape (N, 4), got {tuple(boxes.shape)}.")
    if not torch.isfinite(boxes).all():
        raise MetricInputDataError(f"{where} boxes: contains non-finite values (NaN or infinity).")
    if (boxes[:, 2] < boxes[:, 0]).any() or (boxes[:, 3] < boxes[:, 1]).any():
        raise MetricInputDataError(
            f"{where} boxes: expected xyxy corners with x2 >= x1 and y2 >= y1, got inverted boxes."
        )
    num_boxes = boxes.shape[0]
    result = {"boxes": boxes, "labels": _per_box_vector(det.labels, num_boxes, where=f"{where} labels")}
    if scored:
        scores = _per_box_vector(det.scores, num_boxes, where=f"{where} scores")
        if not torch.isfinite(scores).all():
            raise MetricInputDataError(f"{where} scores: contains non-finite values (NaN or infinity).")
        result["scores"] = scores
    return result


def _per_box_vector(raw: Any, num_boxes: int, *, where: str) -> torch.Tensor:
    """Validate a field holding one value per box: numeric, shape `(num_boxes,)`.

    MAITE also allows `(N, CLASSES)` scores, but torchmetrics' mAP takes one
    score per box, so per-class scores are rejected here with a clear error.
    """
    tensor = _numeric_tensor(raw, where=where)
    if tensor.ndim != 1 or tensor.shape[0] != num_boxes:
        hint = " Per-class (N, CLASSES) scores are not supported; pass one score per box." if tensor.ndim == 2 else ""
        raise MetricInputDataError(
            f"{where}: expected shape ({num_boxes},), one value per box, got {tuple(tensor.shape)}.{hint}"
        )
    return tensor


def _validated_batch(
    preds: Sequence[od.ObjectDetectionTarget],
    targets: Sequence[od.ObjectDetectionTarget],
    metadatas: Sequence[od.DatumMetadataType],
) -> tuple[list[dict[str, torch.Tensor]], list[dict[str, torch.Tensor]]]:
    """Validate a batch of predictions and targets and convert them to torchmetrics' input dicts."""
    if len(preds) != len(targets):
        raise MetricInputDataError(
            f"Got {len(preds)} predictions for {len(targets)} targets; pass one prediction per target."
        )
    if metadatas and len(metadatas) != len(targets):
        raise MetricInputDataError(
            f"Got {len(metadatas)} datum metadata entries for {len(targets)} targets; pass one per target or none."
        )
    preds_tm = [_validated_detections(p, where=f"Datum {i}: prediction", scored=True) for i, p in enumerate(preds)]
    targets_tm = [_validated_detections(t, where=f"Datum {i}: target", scored=False) for i, t in enumerate(targets)]
    return preds_tm, targets_tm


def _image_order_key(metadata: Mapping[str, Any] | None) -> tuple[int, Any]:
    """Sort key putting datums in pycocotools' image order: by datum `id`.

    pycocotools evaluates images in sorted image-id order, and that order
    breaks ties between equal-score detections in different images.
    torchmetrics instead numbers images in the order they reach it. Integer
    ids sort numerically (as COCO's do), then string ids, then datums with no
    usable `id`. `sorted()` is stable, so equal keys keep arrival order.
    """
    datum_id = metadata.get("id") if metadata else None
    if isinstance(datum_id, Integral) and not isinstance(datum_id, bool | np.bool_):
        return (0, int(datum_id))
    if isinstance(datum_id, str):
        return (1, datum_id)
    return (2, 0)


class TorchODMetric:
    """A MAITE-compliant wrapper for object-detection metrics from the torchmetric package.

    The purpose of this wrapper is primarily to convert ObjectDetectionTarget MAITE classes
    into `dict[str, torch.Tensor]` that are the required input to the torchmetric package.
    See the `to_tensor_dict` method for details. It also adds a convenience feature for only
    returning a specific metric (if not specified, then all metrics will be returned).

    Datums are held until `compute()` and passed to torchmetrics sorted by their
    metadata `id` (integers numerically, then strings), the order pycocotools
    evaluates images in. That order breaks ties between equal-score detections
    in different images, so results do not depend on the order datums were
    added in. Datums without an `id` (or with no metadata) come last, in the
    order they were added.

    Parameters
    ----------
    od_metric : TorchMetric
        The torchmetric object detection metric.
    return_key : str | None, optional
        If specified, only this key from the metric results will be returned.
        Default is None, which returns all metrics.
    metric_id : str
        Identifier for the metric.

    Attributes
    ----------
    metadata : MetricMetadata
        Metadata for the metric.
    """

    def __init__(self, od_metric: TorchMetric, return_key: str | None = None, *, metric_id: str) -> None:
        """Initialize the Torch object detection metric wrapper.

        Parameters
        ----------
        od_metric : TorchMetric
            The torchmetrics object detection metric to wrap.
        return_key : str, optional
            The specific metric key to return. Default is None.
        metric_id : str
            Identifier for metric.
        """
        self._od_metric = od_metric
        self.return_key: str | None = return_key
        self.metadata = MetricMetadata(id=metric_id)
        # (sort key, prediction, target) per datum added since the last reset.
        self._pending: list[tuple[tuple[int, Any], dict[str, torch.Tensor], dict[str, torch.Tensor]]] = []

    @staticmethod
    def to_tensor_dict(tgt: od.ObjectDetectionTarget) -> dict[str, torch.Tensor]:
        """Convert an ObjectDetectionTarget into dict expected by torchmetrics.

        Parameters
        ----------
        tgt : od.ObjectDetectionTarget
            The object detection target to convert.

        Returns
        -------
        dict[str, torch.Tensor]
            A dictionary with "boxes", "scores", and "labels" keys,
            and corresponding torch tensors as values.
        """
        return {
            "boxes": torch.as_tensor(tgt.boxes),
            "scores": torch.as_tensor(tgt.scores),
            "labels": torch.as_tensor(tgt.labels),
        }

    def update(
        self,
        preds: Sequence[od.ObjectDetectionTarget],
        targets: Sequence[od.ObjectDetectionTarget],
        metadatas: Sequence[od.DatumMetadataType] = [],
    ) -> None:
        """Add predictions and targets to metric's cache for later calculation.

        Parameters
        ----------
        preds : Sequence[od.ObjectDetectionTarget]
            A sequence of predicted object detection targets.
        targets : Sequence[od.ObjectDetectionTarget]
            A sequence of ground truth object detection targets.
        metadatas : Sequence[od.DatumMetadataType]
            Datum metadata, aligned with `targets`; may be empty. Its `id`
            sets the image order used to break score ties (see the class
            docstring).

        Raises
        ------
        MetricInputDataError
            If `preds` and `targets` differ in length; a box array is not
            `(N, 4)`, holds a non-finite value or an inverted box (`x2 < x1`
            or `y2 < y1`); labels or predicted scores are not one value per
            box (shape `(N,)`); a predicted score is non-finite; any field
            is non-numeric; or `metadatas` is not empty and not aligned with
            `targets`.
        """
        preds_tm, targets_tm = _validated_batch(preds, targets, metadatas)
        self._add(preds_tm, targets_tm, metadatas)

    def _add(
        self,
        preds_tm: Sequence[dict[str, torch.Tensor]],
        targets_tm: Sequence[dict[str, torch.Tensor]],
        metadatas: Sequence[od.DatumMetadataType],
    ) -> None:
        for i, (pred, target) in enumerate(zip(preds_tm, targets_tm, strict=True)):
            self._pending.append((_image_order_key(metadatas[i] if metadatas else None), pred, target))

    def _computed(self) -> dict[str, Any]:
        """Pass every held datum to torchmetrics in image order and return its results."""
        ordered = sorted(self._pending, key=lambda entry: entry[0])
        self._od_metric.reset()
        if ordered:
            self._od_metric.update([pred for _, pred, _ in ordered], [target for _, _, target in ordered])
        return cast(dict[str, Any], self._od_metric.compute())

    def compute(self) -> dict[str, Any]:
        """Compute metric value(s) for currently cached predictions and targets.

        Returns
        -------
        dict[str, Any]
            A dictionary of metric results. If `return_key` was specified during
            initialization, only that metric is returned. Otherwise, all computed
            metrics are returned.

        Raises
        ------
        MissingTorchMetricKeyError
            If `return_key` was specified but is not found in the torchmetrics
            results.
        """
        all_results = self._computed()
        if self.return_key:
            if self.return_key not in all_results:
                raise MissingTorchMetricKeyError(f"key '{self.return_key}' not in Torchmetrics results")
            return {self.return_key: all_results[self.return_key]}
        return all_results

    def reset(self) -> None:
        """Clear contents of current metric's cache of predictions and targets."""
        self._pending.clear()
        self._od_metric.reset()


class TorchODMultiClassMap50(TorchODMetric):
    """A MAITE-compliant wrapper for the Torchmetrics MeanAveragePrecision metric with multi-class scores.

    In order to return values in a format compliant with CheckMAITE standards, each
    element returned by compute must be safely convertable to a float.
    Therefore, the compute() method is overridden.

    See CheckMAITE conventions for more details:
    https://openteams-ai.github.io/checkmaite/reference/conventions.html

    Also note that the Metric object does not have access to class names (i.e.
    index2label), so returning class numbers for keys is the best that can be
    done.

    Parameters
    ----------
    _class_map50 : MeanAveragePrecision
        The Torchmetrics MeanAveragePrecision metric instance.
    return_key : str | None, optional
        The primary key to return from the computed metrics.
        Default is "map_50_classwise".
    metric_id : str
        Identifier for the metric.
    """

    def __init__(
        self, _class_map50: MeanAveragePrecision, return_key: str | None = "map_50_classwise", *, metric_id: str
    ) -> None:
        super().__init__(od_metric=_class_map50, return_key=return_key, metric_id=metric_id)

    def compute(self) -> dict[str, Any]:
        """Compute metric value(s) for currently cached predictions and targets.

        MeanAveragePrecision.compute() returns a key 'map_per_class' which is a
        list of mAP per class and another key 'classes' which is a list of
        corresponding class IDs. The dict comprehension in the return statement
        restructures these into a CheckMAITE-compliant format of dict[str, num].

        Returns
        -------
        dict[str, Any]
            A dictionary of metric results. This includes the primary `return_key`
            (e.g., "map_50_classwise"), per-class mAP scores keyed by class ID
            (as a string), and a "per_class_flag" set to 1.
        """
        all_results = self._computed()
        if not self.return_key:
            return all_results
        # With a single class, torchmetrics returns these as 0-d tensors; make them 1-D so they can be indexed.
        classes = torch.atleast_1d(all_results["classes"])
        map_per_class = torch.atleast_1d(all_results["map_per_class"])
        return (
            {self.return_key: all_results["map_50"]}
            | {
                # Added to the return key are entries with the class id as key and the mAP for that class as value
                # Class values are Tensor((1,), dtype=torch.int32) so must cast as int then str to get desired output
                str(int(classes[i])): map_per_class[i]
                for i in range(len(map_per_class))
                if map_per_class[i] >= 0.0  # Metric returns -1.0 for classes not present in the dataset
            }
            | {"per_class_flag": 1}
        )  # Added to indicate that the per-class mAP is present in the output


def _evenly_spaced(start: float, stop: float, num: int) -> list[float]:
    """`num` evenly spaced values, built exactly as pycocotools' `Params` builds its grids."""
    return np.linspace(start, stop, num, endpoint=True).tolist()


# Built exactly as pycocotools' `Params` builds them (float64 `np.linspace`).
# torchmetrics' own defaults use float32 `torch.linspace`, whose recall point
# 0.8 is 0.800000012: a class whose recall is exactly 4/5 then loses that grid
# point, which moves mAP@50 by up to 8e-4 against pycocotools.
_COCO_IOU_THRESHOLDS = _evenly_spaced(0.5, 0.95, 10)
_COCO_RECALL_POINTS = 101
_COCO_REC_THRESHOLDS = _evenly_spaced(0.0, 1.0, _COCO_RECALL_POINTS)
_COCO_MAX_DETECTIONS = [1, 10, 100]

# torchmetrics' evaluation backend for every mAP factory. It gives the same
# numbers as the default (pycocotools) backend, faster and with less memory.
# Not part of any metric id, since it does not change results.
_BACKEND = "faster_coco_eval"

_MAP50_TORCHMETRIC_PARAMS = {
    "box_format": "xyxy",
    "iou_type": "bbox",
    "iou_thresholds": [0.5],
    "rec_thresholds": _COCO_REC_THRESHOLDS,
    "max_detection_thresholds": _COCO_MAX_DETECTIONS,
    "class_metrics": False,
}

_MC_MAP50_TORCHMETRIC_PARAMS = {
    **_MAP50_TORCHMETRIC_PARAMS,
    "class_metrics": True,
}


def map50_torch_metric_factory() -> od.Metric:
    """Create box mAP@50 (mAP at IoU 0.5), returned under `map_50`.

    Uses COCO's 101-point recall grid and at most 100 detections per image, so
    `map_50` is COCO's mAP@50, except that every ground-truth box counts as an
    object (COCO ignores detections in crowd regions; see
    :func:`coco_map_torch_metric_factory`). Earlier CheckMAITE versions used an
    11-point grid, so its numbers and metric id differ from runs made with them.

    Returns
    -------
    od.Metric
        A MAITE-compliant object detection metric.
    """
    _tm_map50 = MeanAveragePrecision(**_MAP50_TORCHMETRIC_PARAMS, backend=_BACKEND)
    return TorchODMetric(_tm_map50, return_key="map_50", metric_id=f"mAP_50_{id_hash(**_MAP50_TORCHMETRIC_PARAMS)}")


def multiclass_map50_torch_metric_factory() -> od.Metric:
    """Create box mAP@50 overall (`map_50_classwise`) and for each class.

    Same parameters as :func:`map50_torch_metric_factory`: COCO's 101-point
    recall grid, so its numbers and metric id differ from runs made with
    earlier CheckMAITE versions, which used an 11-point grid.

    Returns
    -------
    od.Metric
        A MAITE-compliant object detection metric.
    """
    _class_map50 = MeanAveragePrecision(**_MC_MAP50_TORCHMETRIC_PARAMS, backend=_BACKEND)
    return TorchODMultiClassMap50(
        _class_map50,
        return_key="map_50_classwise",
        metric_id=f"mAP_50_classwise_{id_hash(**_MC_MAP50_TORCHMETRIC_PARAMS)}",
    )


#: The 12 numbers pycocotools' `COCOeval.summarize()` prints for boxes, in its
#: order, under torchmetrics' names.
COCO_MAP_KEYS: tuple[str, ...] = (
    "map",
    "map_50",
    "map_75",
    "map_small",
    "map_medium",
    "map_large",
    "mar_1",
    "mar_10",
    "mar_100",
    "mar_small",
    "mar_medium",
    "mar_large",
)

#: Most values any single array output may hold: the analytics store keeps at
#: most this many values per output.
MAX_OUTPUT_ELEMENTS = 10_000

# Area-range axis of torchmetrics' extended_summary arrays, in COCO's order.
_AREAS = ("all", "small", "medium", "large")

# Version of what compute() returns; part of the metric id, so a change to the
# outputs never reuses cached results computed with the old ones.
_OUTPUT_FORMAT = 1


def _masked_mean(values: np.ndarray) -> float:
    """Mean of the defined (> -1) values, or -1 if there are none, as pycocotools' `summarize()` does."""
    defined = values[values > -1]
    return float(defined.mean()) if defined.size else -1.0


def _iou_key(threshold: float) -> str:
    """`0.5` -> `"50"`, `0.75` -> `"75"`, `0.555` -> `"55.5"`: IoU as a percentage."""
    return f"{threshold * 100:g}"


def _check_map_settings(od_metric: MeanAveragePrecision) -> None:
    """Raise if `od_metric` is not set up the way `TorchODMapMetric.compute()` reads it.

    `compute()` reads the per-class `precision`/`recall` arrays, which only
    `extended_summary=True` returns and whose class axis `average="micro"`
    collapses; `update()` passes xyxy pixel boxes and no masks.
    """
    # torchmetrics stores iou_type as a tuple, e.g. ("bbox",).
    iou_type = od_metric.iou_type
    iou_types = (iou_type,) if isinstance(iou_type, str) else tuple(iou_type)
    actual = {
        "extended_summary": od_metric.extended_summary,
        "average": od_metric.average,
        "box_format": od_metric.box_format,
        "iou_type": iou_types,
    }
    required = {"extended_summary": True, "average": "macro", "box_format": "xyxy", "iou_type": ("bbox",)}
    wrong = [f"{key}={actual[key]!r} (needs {value!r})" for key, value in required.items() if actual[key] != value]
    if wrong:
        raise ValueError(f"TorchODMapMetric needs a MeanAveragePrecision with {', '.join(wrong)}.")


class TorchODMapMetric(TorchODMetric):
    """Box mAP/mAR computed as pycocotools' `COCOeval` computes it, with small array outputs.

    Wraps a torchmetrics `MeanAveragePrecision` with `extended_summary=True`
    and computes every output from its precision and recall arrays (IoU
    threshold x recall point x class x object size x max detections), exactly
    as pycocotools' `summarize()` averages them. The raw arrays, about a
    million values each with COCO's settings, are never returned.

    `compute()` returns, with `M` the largest max-detections value:

    Scalars (`float`, or `None` where undefined)
        `map` (all IoU thresholds), `map_50` and `map_75` when 0.5 and 0.75
        are among the thresholds, `map_small`, `map_medium`, `map_large`,
        `mar_<m>` for each max-detections value `m`, `mar_small`,
        `mar_medium` and `mar_large`. AP and AR use `M` detections per
        image unless the name says otherwise.
    `iou_thresholds` and `ap_by_iou`
        The IoU thresholds and the AP at each one.
    `classes`, `ap_per_class` and `ar_per_class`
        The class labels that appear in the predictions or targets, and AP (over
        all IoU thresholds) and AR for each one; `-1` for a class with no
        ground truth.
    `recall_thresholds` and `pr_curve_iou<t>`
        The recall grid and, for each chosen IoU threshold `t` (as a
        percentage, such as `pr_curve_iou50`), the precision at each recall
        point, averaged over classes; `-1` where no class is defined.

    Arrays are 1-D `numpy.ndarray` values (`float64`, `int64` for
    `classes`). Each holds at most :data:`MAX_OUTPUT_ELEMENTS` values for up to
    that many classes.

    COCO marks some ground-truth boxes as crowd regions (detections inside them
    are neither true nor false positives) and sizes objects by their segmentation
    area rather than their box. If a datum's metadata has `"iscrowd"` (0/1 per
    ground-truth box) and/or `"area"` (positive, per ground-truth box), in
    the same order as `target.boxes`, they are used. Otherwise every box is
    non-crowd and its area is the box area. An area of 0 is rejected, because
    torchmetrics would replace it with the box area where pycocotools counts it
    as small. Results then differ from published
    COCO numbers wherever the dataset has crowd regions or masks smaller than
    their boxes. Object sizes are COCO's: small < 32² ≤ medium < 96² ≤ large.

    CheckMAITE's COCO loader
    (:func:`~checkmaite.core.object_detection.dataset_loaders.load_coco_detection_dataset`)
    does not supply them yet: until a DataMAITE release adds them to its datum
    metadata, COCO data loaded with it is scored without crowd regions and with
    box areas. To match published COCO numbers now, add `"iscrowd"` and
    `"area"` from the annotation file to each datum's metadata yourself.

    A scalar that is undefined for the evaluation, such as `map_small` when no
    ground-truth box is small, is `None` (pycocotools prints -1).
    `compute()` raises :class:`MetricInputDataError` if `map` itself is
    undefined, which happens when there is no ground truth or every
    ground-truth box is a crowd region.

    Parameters
    ----------
    od_metric : MeanAveragePrecision
        The torchmetrics metric, with `extended_summary=True`, `average="macro"`,
        `box_format="xyxy"` and `iou_type="bbox"`.
    pr_curve_iou_thresholds : Sequence[float]
        The IoU thresholds to return a PR curve for; each must be one of the
        metric's IoU thresholds.
    metric_id : str
        Identifier for the metric.

    Raises
    ------
    ValueError
        If `od_metric` has any other setting for those four, or a PR curve
        threshold is not one of its IoU thresholds.
    """

    def __init__(
        self,
        od_metric: MeanAveragePrecision,
        *,
        pr_curve_iou_thresholds: Sequence[float],
        metric_id: str,
    ) -> None:
        _check_map_settings(od_metric)
        super().__init__(od_metric=od_metric, return_key="map", metric_id=metric_id)
        iou_thresholds = [float(t) for t in cast(Sequence[float], od_metric.iou_thresholds)]
        self._iou_thresholds = np.asarray(iou_thresholds, dtype=np.float64)
        self._rec_thresholds = np.asarray(cast(Sequence[float], od_metric.rec_thresholds), dtype=np.float64)
        self._max_detections = [int(m) for m in cast(Sequence[int], od_metric.max_detection_thresholds)]
        self._curve_indices: dict[str, int] = {}
        for threshold in pr_curve_iou_thresholds:
            index = self._iou_index(threshold)
            if index is None:
                raise ValueError(
                    f"PR curve IoU threshold {threshold} is not among the IoU thresholds {iou_thresholds}."
                )
            key = f"pr_curve_iou{_iou_key(iou_thresholds[index])}"
            if index in self._curve_indices.values():
                raise ValueError(f"PR curve IoU threshold {threshold} is given more than once.")
            if key in self._curve_indices:
                # The key rounds the threshold (as a percentage) to 6 significant figures.
                other = iou_thresholds[self._curve_indices[key]]
                raise ValueError(
                    f"PR curve IoU thresholds {other} and {iou_thresholds[index]} would both be returned as {key!r}; "
                    "choose thresholds that differ within 6 significant figures."
                )
            self._curve_indices[key] = index

    def _why_no_ground_truth(self) -> str:
        """Why no ground truth was scored: none was added, or all of it is crowd regions."""
        # `map` is defined whenever any non-crowd ground-truth box was added.
        crowd_flags = [target["iscrowd"] for _, _, target in self._pending]
        if any(flags.numel() for flags in crowd_flags):
            return (
                "every ground-truth box is a crowd region (metadata 'iscrowd' is 1), and crowd regions are "
                "not scored as objects."
            )
        return "no ground-truth boxes were added."

    def _iou_index(self, threshold: float) -> int | None:
        matches = np.flatnonzero(np.isclose(self._iou_thresholds, threshold, rtol=0, atol=1e-9))
        return int(matches[0]) if matches.size else None

    @staticmethod
    def _per_box(metadata: Mapping[str, Any], key: str, num_boxes: int, datum_index: int) -> np.ndarray | None:
        if key not in metadata:
            return None
        raw = metadata[key]
        try:
            values = np.asarray(raw)
        except (TypeError, ValueError, RuntimeError) as error:
            raise MetricInputDataError(
                f"Datum {datum_index}: metadata {key!r} must be numeric, got {type(raw).__name__} "
                f"({type(error).__name__}: {error})."
            ) from error
        # Checked before converting: np.asarray(["1"], dtype=float) would accept numeric-looking strings.
        if values.dtype.kind not in "iuf":
            raise MetricInputDataError(
                f"Datum {datum_index}: metadata {key!r} must be numeric, got dtype {values.dtype}."
            )
        values = values.astype(np.float64)
        if values.ndim != 1 or values.shape[0] != num_boxes:
            raise MetricInputDataError(
                f"Datum {datum_index}: metadata {key!r} must hold one value per ground-truth box "
                f"({num_boxes}), got shape {values.shape}."
            )
        if not np.isfinite(values).all() or (values < 0).any():
            raise MetricInputDataError(f"Datum {datum_index}: metadata {key!r} must be finite and non-negative.")
        return values

    def update(
        self,
        preds: Sequence[od.ObjectDetectionTarget],
        targets: Sequence[od.ObjectDetectionTarget],
        metadatas: Sequence[od.DatumMetadataType] = [],
    ) -> None:
        """Add predictions and targets, with crowd flags and areas when the metadata has them.

        Parameters
        ----------
        preds : Sequence[od.ObjectDetectionTarget]
            Predicted boxes (xyxy, pixels), scores and labels per datum.
        targets : Sequence[od.ObjectDetectionTarget]
            Ground-truth boxes (xyxy, pixels) and labels per datum.
        metadatas : Sequence[od.DatumMetadataType]
            Datum metadata, aligned with `targets`; may be empty.

        Raises
        ------
        MetricInputDataError
            For any input the base class rejects (see :meth:`TorchODMetric.update`),
            if `metadatas` is not empty and not aligned with `targets`, or if an
            `iscrowd`/`area` entry is malformed.
        """
        preds_tm, targets_tm = _validated_batch(preds, targets, metadatas)
        for i, target in enumerate(targets_tm):
            # CPU first: MPS (Apple Silicon) tensors cannot be float64. The area
            # computed from these boxes is CPU like the iscrowd default below.
            boxes = target["boxes"].cpu().to(torch.float64)
            num_boxes = boxes.shape[0]
            metadata: Mapping[str, Any] = metadatas[i] if metadatas else {}
            iscrowd = self._per_box(metadata, "iscrowd", num_boxes, i)
            if iscrowd is not None and not np.isin(iscrowd, (0, 1)).all():
                raise MetricInputDataError(f"Datum {i}: metadata 'iscrowd' values must be 0 or 1.")
            area = self._per_box(metadata, "area", num_boxes, i)
            # torchmetrics uses a given area only if it is > 0 and otherwise
            # substitutes the box area, where pycocotools would bucket the
            # given value as-is (0 is "small"). Reject rather than let the
            # size buckets silently disagree.
            if area is not None and (area <= 0).any():
                raise MetricInputDataError(
                    f"Datum {i}: metadata 'area' values must be positive; torchmetrics would replace an area of "
                    "0 with the box area, so object-size results would differ from pycocotools'."
                )
            # A missing area becomes the box area: torchmetrics' own fallback
            # (its default area is 0, which it replaces with the box area), made
            # explicit here rather than relied on. A missing iscrowd is 0.
            target["iscrowd"] = (
                torch.zeros(num_boxes, dtype=torch.int64) if iscrowd is None else torch.as_tensor(iscrowd).long()
            )
            target["area"] = (
                (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) if area is None else torch.as_tensor(area)
            )
        self._add(preds_tm, targets_tm, metadatas)

    def compute(self) -> dict[str, Any]:
        """Compute the outputs listed in the class docstring over everything added since the last reset.

        Returns
        -------
        dict[str, Any]
            Scalars (`float` or `None`) and 1-D `numpy.ndarray` outputs.

        Raises
        ------
        MetricInputDataError
            If no datums were added since the last reset, or `map` is
            undefined (no ground truth was added, or all of it is crowd regions).
        """
        # Checked up front: with no datums, torchmetrics' results have no
        # "precision" or "recall" key at all.
        if not self._pending:
            raise MetricInputDataError("compute() called before any datums were added via update().")
        raw = self._computed()
        # precision: (IoU threshold, recall point, class, area, max detections);
        # recall: (IoU threshold, class, area, max detections). -1 marks a class
        # with no ground truth in that area range.
        precision = np.asarray(raw["precision"], dtype=np.float64)
        recall = np.asarray(raw["recall"], dtype=np.float64)
        classes = np.atleast_1d(np.asarray(raw["classes"])).astype(np.int64)
        last = len(self._max_detections) - 1

        def ap(area: str, iou_index: int | None = None) -> float:
            p = precision if iou_index is None else precision[iou_index : iou_index + 1]
            return _masked_mean(p[:, :, :, _AREAS.index(area), last])

        def ar(area: str, max_index: int = last) -> float:
            return _masked_mean(recall[:, :, _AREAS.index(area), max_index])

        scalars = {"map": ap("all")}
        for threshold, key in ((0.5, "map_50"), (0.75, "map_75")):
            if (index := self._iou_index(threshold)) is not None:
                scalars[key] = ap("all", index)
        scalars |= {f"map_{area}": ap(area) for area in _AREAS[1:]}
        scalars |= {f"mar_{m}": ar("all", i) for i, m in enumerate(self._max_detections)}
        scalars |= {f"mar_{area}": ar(area) for area in _AREAS[1:]}
        if scalars["map"] < 0:
            raise MetricInputDataError(f"'map' is undefined for this evaluation: {self._why_no_ground_truth()}")

        all_area = _AREAS.index("all")
        arrays: dict[str, np.ndarray] = {
            "iou_thresholds": self._iou_thresholds.copy(),
            "ap_by_iou": np.array([ap("all", t) for t in range(len(self._iou_thresholds))]),
            "classes": classes,
            "ap_per_class": np.array([_masked_mean(precision[:, :, k, all_area, last]) for k in range(len(classes))]),
            "ar_per_class": np.array([_masked_mean(recall[:, k, all_area, last]) for k in range(len(classes))]),
            "recall_thresholds": self._rec_thresholds.copy(),
        }
        for key, t in self._curve_indices.items():
            by_class = precision[t, :, :, all_area, last]  # (recall point, class)
            arrays[key] = np.array([_masked_mean(row) for row in by_class])
        # pycocotools reports an undefined average as -1; any real AP or AR is in [0, 1].
        defined = {key: (value if value >= 0 and math.isfinite(value) else None) for key, value in scalars.items()}
        return defined | arrays


def _torchmetrics_map(
    *, iou_thresholds: list[float], rec_thresholds: list[float], max_detection_thresholds: list[int]
) -> MeanAveragePrecision:
    return MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox",
        iou_thresholds=iou_thresholds,
        rec_thresholds=rec_thresholds,
        max_detection_thresholds=max_detection_thresholds,
        class_metrics=False,  # per-class values come from the extended_summary arrays
        extended_summary=True,
        backend=_BACKEND,
    )


def coco_map_torch_metric_factory() -> TorchODMapMetric:
    """Create box mAP/mAR computed the way the COCO benchmark computes it.

    Returns the 12 numbers of pycocotools' `COCOeval.summarize()`
    (:data:`COCO_MAP_KEYS`):

    - `map` (mAP@[.5:.95]), `map_50` and `map_75`;
    - `map_small`, `map_medium` and `map_large`;
    - `mar_1`, `mar_10` and `mar_100` (AR given at most 1, 10 or 100
      detections per image);
    - `mar_small`, `mar_medium` and `mar_large`;

    and the arrays described in :class:`TorchODMapMetric`: AP at each IoU
    threshold, AP and AR per class, and PR curves at IoU 0.5 and 0.75.

    Parameters are COCO's: IoU thresholds 0.50:0.05:0.95, a 101-point recall
    grid and at most 1/10/100 detections per image. Results equal pycocotools'
    on the same inputs. Boxes are xyxy in pixels.

    Crowd regions and segmentation areas are used only when the datum metadata
    carries `"iscrowd"` and `"area"` (see :class:`TorchODMapMetric`). CheckMAITE's
    COCO loader, `load_coco_detection_dataset`, does not supply them yet (that
    needs a newer DataMAITE release), so COCO data loaded with it is scored
    without crowd regions and with box areas, and can differ from published
    COCO numbers. Until then, add them to the datum metadata yourself.

    Returns
    -------
    TorchODMapMetric
        A MAITE-compliant object detection metric.
    """
    return _map_metric(
        iou_thresholds=_COCO_IOU_THRESHOLDS,
        recall_points=_COCO_RECALL_POINTS,
        max_detection_thresholds=_COCO_MAX_DETECTIONS,
        pr_curve_iou_thresholds=(0.5, 0.75),
        id_prefix="coco_map",
    )


def map_torch_metric_factory(
    iou_thresholds: Sequence[float] = tuple(_COCO_IOU_THRESHOLDS),
    recall_points: int = _COCO_RECALL_POINTS,
    max_detection_thresholds: Sequence[int] = tuple(_COCO_MAX_DETECTIONS),
    pr_curve_iou_thresholds: Sequence[float] | None = None,
) -> TorchODMapMetric:
    """Create box mAP/mAR with the IoU thresholds, recall grid and max detections you choose.

    Computed as pycocotools' `COCOeval` computes it with the same parameters;
    see :class:`TorchODMapMetric` for the outputs and for crowd regions and
    object areas taken from datum metadata. For example, a project that only
    cares about IoU 0.75 passes `iou_thresholds=(0.75,)`. The defaults are
    COCO's; :func:`coco_map_torch_metric_factory` fixes them. Every argument
    is part of the metric id.

    Parameters
    ----------
    iou_thresholds : Sequence[float]
        IoU thresholds, strictly increasing, each in (0, 1]. `map` averages
        over all of them. Default: COCO's 0.50, 0.55, ..., 0.95.
    recall_points : int
        Number of evenly spaced recall points from 0 to 1 at which precision is
        interpolated, from 2 to :data:`MAX_OUTPUT_ELEMENTS`. Default: COCO's 101.
        (VOC2007 used 11.)
    max_detection_thresholds : Sequence[int]
        Exactly three strictly increasing positive limits on detections per
        image, as torchmetrics requires. AP and per-size AR use the largest;
        `mar_<m>` is reported for each. Default: COCO's 1, 10, 100.
    pr_curve_iou_thresholds : Sequence[float] | None
        IoU thresholds to return a PR curve for, each one of `iou_thresholds`
        and none repeated. Each curve is named after its threshold as a
        percentage to 6 significant figures (`pr_curve_iou50`), so these must
        differ within that precision. Their order does not matter. Default:
        every IoU threshold.

    Returns
    -------
    TorchODMapMetric
        A MAITE-compliant object detection metric.

    Raises
    ------
    ValueError
        If an argument is outside the ranges above.
    """
    ious = [float(t) for t in iou_thresholds]
    if not ious or not all(0.0 < t <= 1.0 for t in ious) or any(b <= a for a, b in pairwise(ious)):
        raise ValueError(f"iou_thresholds must be non-empty, strictly increasing and in (0, 1], got {ious}.")
    if len(ious) > MAX_OUTPUT_ELEMENTS:
        raise ValueError(f"At most {MAX_OUTPUT_ELEMENTS} IoU thresholds are supported, got {len(ious)}.")
    if isinstance(recall_points, bool) or not isinstance(recall_points, int):
        raise ValueError(f"recall_points must be an int, got {recall_points!r}.")
    if not 2 <= recall_points <= MAX_OUTPUT_ELEMENTS:
        raise ValueError(f"recall_points must be from 2 to {MAX_OUTPUT_ELEMENTS}, got {recall_points}.")
    max_dets = list(max_detection_thresholds)
    if (
        len(max_dets) != 3
        or not all(isinstance(m, int) and not isinstance(m, bool) and m > 0 for m in max_dets)
        or any(b <= a for a, b in pairwise(max_dets))
    ):
        raise ValueError(f"max_detection_thresholds must be three strictly increasing positive ints, got {max_dets}.")
    return _map_metric(
        iou_thresholds=ious,
        recall_points=recall_points,
        max_detection_thresholds=max_dets,
        pr_curve_iou_thresholds=ious
        if pr_curve_iou_thresholds is None
        else [float(t) for t in pr_curve_iou_thresholds],
        id_prefix="map",
    )


def _matching_iou(threshold: float, iou_thresholds: Sequence[float]) -> float:
    """The IoU threshold `threshold` matches (as `TorchODMapMetric` matches them), or `threshold` if none."""
    return next((t for t in iou_thresholds if math.isclose(t, threshold, rel_tol=0, abs_tol=1e-9)), threshold)


def _map_metric(
    *,
    iou_thresholds: list[float],
    recall_points: int,
    max_detection_thresholds: list[int],
    pr_curve_iou_thresholds: Sequence[float],
    id_prefix: str,
) -> TorchODMapMetric:
    params = {
        "iou_thresholds": iou_thresholds,
        "rec_thresholds": _evenly_spaced(0.0, 1.0, recall_points),
        "max_detection_thresholds": max_detection_thresholds,
    }
    # Canonical before hashing, so equivalent arguments give one metric id: each
    # threshold as the IoU threshold it matches, in increasing order. Repeats are
    # kept for TorchODMapMetric to reject.
    curves = sorted(_matching_iou(t, iou_thresholds) for t in pr_curve_iou_thresholds)
    return TorchODMapMetric(
        _torchmetrics_map(**params),
        pr_curve_iou_thresholds=curves,
        metric_id=f"{id_prefix}_{id_hash(**params, pr_curve_iou_thresholds=curves, output_format=_OUTPUT_FORMAT)}",
    )
