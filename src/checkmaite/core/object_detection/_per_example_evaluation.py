"""Per-example results of object-detection MAITE Evaluation: one row per image and one per box.

See :mod:`checkmaite.core._common.per_example_evaluation` for what every task shares.
"""

import math
from collections.abc import Sequence
from typing import Any, Literal, cast, get_args

import maite.protocols.object_detection as od
import numpy as np
import polars as pl
from maite.protocols import ArrayLike

from checkmaite.core._common.per_example_evaluation import (
    EvaluationPerExampleRecord,
    PerExampleMetric,
    _MalformedDatumError,
)
from checkmaite.core._utils import as_numpy
from checkmaite.core.analytics_store._schema import PerExampleRecord

# Outcome of a box in ``maite_evaluation_od_per_box``; see :class:`MaiteEvaluationODPerBoxRecord`.
# Cached results store outcomes and box kinds as their positions in these Literals, so reordering or
# removing a value requires bumping ODPerExampleMetric.schema_version.
ODOutcome = Literal["tp", "fp_duplicate", "fp_class", "fp_localization", "fp_background", "fn"]
# Whether a row of ``maite_evaluation_od_per_box`` is a detection or a ground-truth box.
BoxKind = Literal["prediction", "ground_truth"]


class MaiteEvaluationODPerDatumRecord(EvaluationPerExampleRecord, table_name="maite_evaluation_od_per_datum"):
    """One row per image of an object-detection MAITE Evaluation run.

    Counts are at the ``score_threshold`` and ``iou_threshold`` recorded on the
    row: ``n_pred`` detections scored at least ``score_threshold``, of which
    ``tp`` matched a ground-truth box of the same class with IoU at least
    ``iou_threshold`` and ``fp`` did not; ``fn`` ground-truth boxes were not
    matched. For other thresholds, aggregate ``maite_evaluation_od_per_box``.
    """

    score_threshold: float
    iou_threshold: float
    n_gt: int
    n_pred: int
    tp: int
    fp: int
    fn: int
    mean_tp_iou: float | None


class MaiteEvaluationODPerBoxRecord(EvaluationPerExampleRecord, table_name="maite_evaluation_od_per_box"):
    """One row per predicted and per ground-truth box of an object-detection MAITE Evaluation run.

    Detections are matched to ground truth per image in descending score
    order, each to the unmatched ground-truth box of the same class with the
    highest IoU, if that IoU is at least ``iou_threshold``. Because matching
    goes in score order, a detection's ``outcome`` does not depend on any score
    threshold, and a ground-truth box is detected at score threshold ``t``
    exactly when its ``score`` (that of its matched detection) is at least
    ``t``.

    ``kind`` is ``"prediction"`` or ``"ground_truth"``; ``box_index`` is the
    box's position in the image's predictions or ground truth. Boxes are
    ``x0, y0, x1, y1`` in pixels. ``outcome`` is:

    - ``tp``: a detection matched to a ground-truth box, or a ground-truth box
      that was matched.
    - ``fp_duplicate``: a detection overlapping (IoU at least
      ``iou_threshold``) a same-class ground-truth box already matched by a
      higher-scored detection.
    - ``fp_class``: a detection overlapping a ground-truth box of another class.
    - ``fp_localization``: a detection overlapping a same-class ground-truth
      box with IoU of at least 0.1 but below ``iou_threshold``.
    - ``fp_background``: any other detection.
    - ``fn``: a ground-truth box no detection matched.

    ``outcome_box_index`` is the ``box_index`` of the other box that decided
    the row's ``outcome``, and ``iou`` their IoU:

    - for ``tp``, the matched box: on a detection row the ground-truth box,
      and on a ground-truth row the detection;
    - for ``fp_duplicate``, ``fp_class`` and ``fp_localization``, the
      ground-truth box that decided it, which the detection did not match;
    - null for ``fp_background`` and ``fn``.

    So only on ``tp`` rows does it name a matched box.

    ``score`` is the detection's confidence (the largest class score for
    per-class scores), whatever its sign, as scores may be logits; on
    ground-truth rows it is the score of the matched detection. ``min_score``
    is the run's ``per_example_min_score``, recorded on every row. It is null
    by default, when every detection is kept. If it is set, detections scored
    below it are left out, so questions at a score threshold are only
    answered in full at thresholds of at least ``min_score``.

    On equal IoU, a detection takes the ground-truth box that comes first in
    the image's ground truth (the lowest ``box_index``); pycocotools takes the
    last, so true-positive counts can differ from it when a detection overlaps
    two same-class ground-truth boxes equally.

    Crowd regions are not handled: MAITE object-detection targets have no
    ``iscrowd`` flag, so a COCO crowd box is an ordinary ground-truth box
    (an ``fn`` if unmatched) and a detection on a crowd that matches nothing
    else is a false positive. pycocotools mAP ignores both, so counts derived
    from this table can differ from it on datasets with crowd annotations.
    """

    iou_threshold: float
    min_score: float | None
    box_index: int
    kind: BoxKind
    label: int
    score: float | None
    x0: float
    y0: float
    x1: float
    y1: float
    iou: float | None
    outcome_box_index: int | None
    outcome: ODOutcome


_OD_OUTCOMES: tuple[str, ...] = get_args(ODOutcome)
_TP, _FP_DUPLICATE, _FP_CLASS, _FP_LOCALIZATION, _FP_BACKGROUND, _FN = range(len(_OD_OUTCOMES))
_BOX_KINDS: tuple[str, ...] = get_args(BoxKind)
# Minimum same-class IoU for a false positive to count as a localization error rather than background.
LOCALIZATION_IOU_THRESHOLD = 0.1


def _decode_codes(codes: Any, values: tuple[str, ...]) -> pl.Series:
    """Turn cached codes into the strings of ``values`` they index."""
    return pl.Series(np.asarray(codes)).replace_strict(dict(enumerate(values)), return_dtype=pl.String)


def box_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """IoU of every box in ``boxes_a`` with every box in ``boxes_b``, both ``(N, 4)`` ``xyxy``."""
    if not len(boxes_a) or not len(boxes_b):
        return np.zeros((len(boxes_a), len(boxes_b)))
    top_left = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    bottom_right = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    intersection = np.prod(np.clip(bottom_right - top_left, 0, None), axis=2)
    area_a = np.prod(np.clip(boxes_a[:, 2:] - boxes_a[:, :2], 0, None), axis=1)
    area_b = np.prod(np.clip(boxes_b[:, 2:] - boxes_b[:, :2], 0, None), axis=1)
    union = area_a[:, None] + area_b[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection, dtype=np.float64), where=union > 0)


# Most IoU values :func:`match_detections` holds at once. Detections are matched in score order, in
# blocks of rows of the IoU matrix, so a dense scene never allocates its whole ``(n_pred, n_gt)``
# matrix; a block is at least one row, ``n_gt`` values.
_IOU_BLOCK_SIZE = 1 << 16


def match_detections(
    pred_boxes: np.ndarray,
    pred_labels: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: np.ndarray,
    gt_labels: np.ndarray,
    iou_threshold: float,
) -> dict[str, np.ndarray]:
    """Match one image's detections to its ground truth.

    Returns, for detections, ``pred_outcome`` (codes into ``_OD_OUTCOMES``),
    ``pred_other`` (the deciding ground-truth index or -1) and ``pred_iou``
    (NaN when there is none), and for ground truth ``gt_match`` (the matched
    detection or -1) and ``gt_iou``. See :class:`MaiteEvaluationODPerBoxRecord`.

    On equal IoU a detection takes the ground-truth box with the lowest
    index. pycocotools takes the one with the highest index, so with two
    same-class ground-truth boxes overlapping a detection equally the two can
    match differently, and count different true positives.

    IoUs are computed for blocks of detections in score order, so memory is
    ``O(n_gt)`` per detection for dense scenes, not ``O(n_pred * n_gt)``.
    """
    n_pred, n_gt = len(pred_scores), len(gt_labels)
    gt_match = np.full(n_gt, -1, dtype=np.int64)
    gt_iou = np.full(n_gt, np.nan)
    pred_outcome = np.full(n_pred, _FP_BACKGROUND, dtype=np.int8)
    pred_other = np.full(n_pred, -1, dtype=np.int64)
    pred_iou = np.full(n_pred, np.nan)

    order = np.argsort(-pred_scores, kind="stable")
    block_size = max(1, _IOU_BLOCK_SIZE // max(n_gt, 1))
    for start in range(0, n_pred if n_gt else 0, block_size):
        block = order[start : start + block_size]
        ious = box_iou(pred_boxes[block], gt_boxes)
        same_class = pred_labels[block, None] == gt_labels[None, :]
        overlaps = ious >= iou_threshold
        for position, pred in enumerate(block.tolist()):
            row = ious[position]
            candidates = same_class[position] & overlaps[position] & (gt_match < 0)
            if candidates.any():
                gt = int(np.argmax(np.where(candidates, row, -1.0)))
                gt_match[gt] = pred
                gt_iou[gt] = row[gt]
                outcome = _TP
            elif (mask := same_class[position] & overlaps[position]).any():
                gt, outcome = int(np.argmax(np.where(mask, row, -1.0))), _FP_DUPLICATE
            elif (mask := overlaps[position]).any():
                gt, outcome = int(np.argmax(np.where(mask, row, -1.0))), _FP_CLASS
            elif (mask := same_class[position] & (row >= LOCALIZATION_IOU_THRESHOLD)).any():
                gt, outcome = int(np.argmax(np.where(mask, row, -1.0))), _FP_LOCALIZATION
            else:
                continue
            pred_outcome[pred] = outcome
            pred_other[pred] = gt
            pred_iou[pred] = row[gt]

    return {
        "pred_outcome": pred_outcome,
        "pred_other": pred_other,
        "pred_iou": pred_iou,
        "gt_match": gt_match,
        "gt_iou": gt_iou,
    }


def _datum_array(datum_index: int, value: ArrayLike, what: str) -> np.ndarray:
    """``value`` as a NumPy array; a NumPy masked array is malformed, as its mask would be ignored."""
    if isinstance(value, np.ma.MaskedArray):
        raise _MalformedDatumError(datum_index, f"the {what} are a NumPy masked array; masked values are not supported")
    return as_numpy(value)


def _detection_boxes(datum_index: int, value: ArrayLike, what: str) -> np.ndarray:
    boxes = _datum_array(datum_index, value, f"{what} boxes")
    if not boxes.size:
        return np.zeros((0, 4))
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise _MalformedDatumError(datum_index, f"the {what} boxes have shape {boxes.shape}; expected (n_boxes, 4)")
    boxes = boxes.astype(np.float64, copy=False)
    if not np.isfinite(boxes).all():
        raise _MalformedDatumError(datum_index, f"the {what} boxes have a NaN or infinite coordinate")
    return boxes


def _detection_labels(datum_index: int, value: ArrayLike, what: str, n_boxes: int) -> np.ndarray:
    labels = _datum_array(datum_index, value, f"{what} labels").reshape(-1)
    if len(labels) != n_boxes:
        raise _MalformedDatumError(datum_index, f"the {what} have {n_boxes} boxes but {len(labels)} labels")
    if labels.dtype.kind == "f":
        labels = labels.astype(np.float64, copy=False)
        whole = labels == np.floor(labels)  # False for NaN and, below, inf
        if not (whole & np.isfinite(labels)).all():
            raise _MalformedDatumError(datum_index, f"the {what} have a label that is not a whole number")
    elif labels.dtype.kind not in "iub":
        raise _MalformedDatumError(datum_index, f"the {what} have labels of type {labels.dtype}, not class indices")
    if n_boxes and labels.min() < 0:
        raise _MalformedDatumError(datum_index, f"the {what} have a negative label")
    # A larger label, such as a uint64 of all ones or a float of 1e30, would wrap or saturate in int64.
    # Every whole float64 below 2**63 converts to int64 exactly.
    if n_boxes and labels.dtype.kind in "uf" and labels.max() >= 2**63:
        raise _MalformedDatumError(datum_index, f"the {what} have a label of 2**63 or more, too large for int64")
    return labels.astype(np.int64, copy=False)


def _detection_scores(datum_index: int, value: ArrayLike, n_boxes: int) -> np.ndarray:
    """Each detection's confidence: its score, or its largest class score."""
    scores = _datum_array(datum_index, value, "prediction scores")
    # Checked before per-class scores are reduced, so that a -inf or NaN class score is not hidden by
    # a larger one.
    if scores.dtype.kind == "f" and not np.isfinite(scores).all():
        raise _MalformedDatumError(datum_index, "the predictions have a NaN or infinite score")
    if scores.ndim == 2 and len(scores) == n_boxes and (scores.shape[1] or not n_boxes):
        scores = scores.max(axis=1) if n_boxes else np.zeros(0)
    elif scores.ndim > 1 or scores.size != n_boxes:
        raise _MalformedDatumError(
            datum_index, f"the predictions have {n_boxes} boxes but scores of shape {scores.shape}"
        )
    scores = scores.reshape(-1).astype(np.float64, copy=False)
    if not np.isfinite(scores).all():
        raise _MalformedDatumError(datum_index, "the predictions have a NaN or infinite score")
    return scores


class ODPerExampleMetric(PerExampleMetric[od.TargetType]):
    """Per-image counts and per-box matches for object detection.

    Boxes must be ``(n_boxes, 4)`` with finite coordinates, with as many
    labels (whole, non-negative numbers below ``2**63``) and scores (finite;
    one per box, or one per box and class, every one finite) as boxes. NumPy
    masked arrays are not supported. Anything else stops collection; see
    :class:`PerExampleMetric`.

    ``iou_threshold`` must be in ``(0, 1]``, and every setting finite, with
    ``min_score``, if set, at most ``score_threshold``. A ``min_score`` of
    ``None`` keeps every detection, whatever its score. They are checked
    here, where they are used, as well as by the config, which does not check
    them again when one of its fields is changed after it is made.
    """

    task = "object_detection"
    records = (MaiteEvaluationODPerDatumRecord, MaiteEvaluationODPerBoxRecord)

    def __init__(self, *, iou_threshold: float, min_score: float | None, score_threshold: float) -> None:
        settings = {"iou_threshold": iou_threshold, "min_score": min_score, "score_threshold": score_threshold}
        # min_score alone may be None, for no floor: a JSON null in the settings, and so in the metric ID.
        floor = [] if min_score is None else [("min_score", min_score)]
        numbers = [("iou_threshold", iou_threshold), *floor, ("score_threshold", score_threshold)]
        not_finite = [name for name, value in numbers if not math.isfinite(value)]
        if not_finite:
            raise ValueError(f"{', '.join(not_finite)} must be finite, got {settings}.")
        if not 0 < iou_threshold <= 1:
            raise ValueError(f"iou_threshold must be in (0, 1], got {iou_threshold}.")
        if min_score is not None and min_score > score_threshold:
            # Detections below min_score are dropped before counting at score_threshold.
            raise ValueError(f"min_score ({min_score}) must not exceed score_threshold ({score_threshold}).")
        super().__init__(**settings)

    # Read from the settings, which name the metric, so the two cannot differ. __init__ checked that
    # every setting but min_score is a number.
    @property
    def iou_threshold(self) -> float:
        return float(cast(float, self._settings["iou_threshold"]))

    @property
    def min_score(self) -> float | None:
        """The score below which detections are left out, or ``None`` to keep every detection."""
        min_score = self._settings["min_score"]
        return None if min_score is None else float(min_score)

    @property
    def score_threshold(self) -> float:
        return float(cast(float, self._settings["score_threshold"]))

    @classmethod
    def decode_columns(cls, record_type: type[PerExampleRecord], columns: dict[str, Any]) -> dict[str, Any]:
        if record_type is not MaiteEvaluationODPerBoxRecord:
            return columns
        decoded = dict(columns)
        boxes = np.asarray(decoded.pop("boxes")).reshape(-1, 4)
        decoded.update({coordinate: boxes[:, position] for position, coordinate in enumerate(("x0", "y0", "x1", "y1"))})
        decoded["kind"] = _decode_codes(decoded["kind"], _BOX_KINDS)
        decoded["outcome"] = _decode_codes(decoded["outcome"], _OD_OUTCOMES)
        index = pl.Series("outcome_box_index", np.asarray(decoded["outcome_box_index"])).cast(pl.Int64)
        other = pl.col("outcome_box_index")
        decoded["outcome_box_index"] = index.to_frame().select(pl.when(other >= 0).then(other)).to_series()
        return decoded

    def _update_batch(
        self, indices: np.ndarray, predictions: Sequence[od.TargetType], targets: Sequence[od.TargetType]
    ) -> None:
        for datum_index, prediction, target in zip(indices.tolist(), predictions, targets, strict=True):
            try:
                self._update_datum(datum_index, prediction, target)
            except _MalformedDatumError:
                raise
            except Exception as error:
                raise _MalformedDatumError(datum_index, f"{type(error).__name__}: {error}") from error

    def _update_datum(self, datum_index: int, prediction: od.TargetType, target: od.TargetType) -> None:
        pred_boxes = _detection_boxes(datum_index, prediction.boxes, "prediction")
        pred_labels = _detection_labels(datum_index, prediction.labels, "predictions", len(pred_boxes))
        pred_scores = _detection_scores(datum_index, prediction.scores, len(pred_boxes))
        gt_boxes = _detection_boxes(datum_index, target.boxes, "ground-truth")
        gt_labels = _detection_labels(datum_index, target.labels, "ground truth", len(gt_boxes))

        min_score = self.min_score
        kept = np.arange(len(pred_scores)) if min_score is None else np.flatnonzero(pred_scores >= min_score)
        n_pred, n_gt = len(kept), len(gt_labels)
        if not n_pred and not n_gt:
            self._append_row(
                MaiteEvaluationODPerDatumRecord.table_name,
                datum_index=datum_index,
                n_gt=0,
                n_pred=0,
                tp=0,
                fp=0,
                fn=0,
                mean_tp_iou=math.nan,
            )
            return
        pred_boxes, pred_labels, pred_scores = pred_boxes[kept], pred_labels[kept], pred_scores[kept]
        match = match_detections(pred_boxes, pred_labels, pred_scores, gt_boxes, gt_labels, self.iou_threshold)

        gt_matched = match["gt_match"] >= 0
        gt_score = np.full(n_gt, np.nan)
        gt_score[gt_matched] = pred_scores[match["gt_match"][gt_matched]]
        # A ground-truth box's outcome box is the detection that matched it, by its index among all detections.
        gt_outcome_box_index = np.where(gt_matched, kept[np.maximum(match["gt_match"], 0)] if n_pred else -1, -1)
        # Numbers are cached at the precision they were matched with (int64, float64), so the stored
        # boxes and IoUs explain the outcomes; only the kind and outcome codes are narrow.
        self._append(
            MaiteEvaluationODPerBoxRecord.table_name,
            datum_index=np.full(n_pred + n_gt, datum_index, dtype=np.int64),
            box_index=np.concatenate([kept, np.arange(n_gt)]).astype(np.int64),
            kind=np.concatenate([np.zeros(n_pred, np.int8), np.ones(n_gt, np.int8)]),
            label=np.concatenate([pred_labels, gt_labels]),
            score=np.concatenate([pred_scores, gt_score]),
            boxes=np.concatenate([pred_boxes, gt_boxes]),
            iou=np.concatenate([match["pred_iou"], match["gt_iou"]]),
            outcome_box_index=np.concatenate([match["pred_other"], gt_outcome_box_index]).astype(np.int64),
            outcome=np.concatenate([match["pred_outcome"], np.where(gt_matched, _TP, _FN).astype(np.int8)]),
        )

        counted = pred_scores >= self.score_threshold
        tp = counted & (match["pred_outcome"] == _TP)
        n_tp, n_counted = int(tp.sum()), int(counted.sum())
        # One row of Python numbers per image, not one array per column and image.
        self._append_row(
            MaiteEvaluationODPerDatumRecord.table_name,
            datum_index=datum_index,
            n_gt=n_gt,
            n_pred=n_counted,
            tp=n_tp,
            fp=n_counted - n_tp,
            fn=n_gt - n_tp,
            mean_tp_iou=float(match["pred_iou"][tp].mean()) if n_tp else math.nan,
        )
