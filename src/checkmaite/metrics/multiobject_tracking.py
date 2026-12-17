"""Metrics for multi-object tracking (MOT) evaluation.

CLEAR-MOT (MOTA/MOTP) and identity (IDF1) metrics are the community-standard
evaluation figures for multi-object tracking, and what the program's FMV
evaluation path (datamaite MOT datasets, tracking-by-detection models) is
measured with (#723). They are computed here with `motmetrics
<https://github.com/cheind/py-motmetrics>`_.

HOTA (Higher Order Tracking Accuracy) and its detection (DetA) and association
(AssA) components are the headline figures of current tracking benchmarks.
They are computed by a port of TrackEval's HOTA metric
(`TrackEval <https://github.com/JonathonLuiten/TrackEval>`_, MIT licence), the
reference implementation by the metric's authors; see :func:`hota_metrics_factory`.
The ported code is kept apart, with TrackEval's licence notice, in
:mod:`checkmaite.metrics._trackeval_hota`.

Scope: this is **generic class-agnostic CLEAR-MOT evaluation**, not a
reimplementation of the MOTChallenge devkit. Every loaded ground-truth box is
an ordinary target: labels take no part in matching, distractor classes are not
filtered out, and predictions overlapping ignored regions are not suppressed.
Numbers from a real MOTChallenge benchmark root will therefore differ from
published leaderboard figures. Devkit-faithful evaluation — class filtering plus
ignored-region handling — is tracked in checkmaite#742.
"""

import math
import numbers
from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import Any

import motmetrics as mm
import numpy as np
from maite.protocols import MetricMetadata
from maite.protocols import multiobject_tracking as mot

from checkmaite.core._utils import id_hash
from checkmaite.metrics._trackeval_hota import HOTA_IOU_THRESHOLDS, Frame, combine_sequences, eval_sequence

__all__: list[str] = [
    "DEFAULT_HOTA_IOU_THRESHOLDS",
    "DEFAULT_MOT_METRIC_NAMES",
    "HotaTrackingMetric",
    "MetricInputDataError",
    "MotMetricsTrackingMetric",
    "clear_mot_metrics_factory",
    "hota_metrics_factory",
]


class MetricInputDataError(Exception):
    pass


#: Metrics computed by default: MOTA and IDF1 are the headline CLEAR-MOT and
#: identity figures; MOTP and identity switches are their standard companions.
DEFAULT_MOT_METRIC_NAMES: tuple[str, ...] = ("mota", "motp", "idf1", "num_switches")

#: The smallest IoU threshold accepted. Both matchers compare IoU to the threshold
#: with a tolerance of about 1e-12 (CLEAR-MOT) or machine epsilon (HOTA), so a
#: threshold at or below that tolerance would match boxes that do not overlap at all.
MIN_IOU_THRESHOLD = 1e-6


def _frame_arrays(
    frame: mot.SingleFrameObjectTrackingTarget,
    *,
    batch_name: str,
    datum_index: int,
    frame_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate one frame target and return its ``(boxes_xyxy, track_ids)`` arrays."""
    where = f"{batch_name}[{datum_index}].frame_tracks[{frame_index}]"
    boxes = _boxes_array(frame.boxes, where=where)
    track_ids = _track_ids_array(frame.track_ids, expected_length=boxes.shape[0], where=where)
    return boxes, track_ids


def _boxes_array(raw: Any, *, where: str) -> np.ndarray:
    """Validate one frame's boxes and return them as ``(N, 4)`` float64 xyxy.

    The shape is validated as given, never reshaped into agreement: a bare
    ``(8,)`` or a ``(2, 8)`` array would otherwise be reinterpreted as four
    detections, and a ``(0, 5)`` array would be normalized into a valid empty
    frame while telling us the producer disagrees about what a box is. An empty
    1-D array is the one accepted exception: ``[]`` is how a frame with no
    detections arrives.
    """
    boxes = _numeric_array(raw, where=where, field="boxes")
    if boxes.ndim == 1 and boxes.shape[0] == 0:
        return np.empty((0, 4))
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise MetricInputDataError(
            f"Invalid {where}.boxes shape: got {tuple(boxes.shape)}, expected (N_DETECTIONS, 4)."
        )

    boxes = boxes.astype(np.float64)
    if not np.isfinite(boxes).all():
        raise MetricInputDataError(f"Invalid {where}.boxes: contains non-finite values (NaN or infinity).")
    # An inverted box has negative width or height, which makes every IoU with it
    # NaN; motmetrics then silently treats the detection as unmatchable, so the
    # run reports plausible numbers computed from fewer boxes than were supplied.
    if (boxes[:, 2] < boxes[:, 0]).any() or (boxes[:, 3] < boxes[:, 1]).any():
        raise MetricInputDataError(
            f"Invalid {where}.boxes: expected xyxy corners with x1 >= x0 and y1 >= y0, got inverted boxes."
        )
    return boxes


def _numeric_array(raw: Any, *, where: str, field: str) -> np.ndarray:
    """Convert one frame field to a numeric array, reporting every failure in the same terms.

    ``np.asarray`` raises a bare ``ValueError`` for ragged or non-numeric input
    and torch raises ``RuntimeError`` for a tensor that still requires grad;
    those all describe one user-facing problem. String and object dtypes are
    rejected rather than coerced, because ``np.asarray([["0", "0", "1", "1"]],
    dtype=float)`` succeeds — numeric-looking strings would otherwise be
    accepted as boxes.
    """
    try:
        array = np.asarray(raw)
    except (TypeError, ValueError, RuntimeError) as error:
        raise MetricInputDataError(
            f"Invalid {where}.{field}: expected a numeric array, got {type(raw).__name__} "
            f"({type(error).__name__}: {error})."
        ) from error
    if array.dtype == np.bool_ or not np.issubdtype(array.dtype, np.number):
        raise MetricInputDataError(f"Invalid {where}.{field}: expected a numeric array, got dtype {array.dtype}.")
    return array


def _track_ids_array(raw: Any, *, expected_length: int, where: str) -> np.ndarray:
    """Validate one frame's track ids and return them as int64.

    Track ids are identities, not measurements, so an id is either representable
    exactly or rejected. Integer arrays stay integers: routing them through
    ``float64`` collapses ``2**53 + 1`` onto ``2**53`` and merges two distinct
    tracks. Floating-point input is accepted only when every value is a whole
    number its own dtype holds exactly — ``1.9`` is rejected rather than
    truncated to track ``1``, and ``float32`` cannot tell ``16777217`` from
    ``16777216``.
    """
    track_ids = _exact_integer_ids(raw, where=where)
    if track_ids.shape != (expected_length,):
        raise MetricInputDataError(
            f"Invalid {where}.track_ids shape: got {tuple(track_ids.shape)}, "
            f"expected ({expected_length},) to match boxes."
        )
    # A track holds at most one box per frame, so a repeated id is either a
    # labelling error or two ids that aliased onto one value in a narrow float
    # dtype. Unassigned predictions (-1) are exempt: a frame may hold many.
    identities = track_ids[track_ids >= 0]
    if np.unique(identities).size != identities.size:
        raise MetricInputDataError(
            f"Invalid {where}.track_ids: the same identity appears more than once in one frame "
            f"({track_ids.tolist()})."
        )
    return track_ids


def _exact_integer_ids(raw: Any, *, where: str) -> np.ndarray:
    """Return ``raw`` as exact int64 ids, or raise :class:`MetricInputDataError`."""
    try:
        ids = np.asarray(raw)
    except (TypeError, ValueError, RuntimeError) as error:
        raise MetricInputDataError(
            f"Invalid {where}.track_ids: expected integer ids, got {type(raw).__name__} "
            f"({type(error).__name__}: {error})."
        ) from error

    if ids.size == 0:
        return np.empty((0,), dtype=np.int64)
    if ids.dtype == np.bool_:
        raise MetricInputDataError(f"Invalid {where}.track_ids: expected integer ids, got dtype {ids.dtype}.")
    if ids.dtype == object:
        return _object_dtype_ids(ids, where=where)
    if np.issubdtype(ids.dtype, np.signedinteger):
        return ids.astype(np.int64)
    if np.issubdtype(ids.dtype, np.unsignedinteger):
        return _within_int64([int(value) for value in ids.reshape(-1).tolist()], shape=ids.shape, where=where)
    if np.issubdtype(ids.dtype, np.floating):
        return _float_dtype_ids(ids, where=where)
    raise MetricInputDataError(f"Invalid {where}.track_ids: expected integer ids, got dtype {ids.dtype}.")


def _object_dtype_ids(ids: np.ndarray, *, where: str) -> np.ndarray:
    """Convert object-dtype ids, where a Python int wider than int64 also lands.

    Integrality and range are checked on the objects themselves so the error says
    which of the two is actually wrong.
    """
    values = ids.reshape(-1).tolist()
    if not all(isinstance(value, numbers.Integral) for value in values):
        raise MetricInputDataError(f"Invalid {where}.track_ids: expected integer ids, got {values}.")
    return _within_int64([int(value) for value in values], shape=ids.shape, where=where)


def _float_dtype_ids(ids: np.ndarray, *, where: str) -> np.ndarray:
    """Convert floating-point ids, accepting only whole numbers the dtype holds exactly."""
    if not np.isfinite(ids).all():
        raise MetricInputDataError(f"Invalid {where}.track_ids: contains non-finite values (NaN or infinity).")
    if not (ids == np.rint(ids)).all():
        raise MetricInputDataError(f"Invalid {where}.track_ids: expected integer-valued ids, got {ids.tolist()}.")
    # Largest integer this float dtype represents exactly: at and beyond it,
    # adjacent ids alias onto one value (float16 at 2**11, float32 at 2**24,
    # float64 at 2**53), so a merge may already have happened before we saw them.
    exact_limit = 2.0 ** (np.finfo(ids.dtype).nmant + 1)
    if np.abs(ids).max() >= exact_limit:
        raise MetricInputDataError(
            f"Invalid {where}.track_ids: {ids.dtype} ids at or beyond {int(exact_limit)} are not represented "
            f"exactly, so distinct tracks may already have merged; pass integer ids."
        )
    return ids.astype(np.int64)


def _within_int64(values: list[int], *, shape: tuple[int, ...], where: str) -> np.ndarray:
    """Convert already-integral ids to int64, rejecting anything the type cannot hold."""
    if max(values) > np.iinfo(np.int64).max:
        raise MetricInputDataError(f"Invalid {where}.track_ids: ids exceed the int64 range ({np.iinfo(np.int64).max}).")
    if min(values) < np.iinfo(np.int64).min:
        raise MetricInputDataError(
            f"Invalid {where}.track_ids: ids are below the int64 range ({np.iinfo(np.int64).min})."
        )
    return np.asarray(values, dtype=np.int64).reshape(shape)


def _xyxy_to_xywh(boxes: np.ndarray) -> np.ndarray:
    """Convert ``(x0, y0, x1, y1)`` MAITE boxes to the ``(x, y, w, h)`` motmetrics expects."""
    converted = boxes.copy()
    converted[:, 2] = boxes[:, 2] - boxes[:, 0]
    converted[:, 3] = boxes[:, 3] - boxes[:, 1]
    return converted


def _iou_distance_matrix(gt_boxes: np.ndarray, hyp_boxes: np.ndarray, *, max_distance: float) -> np.ndarray:
    """Return ``motmetrics.distances.iou_matrix`` for float64 ``(x, y, w, h)`` boxes.

    motmetrics 1.4.0, its latest release, converts its inputs with ``np.asfarray``,
    which NumPy 2 removed, and CheckMAITE resolves NumPy 2 on Python 3.13. Inputs
    here are already float64, so this keeps the rest of ``iou_matrix`` unchanged:
    IoU distance (1 - IoU), with pairs beyond ``max_distance`` set to NaN
    (do not pair), and an empty matrix when either side has no boxes.
    """
    if gt_boxes.size == 0 or hyp_boxes.size == 0:
        return np.empty((0, 0))
    distances = 1 - mm.distances.boxiou(gt_boxes[:, None], hyp_boxes[None, :])
    return np.where(distances > max_distance, np.nan, distances)


#: One frame after validation: ground-truth boxes and ids, then the confirmed
#: predicted boxes and ids. Boxes are float64 xyxy ``(N, 4)``, ids int64 ``(N,)``.
_Frame = Frame


class _PerVideoTrackingMetric(mot.Metric):
    """Input handling shared by the MOT metrics: one result per video, keyed by video id.

    ``update()`` validates every frame of a video, drops unconfirmed
    predictions (``track_id == -1``), rejects any other negative prediction id,
    and hands each video to :meth:`_add_video`, which subclasses implement.
    Every video in a batch is checked before any is added, so a rejected batch
    leaves the metric as it was.
    """

    metadata: MetricMetadata

    def __init__(self, *, metric_id: str) -> None:
        self.metadata = MetricMetadata(id=metric_id)
        self._video_ids: set[str] = set()

    def _add_video(self, video_id: str, frames: list[_Frame]) -> None:
        raise NotImplementedError

    def _clear(self) -> None:
        raise NotImplementedError

    def reset(self) -> None:
        self._video_ids = set()
        self._clear()

    def update(
        self,
        preds: Sequence[mot.TargetType],
        targets: Sequence[mot.TargetType],
        metadatas: Sequence[mot.DatumMetadataType] = [],
    ) -> None:
        """Add a batch of whole videos.

        Raises
        ------
        MetricInputDataError
            If the batch breaks the input contract: batches of different
            lengths, datum metadata without an ``id``, a video id repeated in the
            batch or already accumulated, or a malformed frame. The whole batch
            is checked first, so nothing from a rejected batch is counted.
        """
        if len(preds) != len(targets):
            raise MetricInputDataError(
                f"Prediction and target batches differ in length: {len(preds)} != {len(targets)}."
            )
        video_ids = self._batch_video_ids(len(preds), metadatas)
        videos = [
            self._video_frames(pred, target, datum_index=datum_index)
            for datum_index, (pred, target) in enumerate(zip(preds, targets, strict=True))
        ]
        for video_id, frames in zip(video_ids, videos, strict=True):
            self._add_video(video_id, frames)
            self._video_ids.add(video_id)

    def _batch_video_ids(self, batch_size: int, metadatas: Sequence[mot.DatumMetadataType]) -> list[str]:
        """The key of each video in the batch, checked against the batch and the videos already accumulated."""
        # CheckMAITE's evaluation always passes datum metadata, so videos are keyed
        # by their metadata id and a repeated id is rejected. Only a direct
        # update() call without metadata keys videos by arrival order.
        if not metadatas:
            return [f"__anonymous_video_{len(self._video_ids) + i}" for i in range(batch_size)]
        if len(metadatas) != batch_size:
            raise MetricInputDataError(
                f"Metadata batch length {len(metadatas)} does not match batch length {batch_size}; "
                "MOT accumulation is keyed by the datum-metadata video id when metadata is provided."
            )
        video_ids: list[str] = []
        for datum_index, metadata in enumerate(metadatas):
            try:
                video_id = str(metadata["id"])
            except (KeyError, TypeError) as error:
                raise MetricInputDataError(
                    f"metadatas[{datum_index}] has no 'id'; MOT accumulation is keyed by the datum-metadata video id."
                ) from error
            if video_id in self._video_ids:
                raise MetricInputDataError(
                    f"Video id {video_id!r} was already accumulated; each MOT datum must be one whole video."
                )
            if video_id in video_ids:
                raise MetricInputDataError(
                    f"Video id {video_id!r} appears more than once in this batch; each MOT datum must be one "
                    "whole video."
                )
            video_ids.append(video_id)
        return video_ids

    @staticmethod
    def _video_frames(pred: mot.TargetType, target: mot.TargetType, *, datum_index: int) -> list[_Frame]:
        """Validate one video's frames and drop its unconfirmed predictions."""
        pred_frames = list(pred.frame_tracks)
        target_frames = list(target.frame_tracks)
        if len(pred_frames) != len(target_frames):
            raise MetricInputDataError(
                f"preds[{datum_index}] has {len(pred_frames)} frame targets but targets[{datum_index}] "
                f"has {len(target_frames)}; frames cannot be aligned for evaluation."
            )

        frames: list[_Frame] = []
        for frame_index, (pred_frame, target_frame) in enumerate(zip(pred_frames, target_frames, strict=True)):
            hyp_boxes, hyp_ids = _frame_arrays(
                pred_frame, batch_name="preds", datum_index=datum_index, frame_index=frame_index
            )
            gt_boxes, gt_ids = _frame_arrays(
                target_frame, batch_name="targets", datum_index=datum_index, frame_index=frame_index
            )
            if (gt_ids < 0).any():
                raise MetricInputDataError(
                    f"targets[{datum_index}].frame_tracks[{frame_index}] contains negative track_ids; "
                    "ground truth for tracking evaluation must assign every detection to a track."
                )
            # -1 is MAITE's only marker for an unconfirmed detection. Any other
            # negative id is invalid; dropping it like -1 would silently remove
            # false positives and raise the scores.
            if (hyp_ids < -1).any():
                invalid = np.unique(hyp_ids[hyp_ids < -1])[:5].tolist()
                raise MetricInputDataError(
                    f"preds[{datum_index}].frame_tracks[{frame_index}] contains track_ids below -1 "
                    f"(e.g. {invalid}); -1 marks an unconfirmed detection and every other "
                    "predicted track_id must be non-negative."
                )
            # Unconfirmed predictions carry no identity to evaluate.
            confirmed = hyp_ids >= 0
            frames.append((gt_boxes, gt_ids, hyp_boxes[confirmed], hyp_ids[confirmed]))
        return frames


class MotMetricsTrackingMetric(_PerVideoTrackingMetric):
    """A MAITE-compliant wrapper for multi-object-tracking metrics from the motmetrics package.

    Each MAITE MOT datum is one video: predictions and targets are
    per-video sequences of per-frame ``boxes``/``labels``/``scores``/``track_ids``
    frame targets. ``update()`` accumulates one ``motmetrics`` accumulator per
    video (keyed by datum-metadata ``id``); ``compute()`` reports metrics over
    all accumulated videos combined (motmetrics ``OVERALL``).

    Predictions and ground truth are associated per frame by IoU, with pairs
    below ``iou_threshold`` ineligible. Association is **class-agnostic**:
    ``labels`` do not participate in matching, mirroring the class-agnostic
    association of tracking-by-detection models such as ByteTrack. Predicted
    detections with ``track_id == -1`` (returned but not assigned to any track)
    are excluded: identity metrics are only defined for identity-bearing
    predictions. Any other negative prediction id raises
    :class:`MetricInputDataError`.

    Because matching is class-agnostic, every ground-truth box counts as a
    target regardless of its class, and nothing is treated as a distractor or
    an ignored region. This is generic CLEAR-MOT evaluation rather than the
    MOTChallenge devkit protocol, which filters classes and suppresses
    predictions inside ignored regions (checkmaite#742); benchmark-comparable
    numbers need that filtering.

    Note that motmetrics ``motp`` is the mean IoU *distance* (1 - IoU) over
    matches — lower is better — not the MOTChallenge-percentage variant.

    A value that is undefined for the evaluation, such as ``motp`` when nothing
    matched, is reported as ``None`` rather than NaN or infinity. ``compute()``
    raises :class:`MetricInputDataError` if ``return_key`` itself is undefined,
    such as ``mota`` when there are no ground-truth objects.

    Parameters
    ----------
    iou_threshold : float
        Minimum IoU for a prediction/ground-truth pair to be matchable,
        by default 0.5 (the customary tracking-evaluation threshold). Must be
        in [:data:`MIN_IOU_THRESHOLD`, 1].
    metric_names : Sequence[str]
        motmetrics metric names to compute, by default
        :data:`DEFAULT_MOT_METRIC_NAMES`.
    return_key : str
        The result that must be defined, by default ``"mota"``: ``compute()``
        raises if it is not. Must be in ``metric_names``. MAITE Evaluation
        highlights a result only if ``MaiteEvaluationConfig.metric_keys`` names
        it, for example ``{metric.metadata["id"]: "mota"}``.
    metric_id : str
        The ID for the metric metadata.
    """

    def __init__(
        self,
        *,
        iou_threshold: float = 0.5,
        metric_names: Sequence[str] = DEFAULT_MOT_METRIC_NAMES,
        return_key: str = "mota",
        metric_id: str,
    ) -> None:
        if not MIN_IOU_THRESHOLD <= iou_threshold <= 1.0:
            raise ValueError(f"iou_threshold must be in [{MIN_IOU_THRESHOLD}, 1], got {iou_threshold}.")
        if return_key not in metric_names:
            raise ValueError(f"return_key {return_key!r} is not among metric_names {tuple(metric_names)}.")
        super().__init__(metric_id=metric_id)
        self._iou_threshold = iou_threshold
        self._metric_names = tuple(metric_names)
        self.return_key: str = return_key
        self._accumulators: dict[str, mm.MOTAccumulator] = {}

    def _add_video(self, video_id: str, frames: list[_Frame]) -> None:
        accumulator = mm.MOTAccumulator(auto_id=False)
        for frame_index, (gt_boxes, gt_ids, hyp_boxes, hyp_ids) in enumerate(frames):
            distances = _iou_distance_matrix(
                _xyxy_to_xywh(gt_boxes),
                _xyxy_to_xywh(hyp_boxes),
                # A maximum IoU *distance* (1 - IoU), as motmetrics' max_iou.
                max_distance=1.0 - self._iou_threshold + 1e-12,
            )
            accumulator.update(gt_ids.tolist(), hyp_ids.tolist(), distances, frameid=frame_index)
        self._accumulators[video_id] = accumulator

    def compute(self) -> Mapping[str, Any]:
        if not self._accumulators:
            raise MetricInputDataError("compute() called before any videos were accumulated via update().")
        metrics_host = mm.metrics.create()
        summary = metrics_host.compute_many(
            list(self._accumulators.values()),
            names=list(self._accumulators.keys()),
            metrics=list(dict.fromkeys([*self._metric_names, "num_detections"])),
            generate_overall=True,
        )
        # generate_overall appends the OVERALL row last; select by position so a
        # video whose id is "OVERALL" cannot shadow it.
        per_video, overall = summary.iloc[:-1], summary.iloc[-1]
        results = {name: float(overall[name]) for name in self._metric_names}
        if "motp" in results:
            # motmetrics combines MOTP as sum(motp * num_detections) over videos, so a
            # video without matches (motp NaN, num_detections 0) makes the overall
            # NaN. Weight only the videos that have matches.
            matched = per_video[per_video["num_detections"] > 0]
            num_detections = float(matched["num_detections"].sum())
            results["motp"] = (
                float((matched["motp"] * matched["num_detections"]).sum()) / num_detections
                if num_detections
                else float("nan")
            )
        # A score that is a ratio with a zero denominator is undefined (motmetrics
        # reports NaN or infinity). CheckMAITE reports undefined values as None,
        # which JSON caches and run files keep, and refuses an undefined headline.
        undefined = {name for name, value in results.items() if not math.isfinite(value)}
        if self.return_key in undefined:
            raise MetricInputDataError(
                f"{self.return_key!r} is undefined for this evaluation (not a finite number); "
                "for example, MOTA is undefined when the dataset has no ground-truth objects."
            )
        return {name: None if name in undefined else value for name, value in results.items()}

    def _clear(self) -> None:
        self._accumulators = {}


def clear_mot_metrics_factory(
    iou_threshold: float = 0.5,
    metric_names: Sequence[str] = DEFAULT_MOT_METRIC_NAMES,
) -> MotMetricsTrackingMetric:
    """Create the standard class-agnostic CLEAR-MOT metric (MOTA overall).

    Parameters
    ----------
    iou_threshold : float
        Minimum IoU for a prediction/ground-truth match, by default 0.5. Must be
        in [:data:`MIN_IOU_THRESHOLD`, 1].
    metric_names : Sequence[str]
        motmetrics metric names to compute, by default
        :data:`DEFAULT_MOT_METRIC_NAMES`.

    Returns
    -------
    A metric whose ``compute()`` reports the requested metrics over all
    accumulated videos, with ``mota`` as the overall figure. Matching is
    class-agnostic with no distractor or ignored-region handling, so this is
    not MOTChallenge-devkit-equivalent (checkmaite#742).
    """
    return MotMetricsTrackingMetric(
        iou_threshold=iou_threshold,
        metric_names=metric_names,
        metric_id=f"motmetrics_clear_{id_hash(iou_threshold=iou_threshold, metric_names=tuple(metric_names))}",
    )


#: HOTA's IoU thresholds (the paper's alpha values): 0.05, 0.10, ..., 0.95, as
#: TrackEval computes them.
DEFAULT_HOTA_IOU_THRESHOLDS: tuple[float, ...] = HOTA_IOU_THRESHOLDS

#: Bumped when HOTA outputs change, so metric ids (and cached results) change too.
_HOTA_OUTPUT_FORMAT = 1


class HotaTrackingMetric(_PerVideoTrackingMetric):
    """HOTA (Higher Order Tracking Accuracy) over all accumulated videos.

    A port of TrackEval's HOTA metric (Luiten et al., IJCV 2021), the reference
    implementation used by MOTChallenge, KITTI and other benchmarks. Results
    match TrackEval's to floating-point rounding (checked in
    ``tests/test_core/test_multiobject_tracking/test_metrics_hota.py``). Inputs are handled exactly as by
    :class:`MotMetricsTrackingMetric`: one MAITE datum is one video, keyed by its
    datum-metadata ``id``; boxes are xyxy; predictions with ``track_id == -1``
    are left out and other negative prediction ids are rejected; matching is
    class-agnostic.

    HOTA evaluates detection, association and localization together. At each
    IoU threshold alpha, ground-truth and predicted boxes are matched per frame,
    preferring pairs whose identities agree over the whole video, and:

    - DetA = TP / (TP + FN + FP), how well objects are detected;
    - AssA = the mean, over TPs, of how much of the ground-truth track and the
      predicted track the matched pair share, how well identities are kept;
    - HOTA = sqrt(DetA * AssA).

    Each scalar is the mean over the IoU thresholds. MOTA and IDF1 weight
    detection and association very differently, so HOTA ranks trackers
    differently from both.

    ``compute()`` returns:

    Scalars (``float``)
        ``hota``, ``deta``, ``assa`` and ``loca`` (mean IoU of matched boxes);
        ``detre`` and ``detpr`` (detection recall and precision); ``assre`` and
        ``asspr`` (association recall and precision); ``hota_0`` and
        ``loca_0``, HOTA and LocA at the lowest IoU threshold (TrackEval's
        ``HOTA(0)`` and ``LocA(0)``).
    ``iou_thresholds``, ``hota_by_iou``, ``deta_by_iou``, ``assa_by_iou`` and ``loca_by_iou``
        The IoU thresholds, and HOTA, DetA, AssA and LocA at each one, as 1-D
        ``float64`` arrays.

    TrackEval conventions are kept so numbers are comparable: at a threshold
    with no matches AssA, AssRe and AssPr are 0 and LocA is 1, and these enter
    the means. If the dataset has no ground truth and there are no predictions,
    every value is undefined and ``compute()`` raises
    :class:`MetricInputDataError`.

    Matching is class-agnostic, and nothing is treated as a distractor or an
    ignored region, so this is not the MOTChallenge devkit protocol and the
    numbers will differ from leaderboard figures on MOTChallenge data
    (checkmaite#742).

    Parameters
    ----------
    iou_thresholds : Sequence[float]
        The IoU thresholds (HOTA's alpha values), by default
        :data:`DEFAULT_HOTA_IOU_THRESHOLDS`.
    metric_id : str
        The ID for the metric metadata.
    """

    def __init__(self, *, iou_thresholds: Sequence[float] = DEFAULT_HOTA_IOU_THRESHOLDS, metric_id: str) -> None:
        thresholds = _check_hota_thresholds(iou_thresholds)
        super().__init__(metric_id=metric_id)
        self._thresholds = np.asarray(thresholds, dtype=np.float64)
        self.return_key: str = "hota"
        self._videos: dict[str, dict[str, np.ndarray]] = {}

    def _add_video(self, video_id: str, frames: list[_Frame]) -> None:
        self._videos[video_id] = eval_sequence(frames, self._thresholds)

    def _clear(self) -> None:
        self._videos = {}

    def compute(self) -> Mapping[str, Any]:
        if not self._videos:
            raise MetricInputDataError("compute() called before any videos were accumulated via update().")
        result = combine_sequences(self._videos.values())
        if not np.any(result["tp"] + result["fn"] + result["fp"]):
            raise MetricInputDataError(
                "'hota' is undefined for this evaluation: there is no ground truth and no confirmed prediction."
            )
        hota, det_a, ass_a, loc_a = result["hota"], result["det_a"], result["ass_a"], result["loc_a"]
        det_re, det_pr, ass_re, ass_pr = result["det_re"], result["det_pr"], result["ass_re"], result["ass_pr"]
        return {
            "hota": float(hota.mean()),
            "deta": float(det_a.mean()),
            "assa": float(ass_a.mean()),
            "loca": float(loc_a.mean()),
            "detre": float(det_re.mean()),
            "detpr": float(det_pr.mean()),
            "assre": float(ass_re.mean()),
            "asspr": float(ass_pr.mean()),
            "hota_0": float(hota[0]),
            "loca_0": float(loc_a[0]),
            "iou_thresholds": self._thresholds.copy(),
            "hota_by_iou": hota,
            "deta_by_iou": det_a,
            "assa_by_iou": ass_a,
            "loca_by_iou": loc_a,
        }


def _check_hota_thresholds(iou_thresholds: Sequence[float]) -> list[float]:
    thresholds = [float(t) for t in iou_thresholds]
    if (
        not thresholds
        or not all(MIN_IOU_THRESHOLD <= t <= 1.0 for t in thresholds)
        or any(b <= a for a, b in pairwise(thresholds))
    ):
        raise ValueError(
            f"iou_thresholds must be non-empty, strictly increasing and in [{MIN_IOU_THRESHOLD}, 1], got {thresholds}."
        )
    return thresholds


def hota_metrics_factory(iou_thresholds: Sequence[float] = DEFAULT_HOTA_IOU_THRESHOLDS) -> HotaTrackingMetric:
    """Create the class-agnostic HOTA metric, with DetA, AssA and LocA (HOTA overall).

    HOTA balances detection (DetA) and identity association (AssA) and is the
    headline metric of current tracking benchmarks. Results match TrackEval's.
    See :class:`HotaTrackingMetric` for the outputs and conventions.

    Inputs: one MAITE datum per video, with ``frame_tracks`` holding per-frame
    ``boxes`` (``(N, 4)`` xyxy, finite, x1 >= x0 and y1 >= y0) and integer
    ``track_ids`` (``(N,)``, one per box, unique within a frame). Predicted
    ``track_ids`` of ``-1`` are left out; ground-truth ids must be
    non-negative. Predictions and targets must have the same number of frames.
    Malformed input raises :class:`MetricInputDataError`.

    Parameters
    ----------
    iou_thresholds : Sequence[float]
        The IoU thresholds (HOTA's alpha values) to average over: non-empty,
        strictly increasing and in [:data:`MIN_IOU_THRESHOLD`, 1]. By default 0.05, 0.10, ..., 0.95,
        as in the HOTA paper and TrackEval; published HOTA figures use these.

    Returns
    -------
    A metric whose ``compute()`` reports ``hota`` and its components over all
    accumulated videos. Matching is class-agnostic with no distractor or
    ignored-region handling, so this is not MOTChallenge-devkit-equivalent
    (checkmaite#742).

    Raises
    ------
    ValueError
        If ``iou_thresholds`` is outside the ranges above.
    """
    thresholds = _check_hota_thresholds(iou_thresholds)
    return HotaTrackingMetric(
        iou_thresholds=thresholds,
        metric_id=f"hota_{id_hash(iou_thresholds=thresholds, output_format=_HOTA_OUTPUT_FORMAT)}",
    )
