"""HOTA computation ported from TrackEval.

Everything in this module is a port of `TrackEval <https://github.com/JonathonLuiten/TrackEval>`_
1.3.0, the reference implementation of HOTA by the metric's authors (Luiten et
al., IJCV 2021). Each function names the TrackEval function it was ported from.
The matching and arithmetic are kept so results agree with TrackEval to
floating-point rounding;
``tests/test_core/test_multiobject_tracking/test_metrics_hota.py`` checks this
against TrackEval itself.

Input validation, MAITE handling and the public metric live in
:mod:`checkmaite.metrics.multiobject_tracking`, which imports from here.

TrackEval is distributed under the MIT License:

    Copyright (c) 2020 Jonathon Luiten

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""

from collections.abc import Iterable, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

#: HOTA's IoU thresholds (the paper's alpha values): 0.05, 0.10, ..., 0.95.
#: From TrackEval ``HOTA.__init__`` (``trackeval/metrics/hota.py``).
HOTA_IOU_THRESHOLDS: tuple[float, ...] = tuple(np.arange(0.05, 0.99, 0.05).tolist())

_EPS = np.finfo(float).eps

#: One frame: ground-truth boxes and ids, then predicted boxes and ids. Boxes
#: are float64 xyxy ``(N, 4)``, ids int64 ``(N,)``.
Frame = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def box_iou(gt_boxes: np.ndarray, hyp_boxes: np.ndarray) -> np.ndarray:
    """IoU between xyxy boxes, 0 for empty boxes.

    Ported from TrackEval ``_BaseDataset._calculate_box_ious``
    (``trackeval/datasets/_base_dataset.py``), its ``x0y0x1y1`` IoU branch.
    """
    low = np.maximum(gt_boxes[:, None, :2], hyp_boxes[None, :, :2])
    high = np.minimum(gt_boxes[:, None, 2:], hyp_boxes[None, :, 2:])
    intersection = np.prod(np.maximum(high - low, 0), axis=2)
    gt_area = np.prod(gt_boxes[:, 2:] - gt_boxes[:, :2], axis=1)
    hyp_area = np.prod(hyp_boxes[:, 2:] - hyp_boxes[:, :2], axis=1)
    union = gt_area[:, None] + hyp_area[None, :] - intersection
    intersection[gt_area <= _EPS, :] = 0
    intersection[:, hyp_area <= _EPS] = 0
    intersection[union <= _EPS] = 0
    union[union <= _EPS] = 1
    return intersection / union


def eval_sequence(frames: Sequence[Frame], thresholds: np.ndarray) -> dict[str, np.ndarray]:
    """One video's HOTA counts and association sums at each IoU threshold.

    Ported from TrackEval ``HOTA.eval_sequence`` (``trackeval/metrics/hota.py``).
    Returns ``tp``, ``fn`` and ``fp`` and the TP-weighted sums ``ass_a``,
    ``ass_re``, ``ass_pr`` and ``loc_a``, each with one value per threshold, so
    videos combine by summing (:func:`combine_sequences`).

    Differences in structure, not in results: ids are relabelled to 0..n-1 here
    (TrackEval does it in its dataset preprocessing); the alignment between ids
    and the matched id pairs are kept only for pairs that share a frame, rather
    than in dense ``(n_gt_ids, n_hyp_ids)`` matrices, so memory grows with the
    boxes per frame, not with the square of the number of ids; and the
    association scores are returned as TP-weighted sums,
    not divided by TP.
    """
    n_alpha = len(thresholds)
    out = {key: np.zeros(n_alpha) for key in ("tp", "fn", "fp", "ass_a", "ass_re", "ass_pr", "loc_a")}
    n_gt = sum(len(gt_ids) for _, gt_ids, _, _ in frames)
    n_hyp = sum(len(hyp_ids) for _, _, _, hyp_ids in frames)
    if n_gt == 0 or n_hyp == 0:
        out["fn"][:] = n_gt
        out["fp"][:] = n_hyp
        return out

    # Relabel ids to 0..n-1 within the video.
    gt_labels, gt_index = np.unique(np.concatenate([f[1] for f in frames]), return_inverse=True)
    hyp_labels, hyp_index = np.unique(np.concatenate([f[3] for f in frames]), return_inverse=True)
    gt_offsets = np.cumsum([0] + [len(f[1]) for f in frames])
    hyp_offsets = np.cumsum([0] + [len(f[3]) for f in frames])
    per_frame = [
        (
            gt_index[gt_offsets[t] : gt_offsets[t + 1]],
            hyp_index[hyp_offsets[t] : hyp_offsets[t + 1]],
            box_iou(gt_boxes, hyp_boxes),
        )
        for t, (gt_boxes, _, hyp_boxes, _) in enumerate(frames)
    ]

    # Id pairs are flat indices gt * n_hyp_ids + hyp throughout, stored only for
    # pairs that share a frame: a dense (n_gt_ids, n_hyp_ids) matrix, as in
    # TrackEval, grows with the square of the number of ids (3.2 GB at 20,000 a
    # side), however few objects any one frame holds.
    n_hyp_ids = len(hyp_labels)
    gt_count = np.bincount(gt_index, minlength=len(gt_labels)).astype(float)
    hyp_count = np.bincount(hyp_index, minlength=len(hyp_labels)).astype(float)

    # Global alignment between ids: soft co-occurrence over the whole video.
    # Ids are unique within a frame, so each frame adds to each pair at most once,
    # and bincount sums every pair's terms in frame order, as TrackEval's += does.
    frame_pairs, frame_terms = [], []
    for gt_ids, hyp_ids, similarity in per_frame:
        denominator = similarity.sum(0)[None, :] + similarity.sum(1)[:, None] - similarity
        normalized = np.zeros_like(similarity)
        mask = denominator > _EPS
        normalized[mask] = similarity[mask] / denominator[mask]
        frame_pairs.append((gt_ids[:, None] * n_hyp_ids + hyp_ids[None, :]).ravel())
        frame_terms.append(normalized.ravel())
    pair_keys, pair_index = np.unique(np.concatenate(frame_pairs), return_inverse=True)
    potential = np.bincount(pair_index, weights=np.concatenate(frame_terms), minlength=len(pair_keys))
    alignment = potential / (gt_count[pair_keys // n_hyp_ids] + hyp_count[pair_keys % n_hyp_ids] - potential)

    # Per frame, match by alignment-weighted similarity. Matched id pairs are kept
    # per threshold and counted at the end.
    matched_pairs: list[list[np.ndarray]] = [[] for _ in range(n_alpha)]
    for gt_ids, hyp_ids, similarity in per_frame:
        if len(gt_ids) == 0 or len(hyp_ids) == 0:
            out["fn"] += len(gt_ids)
            out["fp"] += len(hyp_ids)
            continue
        frame_alignment = alignment[np.searchsorted(pair_keys, gt_ids[:, None] * n_hyp_ids + hyp_ids[None, :])]
        rows, cols = linear_sum_assignment(-(frame_alignment * similarity))
        matched_similarity = similarity[rows, cols]
        for a, alpha in enumerate(thresholds):
            keep = matched_similarity >= alpha - _EPS
            n_matched = int(keep.sum())
            out["tp"][a] += n_matched
            out["fn"][a] += len(gt_ids) - n_matched
            out["fp"][a] += len(hyp_ids) - n_matched
            if n_matched:
                out["loc_a"][a] += matched_similarity[keep].sum()
                matched_pairs[a].append(gt_ids[rows[keep]] * n_hyp_ids + hyp_ids[cols[keep]])

    for a in range(n_alpha):
        if not matched_pairs[a]:
            continue
        pairs, matches = np.unique(np.concatenate(matched_pairs[a]), return_counts=True)
        matches = matches.astype(float)
        pair_gt, pair_hyp = gt_count[pairs // n_hyp_ids], hyp_count[pairs % n_hyp_ids]
        # Sums over TPs; TrackEval divides by max(1, TP) per video and multiplies back when combining.
        out["ass_a"][a] = np.sum(matches * matches / np.maximum(1, pair_gt + pair_hyp - matches))
        out["ass_re"][a] = np.sum(matches * matches / np.maximum(1, pair_gt))
        out["ass_pr"][a] = np.sum(matches * matches / np.maximum(1, pair_hyp))
    return out


def combine_sequences(videos: Iterable[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Combine :func:`eval_sequence` results over videos into HOTA and its parts.

    Ported from TrackEval ``HOTA.combine_sequences`` (TP-weighted averages) and
    ``HOTA._compute_final_fields`` (the derived fields), in
    ``trackeval/metrics/hota.py``. Returns, per threshold, the summed ``tp``,
    ``fn`` and ``fp`` and ``hota``, ``det_a``, ``det_re``, ``det_pr``,
    ``ass_a``, ``ass_re``, ``ass_pr`` and ``loc_a``.
    """
    videos = list(videos)
    total = {key: np.sum([video[key] for video in videos], axis=0) for key in videos[0]}
    tp, fn, fp = total["tp"], total["fn"], total["fp"]
    ass_a = total["ass_a"] / np.maximum(1.0, tp)
    det_a = tp / np.maximum(1, tp + fn + fp)
    return {
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "hota": np.sqrt(det_a * ass_a),
        "det_a": det_a,
        "det_re": tp / np.maximum(1, tp + fn),
        "det_pr": tp / np.maximum(1, tp + fp),
        "ass_a": ass_a,
        "ass_re": total["ass_re"] / np.maximum(1.0, tp),
        "ass_pr": total["ass_pr"] / np.maximum(1.0, tp),
        "loc_a": np.maximum(1e-10, total["loc_a"]) / np.maximum(1e-10, tp),
    }
