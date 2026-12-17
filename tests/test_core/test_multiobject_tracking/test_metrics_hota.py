"""HOTA factory: hand-computed cases, TrackEval golden values, input handling and evaluation.

The golden values were computed by TrackEval 1.3.0 (``trackeval.metrics.HOTA``,
combined over videos with ``combine_sequences``) on :func:`seeded_videos`. The
live comparison in :func:`test_matches_trackeval_live` reruns TrackEval when it
is installed; it is not a CheckMAITE dependency, so CI skips it.
"""

import math

import numpy as np
import pytest
from maite.protocols import DatasetMetadata

from checkmaite.core.multiobject_tracking import MaiteEvaluationConfig, MaiteEvaluationMetricError
from checkmaite.core.multiobject_tracking.maite_evaluation_capability import MaiteEvaluation
from checkmaite.core.multiobject_tracking.metrics import (
    DEFAULT_HOTA_IOU_THRESHOLDS,
    HotaTrackingMetric,
    MetricInputDataError,
    hota_metrics_factory,
)
from checkmaite.metrics.multiobject_tracking import MIN_IOU_THRESHOLD
from tests.test_core.test_multiobject_tracking.conftest import (
    DEFAULT_MOT_DATASET_TARGETS,
    DEFAULT_MOT_DATUM_METADATAS,
    DEFAULT_MOT_MODEL_PREDICTIONS,
    FakeMOTDataset,
    FakeMOTModel,
    FakeMOTTarget,
    frame_tracks,
)

SCALARS = ("hota", "deta", "assa", "loca", "detre", "detpr", "assre", "asspr", "hota_0", "loca_0")
CURVES = ("hota_by_iou", "deta_by_iou", "assa_by_iou", "loca_by_iou")

BOX = [0.0, 0.0, 10.0, 10.0]


def compute(preds, targets, metric=None) -> dict:
    metric = metric or hota_metrics_factory()
    metric.update(preds, targets, [{"id": f"video_{i}"} for i in range(len(preds))])
    return dict(metric.compute())


def seeded_videos(seed: int = 0, n_videos: int = 2, n_frames: int = 25, n_objects: int = 5):
    """Moving boxes with jitter, misses, an identity switch, a swap, false positives and -1 predictions."""
    rng = np.random.default_rng(seed)
    preds, targets = [], []
    for _ in range(n_videos):
        start = rng.integers(0, n_frames // 2, n_objects)
        life = rng.integers(n_frames // 3, n_frames, n_objects)
        pos = rng.uniform(0, 300, (n_objects, 2))
        vel = rng.normal(0, 4, (n_objects, 2))
        size = rng.uniform(20, 60, (n_objects, 2))
        pid = {o: 100 + o for o in range(n_objects)}
        gt_frames, pr_frames = [], []
        for f in range(n_frames):
            gb, gi, pb, pi = [], [], [], []
            for o in range(n_objects):
                if not start[o] <= f < start[o] + life[o]:
                    continue
                box = np.r_[pos[o] + vel[o] * f, pos[o] + vel[o] * f + size[o]]
                gb.append(box.tolist())
                gi.append(o + 1)
                if f == start[o] + life[o] // 2 and o % 2 == 0:
                    pid[o] = 500 + o
                if rng.random() < 0.1:
                    continue
                pb.append((box + rng.normal(0, 0.1, 4) * np.r_[size[o], size[o]]).tolist())
                pi.append(pid[o])
            if f == n_frames // 2 and len(pi) >= 2:
                pi[0], pi[1] = pi[1], pi[0]
            if rng.random() < 0.4:
                xy = rng.uniform(0, 300, 2)
                pb.append([*xy, *(xy + 30)])
                pi.append(900 + f // 4)
            if rng.random() < 0.3:
                xy = rng.uniform(0, 300, 2)
                pb.append([*xy, *(xy + 25)])
                pi.append(-1)
            gt_frames.append(frame_tracks(gb, gi))
            pr_frames.append(frame_tracks(pb, pi))
        preds.append(FakeMOTTarget(pr_frames))
        targets.append(FakeMOTTarget(gt_frames))
    return preds, targets


# TrackEval 1.3.0 on seeded_videos(); see the module docstring.
GOLDEN = {
    "hota": 0.47417765823908303,
    "deta": 0.5496004717335652,
    "assa": 0.41190508154380134,
    "loca": 0.7838790496991975,
    "detre": 0.6669285153181461,
    "detpr": 0.6293550778354337,
    "assre": 0.4342307998559125,
    "asspr": 0.7391521964415325,
    "hota_0": 0.6432746849450659,
    "loca_0": 0.7405578501981356,
}


def test_canned_scenario_hand_computed():
    """The shared two-video scenario: 7 TP, 1 FN, 1 FP; all matches have IoU 1.

    DetA = 7/9. AssA weights each TP by its id pair's overlap: video 0 has
    3 TPs at 1 and 2 at 1/3 (track 2 split over 102 and 103), video 1 has 2 TPs
    at 1, so AssA = (3 + 2/3 + 2) / 7 = 17/21 and HOTA = sqrt(7/9 * 17/21).
    Every IoU threshold gives the same values.
    """
    result = compute(DEFAULT_MOT_MODEL_PREDICTIONS, DEFAULT_MOT_DATASET_TARGETS)

    assert result["deta"] == pytest.approx(7 / 9)
    assert result["assa"] == pytest.approx(17 / 21)
    assert result["hota"] == pytest.approx(math.sqrt(17 / 27))
    assert result["detre"] == pytest.approx(7 / 8)
    assert result["detpr"] == pytest.approx(7 / 8)
    assert result["asspr"] == pytest.approx(1.0)
    assert result["loca"] == pytest.approx(1.0)
    assert result["hota_0"] == pytest.approx(result["hota"])
    np.testing.assert_allclose(result["hota_by_iou"], math.sqrt(17 / 27))


def test_identity_switch_halves_association():
    """One object, tracked perfectly but under two ids for 2 frames each: DetA 1, AssA 1/2."""
    targets = [FakeMOTTarget([frame_tracks([BOX], [1])] * 4)]
    preds = [FakeMOTTarget([frame_tracks([BOX], [7])] * 2 + [frame_tracks([BOX], [8])] * 2)]

    result = compute(preds, targets)

    assert result["deta"] == pytest.approx(1.0)
    assert result["assa"] == pytest.approx(0.5)
    assert result["hota"] == pytest.approx(math.sqrt(0.5))


def test_matching_prefers_pairs_whose_identities_agree():
    """HOTA matches by IoU weighted by how well the two ids align over the whole video.

    Tracks 7 and 8 follow objects 1 and 2 for four frames. In the fifth the
    objects overlap and each prediction sits exactly on the *other* object (IoU
    1), while overlapping its own object at IoU 2/3. Matching on IoU alone would
    swap the identities there; HOTA keeps them, so at threshold 0.5 every pair is
    consistent and AssA is 1 (it would be 5/9 with the swap).
    """
    gt1, gt2 = [0.0, 0.0, 10.0, 10.0], [50.0, 0.0, 60.0, 10.0]
    # The objects' boxes in the crossing frame overlap each other at IoU 80 / 120 = 2/3.
    crossing1, crossing2 = [0.0, 0.0, 10.0, 10.0], [2.0, 0.0, 12.0, 10.0]
    targets = [FakeMOTTarget([frame_tracks([gt1, gt2], [1, 2])] * 4 + [frame_tracks([crossing1, crossing2], [1, 2])])]
    preds = [FakeMOTTarget([frame_tracks([gt1, gt2], [7, 8])] * 4 + [frame_tracks([crossing2, crossing1], [7, 8])])]

    result = compute(preds, targets, hota_metrics_factory([0.5]))

    assert result["deta"] == pytest.approx(1.0)
    assert result["assa"] == pytest.approx(1.0)
    assert result["loca"] == pytest.approx((8 + 2 * 2 / 3) / 10)


def test_iou_thresholds_set_where_a_match_counts():
    """A box with IoU 0.6 is a TP at thresholds up to 0.6 and a miss plus a false positive above."""
    targets = [FakeMOTTarget([frame_tracks([BOX], [1])])]
    preds = [FakeMOTTarget([frame_tracks([[0.0, 0.0, 10.0, 6.0]], [7])])]  # IoU 60 / 100

    result = compute(preds, targets)

    thresholds = np.asarray(DEFAULT_HOTA_IOU_THRESHOLDS)
    np.testing.assert_array_equal(result["iou_thresholds"], thresholds)
    np.testing.assert_allclose(result["deta_by_iou"], np.where(thresholds <= 0.6 + 1e-9, 1.0, 0.0))
    # TrackEval's convention: LocA is 1 where nothing matched.
    np.testing.assert_allclose(result["loca_by_iou"], np.where(thresholds <= 0.6 + 1e-9, 0.6, 1.0))
    assert result["deta"] == pytest.approx(12 / 19)


def test_golden_values_from_trackeval():
    result = compute(*seeded_videos())

    for key in SCALARS:
        assert result[key] == pytest.approx(GOLDEN[key], abs=1e-12), key


def test_matches_trackeval_live():
    trackeval = pytest.importorskip("trackeval")
    from trackeval.datasets._base_dataset import _BaseDataset

    preds, targets = seeded_videos()
    hota = trackeval.metrics.HOTA()
    per_video = {}
    for v, (p, t) in enumerate(zip(preds, targets, strict=True)):
        gt_map = {g: i for i, g in enumerate(sorted({int(x) for f in t.frame_tracks for x in f.track_ids}))}
        tr_map = {g: i for i, g in enumerate(sorted({int(x) for f in p.frame_tracks for x in f.track_ids if x >= 0}))}
        data = {"gt_ids": [], "tracker_ids": [], "similarity_scores": []}
        for pf, tf in zip(p.frame_tracks, t.frame_tracks, strict=True):
            keep = pf.track_ids >= 0
            data["gt_ids"].append(np.array([gt_map[int(x)] for x in tf.track_ids], dtype=int))
            data["tracker_ids"].append(np.array([tr_map[int(x)] for x in pf.track_ids[keep]], dtype=int))
            gt_boxes, pr_boxes = tf.boxes.astype(float), pf.boxes[keep].astype(float)
            data["similarity_scores"].append(
                _BaseDataset._calculate_box_ious(gt_boxes, pr_boxes, box_format="x0y0x1y1")
                if len(gt_boxes) and len(pr_boxes)
                else np.zeros((len(gt_boxes), len(pr_boxes)))
            )
        data |= {
            "num_timesteps": len(t.frame_tracks),
            "num_gt_ids": len(gt_map),
            "num_tracker_ids": len(tr_map),
            "num_gt_dets": sum(len(f.track_ids) for f in t.frame_tracks),
            "num_tracker_dets": sum(int((f.track_ids >= 0).sum()) for f in p.frame_tracks),
        }
        per_video[f"video_{v}"] = hota.eval_sequence(data)
    reference = hota.combine_sequences(per_video)

    result = compute(preds, targets)

    fields = {"hota": "HOTA", "deta": "DetA", "assa": "AssA", "loca": "LocA"}
    fields |= {"detre": "DetRe", "detpr": "DetPr", "assre": "AssRe", "asspr": "AssPr"}
    for ours, theirs in fields.items():
        assert result[ours] == pytest.approx(float(np.mean(reference[theirs])), abs=1e-12), ours
    for ours, theirs in {"hota": "HOTA", "deta": "DetA", "assa": "AssA", "loca": "LocA"}.items():
        np.testing.assert_allclose(result[f"{ours}_by_iou"], reference[theirs], rtol=0, atol=1e-12)
    assert result["hota_0"] == pytest.approx(reference["HOTA(0)"], abs=1e-12)
    assert result["loca_0"] == pytest.approx(reference["LocA(0)"], abs=1e-12)


def test_outputs_and_types():
    result = compute(*seeded_videos())

    assert set(result) == {*SCALARS, "iou_thresholds", *CURVES}
    for key in SCALARS:
        assert type(result[key]) is float
        assert 0.0 <= result[key] <= 1.0
    for key in ("iou_thresholds", *CURVES):
        assert isinstance(result[key], np.ndarray)
        assert result[key].dtype == np.float64
        assert result[key].shape == (19,)
    np.testing.assert_allclose(np.mean(result["hota_by_iou"]), result["hota"])


def test_memory_does_not_grow_with_the_square_of_the_number_of_ids():
    """4,000 ids a side, two objects per frame: a dense id-pair matrix would be 128 MB."""
    import tracemalloc

    boxes = [[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]]
    n_frames = 2000
    targets = [FakeMOTTarget([frame_tracks(boxes, [2 * t, 2 * t + 1]) for t in range(n_frames)])]
    preds = [FakeMOTTarget([frame_tracks(boxes, [10**6 + 2 * t, 10**6 + 2 * t + 1]) for t in range(n_frames)])]

    tracemalloc.start()
    try:
        result = compute(preds, targets)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert result["hota"] == pytest.approx(1.0)
    assert peak < 32e6, f"peak {peak / 1e6:.0f} MB"


def test_unconfirmed_predictions_are_excluded():
    targets = [FakeMOTTarget([frame_tracks([BOX], [1])] * 2)]
    with_unconfirmed = [FakeMOTTarget([frame_tracks([BOX, [50.0, 50.0, 60.0, 60.0]], [7, -1])] * 2)]
    without = [FakeMOTTarget([frame_tracks([BOX], [7])] * 2)]

    got, expected = compute(with_unconfirmed, targets), compute(without, targets)
    assert {k: got[k] for k in SCALARS} == pytest.approx({k: expected[k] for k in SCALARS})
    assert got["hota"] == pytest.approx(1.0)


def test_results_do_not_depend_on_batching_or_video_order():
    preds, targets = seeded_videos(n_videos=3)
    whole = compute(preds, targets)

    metric = hota_metrics_factory()
    for i in (2, 0, 1):
        metric.update([preds[i]], [targets[i]], [{"id": f"video_{i}"}])
    split = dict(metric.compute())

    for key in SCALARS:
        assert split[key] == pytest.approx(whole[key], abs=1e-12)


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("no_predictions", {"hota": 0.0, "deta": 0.0, "detre": 0.0, "assa": 0.0}),
        ("no_ground_truth", {"hota": 0.0, "deta": 0.0, "detpr": 0.0, "assa": 0.0}),
    ],
)
def test_one_sided_evaluations_score_zero(case, expected):
    """TrackEval scores a tracker that finds nothing, or only false positives, as 0."""
    boxes = [FakeMOTTarget([frame_tracks([BOX], [1])] * 2)]
    empty = [FakeMOTTarget([frame_tracks([], [])] * 2)]
    preds, targets = (empty, boxes) if case == "no_predictions" else (boxes, empty)

    result = compute(preds, targets)

    for key, value in expected.items():
        assert result[key] == pytest.approx(value), key


@pytest.mark.parametrize("fp_id", [11, -2, -999])
def test_prediction_track_ids_below_minus_one_raise(fp_id):
    """A far-away false positive costs HOTA with id 11; with ids below -1 it must not silently vanish."""
    targets = [FakeMOTTarget([frame_tracks([BOX], [1])] * 3)]
    preds = [FakeMOTTarget([frame_tracks([BOX, [200.0, 200.0, 210.0, 210.0]], [5, fp_id])] * 3)]
    if fp_id >= 0:
        assert compute(preds, targets)["hota"] == pytest.approx(math.sqrt(0.5))
    else:
        with pytest.raises(MetricInputDataError, match="below -1"):
            compute(preds, targets)


def test_nothing_to_evaluate_raises():
    empty = [FakeMOTTarget([frame_tracks([], [])] * 2)]
    unconfirmed_only = [FakeMOTTarget([frame_tracks([BOX], [-1])] * 2)]
    metric = hota_metrics_factory()
    metric.update(unconfirmed_only, empty)

    with pytest.raises(MetricInputDataError, match="'hota' is undefined"):
        metric.compute()


def test_compute_before_update_and_reset():
    metric = hota_metrics_factory()
    with pytest.raises(MetricInputDataError, match="before any videos"):
        metric.compute()

    metric.update(DEFAULT_MOT_MODEL_PREDICTIONS, DEFAULT_MOT_DATASET_TARGETS, DEFAULT_MOT_DATUM_METADATAS)
    metric.reset()
    with pytest.raises(MetricInputDataError, match="before any videos"):
        metric.compute()
    # Ids accumulated before the reset may be used again.
    metric.update(DEFAULT_MOT_MODEL_PREDICTIONS, DEFAULT_MOT_DATASET_TARGETS, DEFAULT_MOT_DATUM_METADATAS)
    assert metric.compute()["hota"] == pytest.approx(math.sqrt(17 / 27))


def test_duplicate_video_id_raises():
    metric = hota_metrics_factory()
    metric.update(DEFAULT_MOT_MODEL_PREDICTIONS, DEFAULT_MOT_DATASET_TARGETS, DEFAULT_MOT_DATUM_METADATAS)
    with pytest.raises(MetricInputDataError, match="already accumulated"):
        metric.update(
            DEFAULT_MOT_MODEL_PREDICTIONS[:1], DEFAULT_MOT_DATASET_TARGETS[:1], DEFAULT_MOT_DATUM_METADATAS[:1]
        )


@pytest.mark.parametrize(
    ("preds", "targets", "match"),
    [
        (
            [FakeMOTTarget([frame_tracks([BOX], [1])])] * 2,
            [FakeMOTTarget([frame_tracks([BOX], [1])])],
            "differ in length",
        ),
        (
            [FakeMOTTarget([frame_tracks([BOX], [1])])],
            [FakeMOTTarget([frame_tracks([BOX], [1])] * 2)],
            "frames cannot be aligned",
        ),
        ([FakeMOTTarget([frame_tracks([BOX], [1])])], [FakeMOTTarget([frame_tracks([BOX], [-1])])], "negative"),
        (
            [FakeMOTTarget([frame_tracks([[10.0, 0.0, 0.0, 10.0]], [1])])],
            [FakeMOTTarget([frame_tracks([BOX], [1])])],
            "inverted",
        ),
        (
            [FakeMOTTarget([frame_tracks([BOX, BOX], [3, 3])])],
            [FakeMOTTarget([frame_tracks([BOX], [1])])],
            "more than once",
        ),
    ],
)
def test_malformed_input_raises_and_is_not_counted(preds, targets, match):
    """Input is validated as for CLEAR-MOT, and a rejected video leaves the metric unchanged."""
    metric = hota_metrics_factory()
    with pytest.raises(MetricInputDataError, match=match):
        metric.update(preds, targets)
    with pytest.raises(MetricInputDataError, match="before any videos"):
        metric.compute()


def test_factory_ids_and_thresholds():
    default = hota_metrics_factory()
    assert isinstance(default, HotaTrackingMetric)
    assert default.return_key == "hota"
    assert default.metadata["id"] == hota_metrics_factory(DEFAULT_HOTA_IOU_THRESHOLDS).metadata["id"]
    assert default.metadata["id"].startswith("hota_")
    assert hota_metrics_factory([0.5]).metadata["id"] != default.metadata["id"]

    single = compute(DEFAULT_MOT_MODEL_PREDICTIONS, DEFAULT_MOT_DATASET_TARGETS, hota_metrics_factory([0.5]))
    assert single["iou_thresholds"].tolist() == [0.5]
    assert single["hota"] == pytest.approx(math.sqrt(17 / 27))


@pytest.mark.parametrize("thresholds", [[], [0.0, 0.5], [1e-17], [1e-7, 0.5], [0.5, 1.5], [0.5, 0.5], [0.7, 0.3]])
def test_invalid_thresholds_raise(thresholds):
    with pytest.raises(ValueError, match="iou_thresholds must be"):
        hota_metrics_factory(thresholds)


def test_smallest_threshold_does_not_match_disjoint_boxes():
    """At thresholds near machine epsilon every pairing would count as a match; the minimum still needs overlap."""
    targets = [FakeMOTTarget([frame_tracks([BOX], [1])])]
    preds = [FakeMOTTarget([frame_tracks([[500.0, 500.0, 510.0, 510.0]], [5])])]

    assert compute(preds, targets, hota_metrics_factory([MIN_IOU_THRESHOLD]))["hota"] == 0.0


def _hota_config():
    return MaiteEvaluationConfig(metric_keys={hota_metrics_factory().metadata["id"]: "hota"})


def test_maite_evaluation_with_cache_round_trip(fake_mot_model_default, fake_mot_dataset_default):
    """HOTA through MaiteEvaluation: highlighted, scalars recorded, arrays kept, same result from cache."""
    runs = [
        MaiteEvaluation().run(
            models=[fake_mot_model_default],
            datasets=[fake_mot_dataset_default],
            metrics=[hota_metrics_factory()],
            config=_hota_config(),
        )
        for _ in range(2)
    ]

    (result,) = runs[0].outputs.metrics.values()
    assert result.overall_metric_name == "hota"
    assert result.overall_metric_value == pytest.approx(math.sqrt(17 / 27))
    # Scalars are records; the per-threshold arrays are kept in the result only.
    assert set(result.scalar_values) == set(SCALARS)
    assert {r.output_key for r in runs[0].extract()} == set(SCALARS)
    assert len(result.result["hota_by_iou"]) == 19
    runs[0].collect_md_report(threshold=0.5)

    (cached,) = runs[1].outputs.metrics.values()
    assert runs[1].run_uid == runs[0].run_uid
    assert cached.scalar_values == result.scalar_values
    for key in ("iou_thresholds", *CURVES):
        np.testing.assert_allclose(np.asarray(cached.result[key]), np.asarray(result.result[key]))


def test_maite_evaluation_with_single_threshold(fake_mot_model_default, fake_mot_dataset_default):
    """With one threshold the per-threshold outputs are one-element arrays; they are still arrays, not scalars."""
    metric = hota_metrics_factory([0.5])
    run = MaiteEvaluation().run(
        models=[fake_mot_model_default],
        datasets=[fake_mot_dataset_default],
        metrics=[metric],
        config=MaiteEvaluationConfig(metric_keys={metric.metadata["id"]: "hota"}),
    )

    (result,) = run.outputs.metrics.values()
    assert result.overall_metric_name == "hota"
    assert set(result.scalar_values) == set(SCALARS)
    assert {r.output_key for r in run.extract()} == set(SCALARS)
    for key in ("iou_thresholds", *CURVES):
        assert len(result.result[key]) == 1, key
    run.collect_md_report(threshold=0.5)


def test_maite_evaluation_fails_when_nothing_to_evaluate():
    targets = [FakeMOTTarget([frame_tracks([], [])] * 2)]
    model = FakeMOTModel(predictions=targets, metadata={"id": "mot-model-empty-hota"})
    dataset = FakeMOTDataset(targets, DatasetMetadata(id="mot-dataset-empty-hota"))

    with pytest.raises(MaiteEvaluationMetricError, match="'hota' is undefined"):
        MaiteEvaluation().run(
            models=[model], datasets=[dataset], metrics=[hota_metrics_factory()], config=_hota_config()
        )
