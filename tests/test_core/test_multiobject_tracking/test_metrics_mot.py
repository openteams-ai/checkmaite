import numpy as np
import pytest

from checkmaite.core.multiobject_tracking.metrics import (
    DEFAULT_MOT_METRIC_NAMES,
    MetricInputDataError,
    MotMetricsTrackingMetric,
    clear_mot_metrics_factory,
    hota_metrics_factory,
)
from checkmaite.metrics.multiobject_tracking import MIN_IOU_THRESHOLD
from tests.test_core.test_multiobject_tracking.conftest import (
    DEFAULT_MOT_DATASET_TARGETS,
    DEFAULT_MOT_DATUM_METADATAS,
    DEFAULT_MOT_MODEL_PREDICTIONS,
    EXPECTED_MOT_IDF1,
    EXPECTED_MOT_MOTA,
    EXPECTED_MOT_MOTP,
    EXPECTED_MOT_NUM_SWITCHES,
    FakeFrameTracks,
    FakeMOTTarget,
    frame_tracks,
)


def make_metric(**kwargs) -> MotMetricsTrackingMetric:
    kwargs.setdefault("metric_id", "test_mot_metric")
    return MotMetricsTrackingMetric(**kwargs)


def update_with_defaults(metric: MotMetricsTrackingMetric) -> None:
    metric.update(DEFAULT_MOT_MODEL_PREDICTIONS, DEFAULT_MOT_DATASET_TARGETS, DEFAULT_MOT_DATUM_METADATAS)


def test_clear_mot_metrics_hand_computed_values():
    """The canned two-video scenario reproduces its hand-computed CLEAR-MOT/identity figures."""
    metric = make_metric()
    update_with_defaults(metric)
    result = metric.compute()

    assert result["mota"] == pytest.approx(EXPECTED_MOT_MOTA)
    assert result["motp"] == pytest.approx(EXPECTED_MOT_MOTP, abs=1e-9)
    assert result["idf1"] == pytest.approx(EXPECTED_MOT_IDF1)
    assert result["num_switches"] == EXPECTED_MOT_NUM_SWITCHES


def test_update_accepts_videos_across_multiple_batches():
    """Accumulating the two videos in separate update() calls matches single-batch results."""
    metric = make_metric()
    for i in range(2):
        metric.update(
            [DEFAULT_MOT_MODEL_PREDICTIONS[i]], [DEFAULT_MOT_DATASET_TARGETS[i]], [DEFAULT_MOT_DATUM_METADATAS[i]]
        )
    assert metric.compute()["mota"] == pytest.approx(EXPECTED_MOT_MOTA)


def test_unconfirmed_predictions_are_excluded():
    """track_id == -1 predictions are dropped; giving them an id makes them false positives."""
    confirmed = [
        FakeMOTTarget(
            frame_tracks=[
                frame_tracks(
                    [ft.boxes[j].tolist() for j in range(len(ft.track_ids))],
                    [105 if tid == -1 else int(tid) for tid in ft.track_ids],
                )
                for ft in DEFAULT_MOT_MODEL_PREDICTIONS[0].frame_tracks
            ]
        ),
        DEFAULT_MOT_MODEL_PREDICTIONS[1],
    ]
    metric = make_metric()
    metric.update(confirmed, DEFAULT_MOT_DATASET_TARGETS, DEFAULT_MOT_DATUM_METADATAS)

    # The formerly-unconfirmed detection now counts as a second false positive:
    # MOTA drops from 1 - 3/8 to 1 - 4/8.
    assert metric.compute()["mota"] == pytest.approx(0.5)


def test_iou_threshold_controls_matching():
    """A pred box with IoU 1/3 is a miss+FP at the 0.5 threshold and a match at 1/3."""
    gt = [FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])]
    # Shifted box: intersection 50, union 150 -> IoU = 1/3.
    pred = [FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 5.0, 10.0, 15.0]], [11])])]
    metadatas = [{"id": "v"}]

    strict = make_metric(iou_threshold=0.5)
    strict.update(pred, gt, metadatas)
    assert strict.compute()["mota"] == pytest.approx(-1.0)  # 1 miss + 1 FP over 1 gt box

    loose = make_metric(iou_threshold=1.0 / 3.0)
    loose.update(pred, gt, metadatas)
    assert loose.compute()["mota"] == pytest.approx(1.0)


def test_reset_clears_accumulated_videos():
    metric = make_metric()
    update_with_defaults(metric)
    metric.reset()
    with pytest.raises(MetricInputDataError, match="before any videos"):
        metric.compute()
    # The same video ids can be accumulated again after reset.
    update_with_defaults(metric)
    assert metric.compute()["mota"] == pytest.approx(EXPECTED_MOT_MOTA)


def test_compute_before_update_raises():
    with pytest.raises(MetricInputDataError, match="before any videos"):
        make_metric().compute()


def test_duplicate_video_id_raises():
    metric = make_metric()
    update_with_defaults(metric)
    with pytest.raises(MetricInputDataError, match="already accumulated"):
        update_with_defaults(metric)


_BATCH_FACTORIES = pytest.mark.parametrize(
    ("factory", "key"), [(clear_mot_metrics_factory, "mota"), (hota_metrics_factory, "hota")], ids=["clear", "hota"]
)


def _bad_video() -> FakeMOTTarget:
    return FakeMOTTarget(frame_tracks=DEFAULT_MOT_MODEL_PREDICTIONS[1].frame_tracks[:1])  # one frame short


@_BATCH_FACTORIES
@pytest.mark.parametrize(
    ("make_batch", "match"),
    [
        # The second video is malformed.
        (
            lambda: ([DEFAULT_MOT_MODEL_PREDICTIONS[0], _bad_video()], DEFAULT_MOT_DATUM_METADATAS),
            "frame targets",
        ),
        # The second video's metadata has no id.
        (lambda: (DEFAULT_MOT_MODEL_PREDICTIONS, [{"id": "video_0"}, {"name": "video_1"}]), "has no 'id'"),
        # Both videos claim the same id.
        (lambda: (DEFAULT_MOT_MODEL_PREDICTIONS, [{"id": "video_0"}, {"id": "video_0"}]), "more than once"),
    ],
    ids=["bad_frames", "missing_id", "duplicate_id"],
)
def test_rejected_batch_counts_nothing(factory, key, make_batch, match):
    """A batch that fails on its second video must not keep its first."""
    preds, metadatas = make_batch()
    metric = factory()
    with pytest.raises(MetricInputDataError, match=match):
        metric.update(preds, DEFAULT_MOT_DATASET_TARGETS, metadatas)
    with pytest.raises(MetricInputDataError, match="before any videos"):
        metric.compute()

    # The first video's id was not taken, and the metric gives the clean result.
    update_with_defaults(metric)
    expected = factory()
    update_with_defaults(expected)
    assert metric.compute()[key] == pytest.approx(expected.compute()[key])


@_BATCH_FACTORIES
def test_batch_reusing_an_accumulated_id_counts_nothing(factory, key):
    metric = factory()
    metric.update([DEFAULT_MOT_MODEL_PREDICTIONS[0]], [DEFAULT_MOT_DATASET_TARGETS[0]], [{"id": "video_0"}])
    before = metric.compute()[key]

    with pytest.raises(MetricInputDataError, match="already accumulated"):
        metric.update(
            DEFAULT_MOT_MODEL_PREDICTIONS[::-1],
            DEFAULT_MOT_DATASET_TARGETS[::-1],
            [{"id": "video_1"}, {"id": "video_0"}],
        )

    assert metric.compute()[key] == pytest.approx(before)
    # video_1 was not taken by the rejected batch.
    metric.update([DEFAULT_MOT_MODEL_PREDICTIONS[1]], [DEFAULT_MOT_DATASET_TARGETS[1]], [{"id": "video_1"}])


@_BATCH_FACTORIES
def test_metadata_that_is_not_a_mapping_raises(factory, key):
    with pytest.raises(MetricInputDataError, match="has no 'id'"):
        factory().update(DEFAULT_MOT_MODEL_PREDICTIONS, DEFAULT_MOT_DATASET_TARGETS, ["video_0", "video_1"])


def test_batch_length_mismatch_raises():
    with pytest.raises(MetricInputDataError, match="differ in length"):
        make_metric().update(
            DEFAULT_MOT_MODEL_PREDICTIONS[:1], DEFAULT_MOT_DATASET_TARGETS, DEFAULT_MOT_DATUM_METADATAS
        )


def test_metadata_length_mismatch_raises():
    with pytest.raises(MetricInputDataError, match="[Mm]etadata"):
        make_metric().update(
            DEFAULT_MOT_MODEL_PREDICTIONS, DEFAULT_MOT_DATASET_TARGETS, DEFAULT_MOT_DATUM_METADATAS[:1]
        )


def test_frame_count_mismatch_raises():
    truncated = [
        FakeMOTTarget(frame_tracks=DEFAULT_MOT_MODEL_PREDICTIONS[0].frame_tracks[:2]),
        DEFAULT_MOT_MODEL_PREDICTIONS[1],
    ]
    with pytest.raises(MetricInputDataError, match="frame targets"):
        make_metric().update(truncated, DEFAULT_MOT_DATASET_TARGETS, DEFAULT_MOT_DATUM_METADATAS)


def test_negative_ground_truth_track_id_raises():
    bad_gt = [
        FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [-1])]),
    ]
    pred = [FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])]
    with pytest.raises(MetricInputDataError, match="negative track_ids"):
        make_metric().update(pred, bad_gt, [{"id": "v"}])


def _one_object_with_far_false_positive(fp_id: int) -> tuple[list[FakeMOTTarget], list[FakeMOTTarget]]:
    """One ground-truth object over three frames, predicted correctly, plus a false positive far away."""
    gt = [FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])] * 3)]
    pred = [
        FakeMOTTarget(
            frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0], [200.0, 200.0, 210.0, 210.0]], [5, fp_id])] * 3
        )
    ]
    return pred, gt


def test_false_positive_scored_with_valid_id():
    pred, gt = _one_object_with_far_false_positive(11)
    metric = make_metric()
    metric.update(pred, gt, [{"id": "v"}])
    assert metric.compute()["mota"] == pytest.approx(0.0)


@pytest.mark.parametrize("fp_id", [-2, -999])
def test_prediction_track_ids_below_minus_one_raise(fp_id):
    """Only -1 means unconfirmed; dropping other negative ids would hide false positives and raise MOTA."""
    pred, gt = _one_object_with_far_false_positive(fp_id)
    with pytest.raises(MetricInputDataError, match="below -1"):
        make_metric().update(pred, gt, [{"id": "v"}])


def test_non_finite_boxes_raise():
    bad_pred = [FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, np.nan, 10.0]], [1])])]
    gt = [FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])]
    with pytest.raises(MetricInputDataError, match="non-finite"):
        make_metric().update(bad_pred, gt, [{"id": "v"}])


def test_track_id_shape_mismatch_raises():
    bad = FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])
    bad.frame_tracks[0].track_ids = np.asarray([1, 2], dtype=np.int64)
    gt = [FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])]
    with pytest.raises(MetricInputDataError, match="track_ids shape"):
        make_metric().update([bad], gt, [{"id": "v"}])


def test_misshapen_boxes_raise_instead_of_being_reshaped():
    """A flat or wrongly-widthed box array must not be silently reinterpreted as N detections."""
    bad = FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])
    bad.frame_tracks[0].boxes = np.asarray([0.0, 0.0, 10.0, 10.0, 5.0, 5.0, 15.0, 15.0])
    gt = [FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])]
    with pytest.raises(MetricInputDataError, match="boxes shape"):
        make_metric().update([bad], gt, [{"id": "v"}])


def test_boxes_with_wrong_column_count_raise():
    bad = FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])
    bad.frame_tracks[0].boxes = np.asarray([[0.0, 0.0, 10.0, 10.0, 1.0, 2.0, 3.0, 4.0]])
    gt = [FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])]
    with pytest.raises(MetricInputDataError, match="boxes shape"):
        make_metric().update([bad], gt, [{"id": "v"}])


def test_non_integer_track_ids_raise():
    """Track ids are identities: truncating 1.9 to track 1 would silently merge two distinct tracks."""
    bad = FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])
    bad.frame_tracks[0].track_ids = np.asarray([1.9])
    gt = [FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])]
    with pytest.raises(MetricInputDataError, match="integer-valued ids"):
        make_metric().update([bad], gt, [{"id": "v"}])


def test_integer_valued_float_track_ids_are_accepted():
    """Float arrays holding whole numbers are a normal model output and must still evaluate."""
    pred = FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])
    pred.frame_tracks[0].track_ids = np.asarray([1.0])
    gt = [FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])]
    metric = make_metric()
    metric.update([pred], gt, [{"id": "v"}])
    assert metric.compute()["mota"] == pytest.approx(1.0)


def test_empty_frames_are_valid():
    """Frames with no ground truth and no predictions contribute nothing but are legal."""
    gt = [FakeMOTTarget(frame_tracks=[frame_tracks([], []), frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])]
    pred = [FakeMOTTarget(frame_tracks=[frame_tracks([], []), frame_tracks([[0.0, 0.0, 10.0, 10.0]], [9])])]
    metric = make_metric()
    metric.update(pred, gt, [{"id": "v"}])
    assert metric.compute()["mota"] == pytest.approx(1.0)


def test_invalid_constructor_arguments_raise():
    for iou_threshold in (0.0, 1e-12, MIN_IOU_THRESHOLD / 10, 1.5):
        with pytest.raises(ValueError, match="iou_threshold"):
            make_metric(iou_threshold=iou_threshold)
    with pytest.raises(ValueError, match="return_key"):
        make_metric(return_key="hota")


def test_smallest_threshold_does_not_match_disjoint_boxes():
    """Below about 1e-12 the IoU distance cut-off reaches 1, so boxes that do not overlap would match."""
    gt = [FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])]
    pred = [FakeMOTTarget(frame_tracks=[frame_tracks([[500.0, 500.0, 510.0, 510.0]], [5])])]
    metric = make_metric(iou_threshold=MIN_IOU_THRESHOLD)
    metric.update(pred, gt, [{"id": "v"}])

    assert metric.compute()["mota"] == pytest.approx(-1.0)  # 1 miss + 1 FP over 1 gt box


def test_factory_defaults_and_id_stability():
    metric = clear_mot_metrics_factory()
    assert metric.return_key == "mota"
    assert metric.metadata["id"] == clear_mot_metrics_factory().metadata["id"]
    assert metric.metadata["id"] != clear_mot_metrics_factory(iou_threshold=0.75).metadata["id"]


def test_factory_metric_computes_default_names():
    metric = clear_mot_metrics_factory()
    metric.update(DEFAULT_MOT_MODEL_PREDICTIONS, DEFAULT_MOT_DATASET_TARGETS, DEFAULT_MOT_DATUM_METADATAS)
    assert set(metric.compute().keys()) == set(DEFAULT_MOT_METRIC_NAMES)


def test_empty_boxes_with_wrong_column_count_raise():
    """An empty array still declares what a box is: (0, 5) disagrees and must not be normalized to (0, 4)."""
    bad = FakeMOTTarget(frame_tracks=[frame_tracks([], [])])
    bad.frame_tracks[0].boxes = np.empty((0, 5))
    gt = [FakeMOTTarget(frame_tracks=[frame_tracks([], [])])]
    with pytest.raises(MetricInputDataError, match="boxes shape"):
        make_metric().update([bad], gt, [{"id": "v"}])


def test_large_integer_track_ids_stay_distinct():
    """Track ids routed through float64 collapse above 2**53, silently merging two identities into one."""
    box = [[0.0, 0.0, 10.0, 10.0]]
    gt = [FakeMOTTarget(frame_tracks=[frame_tracks(box, [1]), frame_tracks(box, [1])])]
    # One ground-truth track, predicted under two different ids: an identity switch.
    pred = [FakeMOTTarget(frame_tracks=[frame_tracks(box, [2**53]), frame_tracks(box, [2**53 + 1])])]

    metric = make_metric()
    metric.update(pred, gt, [{"id": "v"}])

    assert (
        metric.compute()["num_switches"] == 1
    ), "2**53 and 2**53 + 1 were treated as the same track, so track ids are losing precision"


def test_non_numeric_track_ids_raise():
    bad = FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])
    bad.frame_tracks[0].track_ids = np.asarray(["1"])
    gt = [FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])]
    with pytest.raises(MetricInputDataError, match="expected integer ids"):
        make_metric().update([bad], gt, [{"id": "v"}])


def test_unrepresentable_float_track_ids_raise():
    """A float id beyond 2**53 cannot round trip, so accepting it would silently change the identity."""
    bad = FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])
    bad.frame_tracks[0].track_ids = np.asarray([float(2**54)])
    gt = [FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])]
    with pytest.raises(MetricInputDataError, match="not represented\n?.*exactly|are not represented"):
        make_metric().update([bad], gt, [{"id": "v"}])


def test_uint64_track_ids_beyond_int64_raise():
    """Unsigned ids above int64 cannot be represented, so they are rejected rather than wrapped."""
    bad = FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])
    bad.frame_tracks[0].track_ids = np.asarray([2**63 + 5], dtype=np.uint64)
    gt = [FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])]
    with pytest.raises(MetricInputDataError, match="exceed the int64 range"):
        make_metric().update([bad], gt, [{"id": "v"}])


def test_track_ids_below_int64_raise():
    """A Python int below int64 is rejected as invalid input, not by an OverflowError from NumPy."""
    bad = FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])
    bad.frame_tracks[0].track_ids = np.asarray([-(2**63) - 1], dtype=object)
    gt = [FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])]
    with pytest.raises(MetricInputDataError, match="below the int64 range"):
        make_metric().update([bad], gt, [{"id": "v"}])


def test_large_unsigned_track_ids_within_int64_are_accepted():
    pred = FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])
    pred.frame_tracks[0].track_ids = np.asarray([2**63 - 1], dtype=np.uint64)
    gt = [FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])]
    metric = make_metric()
    metric.update([pred], gt, [{"id": "v"}])
    assert metric.compute()["mota"] == pytest.approx(1.0)


def test_narrow_float_track_ids_are_rejected_before_they_can_merge():
    """float32 cannot tell 16777217 from 16777216, so ids that far out are refused rather than merged."""
    bad = FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]] * 2, [1, 2])])
    bad.frame_tracks[0].track_ids = np.asarray([16777216, 16777217], dtype=np.float32)
    gt = [FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]] * 2, [1, 2])])]
    with pytest.raises(MetricInputDataError, match="not represented"):
        make_metric().update([bad], gt, [{"id": "v"}])


def test_repeated_identity_in_one_frame_raises():
    """A track holds at most one box per frame; a repeat is a labelling error or an aliased id."""
    bad = FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]], [5, 5])])
    gt = [FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])]
    with pytest.raises(MetricInputDataError, match="more than once in one frame"):
        make_metric().update([bad], gt, [{"id": "v"}])


def test_inverted_boxes_raise_instead_of_becoming_unmatchable():
    """Negative width or height makes every IoU NaN, which motmetrics scores as simply unmatched."""
    bad = FakeMOTTarget(frame_tracks=[frame_tracks([[10.0, 10.0, 0.0, 0.0]], [1])])
    gt = [FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])]
    with pytest.raises(MetricInputDataError, match="inverted boxes"):
        make_metric().update([bad], gt, [{"id": "v"}])


def test_numeric_looking_string_boxes_raise():
    """``np.asarray(..., dtype=float)`` would accept these, so the dtype is checked before conversion."""
    bad = FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])
    bad.frame_tracks[0].boxes = np.asarray([["0", "0", "10", "10"]])
    gt = [FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])]
    with pytest.raises(MetricInputDataError, match="expected a numeric array"):
        make_metric().update([bad], gt, [{"id": "v"}])


def test_ragged_boxes_raise_as_metric_input_errors():
    """A ragged list raises inside numpy; it is reported in the same terms as every other bad input."""
    bad = FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])
    bad.frame_tracks[0].boxes = [[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0]]
    gt = [FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])]
    with pytest.raises(MetricInputDataError, match="expected a numeric array"):
        make_metric().update([bad], gt, [{"id": "v"}])


def test_iou_distance_matrix_matches_motmetrics_iou_matrix(motmetrics_reference):
    """The NumPy 2 replacement returns exactly what motmetrics' own iou_matrix does."""
    mm = motmetrics_reference

    from checkmaite.metrics.multiobject_tracking import _iou_distance_matrix

    rng = np.random.default_rng(0)
    gt = np.hstack([rng.uniform(0, 50, (6, 2)), rng.uniform(1, 20, (6, 2))])
    hyp = np.vstack([gt[:4] + rng.normal(0, 2, (4, 4)), rng.uniform(0, 50, (3, 4))])
    for max_distance in (0.5, 0.3, 1.0):
        np.testing.assert_array_equal(
            _iou_distance_matrix(gt, hyp, max_distance=max_distance),
            mm.distances.iou_matrix(gt, hyp, max_iou=max_distance),
        )
    for empty_gt, empty_hyp in ((gt[:0], hyp), (gt, hyp[:0])):
        np.testing.assert_array_equal(
            _iou_distance_matrix(empty_gt, empty_hyp, max_distance=0.5),
            mm.distances.iou_matrix(empty_gt, empty_hyp, max_iou=0.5),
        )


def test_overall_motp_ignores_videos_without_matches():
    """motmetrics' own OVERALL MOTP is NaN as soon as one video has no matches."""
    gt_box = [0.0, 0.0, 10.0, 10.0]
    # IoU distances: shifting by 1 gives 1 - 90/110 = 2/11; by 2 gives 1 - 80/120 = 1/3.
    gt = [
        FakeMOTTarget(frame_tracks=[frame_tracks([gt_box], [1])] * 2),
        FakeMOTTarget(frame_tracks=[frame_tracks([gt_box], [1])]),
        FakeMOTTarget(frame_tracks=[frame_tracks([gt_box], [1])]),
    ]
    preds = [
        FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 1.0, 10.0, 11.0]], [5])] * 2),
        FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 2.0, 10.0, 12.0]], [6])]),
        FakeMOTTarget(frame_tracks=[frame_tracks([[50.0, 50.0, 60.0, 60.0]], [7])]),  # matches nothing
    ]
    metric = make_metric()
    metric.update(preds, gt, [{"id": f"video_{i}"} for i in range(3)])

    assert metric.compute()["motp"] == pytest.approx((2 * 2 / 11 + 1 / 3) / 3)


def test_undefined_secondary_value_is_none():
    """MOTP is undefined when nothing matched; it is reported as None, never NaN."""
    metric = make_metric()
    metric.update(
        [FakeMOTTarget(frame_tracks=[frame_tracks([[50.0, 50.0, 60.0, 60.0]], [7])])],
        [FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])])],
        [{"id": "v"}],
    )
    result = metric.compute()

    assert result["motp"] is None
    assert result["mota"] == pytest.approx(-1.0)


def test_undefined_headline_value_raises():
    """MOTA is undefined (-inf) with no ground-truth objects, so compute() refuses it."""
    metric = make_metric()
    metric.update(
        [FakeMOTTarget(frame_tracks=[frame_tracks([[0.0, 0.0, 10.0, 10.0]], [5])])],
        [FakeMOTTarget(frame_tracks=[frame_tracks([], [])])],
        [{"id": "v"}],
    )
    with pytest.raises(MetricInputDataError, match="'mota' is undefined for this evaluation"):
        metric.compute()


def test_compute_never_returns_non_finite_values():
    """Every value is a finite float or None, across all degenerate cases that have ground truth."""
    names = ["mota", "motp", "idf1", "num_switches", "precision", "recall"]
    cases = [
        ([frame_tracks([], [])], [frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])]),  # predicted nothing
        ([frame_tracks([[50.0, 50.0, 60.0, 60.0]], [7])], [frame_tracks([[0.0, 0.0, 10.0, 10.0]], [1])]),  # no match
    ]
    for pred_frames, gt_frames in cases:
        metric = make_metric(metric_names=names)
        metric.update([FakeMOTTarget(frame_tracks=pred_frames)], [FakeMOTTarget(frame_tracks=gt_frames)], [{"id": "v"}])
        for value in metric.compute().values():
            assert value is None or np.isfinite(value)


# --- Parity with py-motmetrics ------------------------------------------------
#
# The reference below calls motmetrics directly: its own ``iou_matrix`` on
# (x, y, w, h) boxes and its own accumulators, sharing no conversion code with
# the wrapper. Every metric in ``motmetrics.metrics.motchallenge_metrics`` is
# compared.

PARITY_TOL = 1e-9


@pytest.fixture
def motmetrics_reference(monkeypatch: pytest.MonkeyPatch):
    """motmetrics, with the ``np.asfarray`` that its 1.4.0 ``iou_matrix`` needs and NumPy 2 removed."""
    import motmetrics as mm

    if not hasattr(np, "asfarray"):
        monkeypatch.setattr(np, "asfarray", lambda a, dtype=np.float64: np.asarray(a, dtype=dtype), raising=False)
    return mm


def _frame(boxes, ids) -> FakeFrameTracks:
    ids = np.asarray(ids, dtype=np.int64)
    return FakeFrameTracks(
        boxes=np.asarray(boxes, dtype=np.float64).reshape(-1, 4),
        labels=np.zeros(len(ids), dtype=np.int64),
        scores=np.ones(len(ids)),
        track_ids=ids,
    )


def _synthetic_video(seed: int, n_frames: int = 30, n_objects: int = 6) -> tuple[FakeMOTTarget, FakeMOTTarget]:
    """Moving objects with entries and exits, box jitter, misses, false positives,
    identity switches and unconfirmed (-1) predictions. Returns (prediction, target)."""
    rng = np.random.default_rng(seed)
    start = rng.integers(0, n_frames // 2, n_objects)
    life = rng.integers(n_frames // 3, n_frames, n_objects)
    pos = rng.uniform(0, 400, (n_objects, 2))
    vel = rng.normal(0, 4, (n_objects, 2))
    size = rng.uniform(20, 80, (n_objects, 2))
    pred_id = {o: 100 + o for o in range(n_objects)}
    gt_frames, pred_frames = [], []
    for f in range(n_frames):
        gb, gi, pb, pi = [], [], [], []
        for o in range(n_objects):
            if not start[o] <= f < start[o] + life[o]:
                continue
            xy = pos[o] + vel[o] * f
            box = np.r_[xy, xy + size[o]]
            gb.append(box)
            gi.append(o + 1)
            if f == start[o] + life[o] // 2 and o % 3 == 0:
                pred_id[o] = 500 + o  # identity switch
            if rng.random() < 0.1:
                continue  # miss
            pb.append(box + rng.normal(0, 0.07, 4) * np.r_[size[o], size[o]])
            pi.append(pred_id[o])
        for k in range(rng.poisson(0.6)):  # short-lived false-positive tracks
            xy = rng.uniform(0, 400, 2)
            pb.append(np.r_[xy, xy + rng.uniform(20, 80, 2)])
            pi.append(900 + k + 10 * (f // 5))
        if rng.random() < 0.3:  # unconfirmed detection
            xy = rng.uniform(0, 400, 2)
            pb.append(np.r_[xy, xy + 30])
            pi.append(-1)
        gt_frames.append(_frame(gb, gi))
        pred_frames.append(_frame(pb, pi))
    return FakeMOTTarget(frame_tracks=pred_frames), FakeMOTTarget(frame_tracks=gt_frames)


def _multi_video_sample() -> tuple[list[FakeMOTTarget], list[FakeMOTTarget]]:
    pairs = [_synthetic_video(seed) for seed in (1, 2, 3)]
    return [p for p, _ in pairs], [t for _, t in pairs]


def _checkmaite(preds, targets, names, iou_threshold: float = 0.5) -> dict:
    metric = clear_mot_metrics_factory(iou_threshold=iou_threshold, metric_names=tuple(names))
    metric.update(preds, targets, [{"id": f"video_{i}"} for i in range(len(preds))])
    return dict(metric.compute())


def _motmetrics(mm, preds, targets, names, iou_threshold: float = 0.5, *, keep_unconfirmed: bool = False) -> dict:
    """motmetrics' OVERALL row, except MOTP (see below)."""

    def xywh(b: np.ndarray) -> np.ndarray:
        return np.c_[b[:, :2], b[:, 2:] - b[:, :2]]

    accumulators = []
    # MOTP's pooled definition, sum of match distances / number of matches, is
    # motmetrics' MOTP over all videos' frames run as one sequence (ids offset
    # per video so they cannot collide). motmetrics' OVERALL MOTP is the same
    # number unless a video has no matches, when it is NaN.
    pooled = mm.MOTAccumulator(auto_id=True)
    for v, (pred, target) in enumerate(zip(preds, targets, strict=True)):
        acc = mm.MOTAccumulator(auto_id=True)
        for pf, tf in zip(pred.frame_tracks, target.frame_tracks, strict=True):
            keep = np.ones(len(pf.track_ids), bool) if keep_unconfirmed else pf.track_ids >= 0
            hyp_ids = pf.track_ids[keep]
            d = mm.distances.iou_matrix(xywh(tf.boxes), xywh(pf.boxes[keep]), max_iou=1 - iou_threshold)
            acc.update(tf.track_ids.tolist(), hyp_ids.tolist(), d)
            offset = 10**9 * (v + 1)
            pooled.update((tf.track_ids + offset).tolist(), (hyp_ids + offset).tolist(), d)
        accumulators.append(acc)
    host = mm.metrics.create()
    metrics = list(dict.fromkeys([*names, "motp"]))
    overall = host.compute_many(accumulators, metrics=metrics, generate_overall=True).loc["OVERALL"]
    out = {name: float(overall[name]) for name in metrics}
    out["motp_overall_row"] = out["motp"]
    out["motp"] = float(host.compute(pooled, metrics=["motp"], return_dataframe=False)["motp"])
    return out


def _assert_matches(got: dict, ref: dict, names) -> None:
    for name in names:
        expected = ref[name]
        if not np.isfinite(expected):
            assert got[name] is None, f"{name}: motmetrics gives {expected}, CheckMAITE {got[name]}"
        else:
            assert got[name] == pytest.approx(expected, abs=PARITY_TOL), name


@pytest.mark.parametrize("iou_threshold", [0.5, 0.75])
def test_matches_motmetrics_on_multi_video_sample(motmetrics_reference, iou_threshold):
    """Three synthetic videos, every MOTChallenge metric, including the multi-video MOTP."""
    mm = motmetrics_reference
    names = list(mm.metrics.motchallenge_metrics)
    preds, targets = _multi_video_sample()

    ref = _motmetrics(mm, preds, targets, names, iou_threshold)
    # Every video has matches, so the pooled MOTP is motmetrics' own OVERALL MOTP.
    assert ref["motp"] == pytest.approx(ref["motp_overall_row"], abs=PARITY_TOL)
    _assert_matches(_checkmaite(preds, targets, names, iou_threshold), ref, names)


def test_multi_video_motp_matches_motmetrics_when_a_video_has_no_matches(motmetrics_reference):
    """A video without predictions makes motmetrics' OVERALL MOTP NaN; CheckMAITE gives the pooled MOTP."""
    mm = motmetrics_reference
    names = list(mm.metrics.motchallenge_metrics)
    preds, targets = _multi_video_sample()
    preds[1] = FakeMOTTarget(frame_tracks=[_frame([], []) for _ in targets[1].frame_tracks])

    ref = _motmetrics(mm, preds, targets, names)
    assert np.isnan(ref["motp_overall_row"])
    _assert_matches(_checkmaite(preds, targets, names), ref, names)


def test_iou_exactly_at_threshold_matches_like_motmetrics(motmetrics_reference):
    """IoU == threshold is a match in motmetrics; a pair just under it is not."""
    mm = motmetrics_reference
    names = [*mm.metrics.motchallenge_metrics, "num_matches"]
    # IoU 100 / 200 = 0.5 exactly for track 1; 100 / 201 for track 2.
    targets = [FakeMOTTarget(frame_tracks=[_frame([[0, 0, 10, 10], [100, 100, 110, 110]], [1, 2])] * 5)]
    preds = [FakeMOTTarget(frame_tracks=[_frame([[0, 0, 10, 20], [100, 100, 110, 120.1]], [7, 8])] * 5)]

    ref = _motmetrics(mm, preds, targets, names)
    got = _checkmaite(preds, targets, names)
    _assert_matches(got, ref, names)
    assert got["num_matches"] == 5
    assert got["num_misses"] == 5


def test_unconfirmed_predictions_match_motmetrics_without_them(motmetrics_reference):
    """-1 predictions, alone in a frame or beside confirmed ones, score as if they were absent."""
    mm = motmetrics_reference
    names = list(mm.metrics.motchallenge_metrics)
    preds, targets = _multi_video_sample()
    # A frame holding only unconfirmed predictions, one of them on a ground-truth box.
    gt_frame = targets[0].frame_tracks[10]
    preds[0].frame_tracks[10] = _frame([gt_frame.boxes[0], [1, 1, 30, 30]], [-1, -1])
    n_unconfirmed = sum(int((f.track_ids == -1).sum()) for p in preds for f in p.frame_tracks)
    assert n_unconfirmed > 2  # the sample also has -1s beside confirmed predictions

    ref = _motmetrics(mm, preds, targets, names)
    _assert_matches(_checkmaite(preds, targets, names), ref, names)
    # Fed to motmetrics as an ordinary track, -1 would change the numbers.
    as_a_track = _motmetrics(mm, preds, targets, ["num_false_positives"], keep_unconfirmed=True)
    assert as_a_track["num_false_positives"] > ref["num_false_positives"]
