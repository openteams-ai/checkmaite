"""Reference tests for the IC metric factories and TorchICMulticlassMetric.

The fixed sample has 600 images and 13 classes. Class 10 is a target but never
the top prediction, class 11 is predicted but never a target, and class 12 is
neither: the cases where "macro" averaging conventions disagree. scikit-learn is
the independent reference.
"""

import numpy as np
import pytest
import torch
from maite.tasks import evaluate, evaluate_from_predictions
from sklearn import metrics as skm
from torchmetrics.classification import (
    BinaryAccuracy,
    MulticlassAccuracy,
    MulticlassAUROC,
    MulticlassAveragePrecision,
    MulticlassCalibrationError,
    MulticlassConfusionMatrix,
    MulticlassF1Score,
    MulticlassHingeLoss,
    MulticlassROC,
    MultilabelAccuracy,
)

from checkmaite.metrics.image_classification import (
    InvalidMetricTypeError,
    MetricInputDataError,
    TorchICMulticlassMetric,
    accuracy_multiclass_torch_metric_factory,
    f1score_multiclass_torch_metric_factory,
    precision_multiclass_torch_metric_factory,
    recall_multiclass_torch_metric_factory,
    topk_accuracy_multiclass_torch_metric_factory,
)

C, N = 13, 600
TOL = 1e-6


def _sample(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 11, size=N)  # classes 11 and 12 are never targets
    logits = rng.normal(0, 1, size=(N, C)) + 2.0 * np.eye(C)[y]
    logits[:, 10] -= 6.0  # class 10 is never the top prediction
    logits[rng.random(N) < 0.05, 11] += 8.0  # class 11 is sometimes predicted
    logits[:, 12] -= 6.0  # class 12 is never predicted
    return y, logits


@pytest.fixture(scope="module")
def sample() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y, logits = _sample()
    probs = torch.softmax(torch.tensor(logits), 1).numpy()
    return y, logits, probs


def _run(metric: TorchICMulticlassMetric, y: np.ndarray, scores: np.ndarray, *, batch_size: int = 64) -> float:
    """Feed the metric the way MAITE evaluate() does: per-image vectors, in batches."""
    onehot = np.eye(metric._num_classes)[y]
    for start in range(0, len(y), batch_size):
        metric.update(list(scores[start : start + batch_size]), list(onehot[start : start + batch_size]))
    (value,) = metric.compute().values()
    return float(value)


# --------------------------------------------------------------------------- #
# Existing factories: results and ids must not change
# --------------------------------------------------------------------------- #

# Recorded from the wrapper before it gained score-vector input (argmax only),
# on the sample above with probabilities in batches of 64, on x86-64 Linux. The
# values are float32, and other platforms may round differently by one step
# (about 6e-8), so they are compared with a tolerance; the ids must match exactly.
BEFORE_THE_CHANGE = {
    (accuracy_multiclass_torch_metric_factory, "micro"): ("torch_ic_accuracy_f09e8da5", 0.5600000023841858),
    (accuracy_multiclass_torch_metric_factory, "macro"): ("torch_ic_accuracy_4e885931", 0.5265507102012634),
    (accuracy_multiclass_torch_metric_factory, "weighted"): ("torch_ic_accuracy_f4d6da04", 0.5600000619888306),
    (f1score_multiclass_torch_metric_factory, "micro"): ("torch_ic_f1score_f09e8da5", 0.5600000023841858),
    (f1score_multiclass_torch_metric_factory, "macro"): ("torch_ic_f1score_4e885931", 0.5225975513458252),
    (f1score_multiclass_torch_metric_factory, "weighted"): ("torch_ic_f1score_f4d6da04", 0.5570979118347168),
}


@pytest.mark.parametrize(("factory", "average"), list(BEFORE_THE_CHANGE))
def test_existing_factories_are_unchanged(factory, average, sample) -> None:
    y, _, probs = sample
    metric = factory(C, average)
    expected_id, expected_value = BEFORE_THE_CHANGE[(factory, average)]
    assert metric.metadata["id"] == expected_id
    assert metric.preds_as == "labels"
    assert _run(metric, y, probs) == pytest.approx(expected_value, abs=1e-6)


def test_existing_default_ids_are_unchanged() -> None:
    assert accuracy_multiclass_torch_metric_factory(10).metadata["id"] == "torch_ic_accuracy_06d5ad9f"
    assert f1score_multiclass_torch_metric_factory(10).metadata["id"] == "torch_ic_f1score_5355e06b"


@pytest.mark.parametrize(
    "make",
    [
        lambda: MulticlassAccuracy(num_classes=C, average="micro"),
        lambda: MulticlassAccuracy(num_classes=C, average="macro"),
        lambda: MulticlassF1Score(num_classes=C, average="macro"),
        lambda: MulticlassF1Score(num_classes=C, average="weighted"),
        lambda: MulticlassConfusionMatrix(num_classes=C),
    ],
)
def test_score_vectors_give_the_same_result_as_labels(make, sample) -> None:
    """Top-1 metrics agree whichever way predictions are passed, including on tied rows."""
    y, _, probs = sample
    tied = np.full((4, C), 1.0 / C)
    tied[1, [2, 5]] = 0.4
    scores = np.concatenate([probs, tied])
    labels = np.concatenate([y, [0, 5, 3, 7]])
    results = []
    for preds_as in ("labels", "scores"):
        metric = TorchICMulticlassMetric(make(), "value", metric_id="x", preds_as=preds_as)
        onehot = np.eye(C)[labels]
        metric.update(list(scores), list(onehot))
        results.append(metric.compute()["value"])
    torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)


# --------------------------------------------------------------------------- #
# Parity with scikit-learn
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("factory", "average", "reference"),
    [
        (accuracy_multiclass_torch_metric_factory, "micro", lambda y, p: skm.accuracy_score(y, p)),
        (
            accuracy_multiclass_torch_metric_factory,
            "macro",
            lambda y, p: skm.recall_score(y, p, average="macro", zero_division=0),
        ),
        (
            f1score_multiclass_torch_metric_factory,
            "macro",
            lambda y, p: skm.f1_score(y, p, average="macro", zero_division=0),
        ),
        (
            f1score_multiclass_torch_metric_factory,
            "weighted",
            lambda y, p: skm.f1_score(y, p, average="weighted", zero_division=0),
        ),
        *[
            (factory, average, lambda y, p, fn=fn, average=average: fn(y, p, average=average, zero_division=0))
            for factory, fn in (
                (precision_multiclass_torch_metric_factory, skm.precision_score),
                (recall_multiclass_torch_metric_factory, skm.recall_score),
            )
            for average in ("micro", "macro", "weighted")
        ],
    ],
)
def test_matches_scikit_learn(factory, average, reference, sample) -> None:
    y, _, probs = sample
    assert _run(factory(C, average), y, probs) == pytest.approx(reference(y, probs.argmax(1)), abs=TOL)


def test_macro_leaves_out_classes_absent_from_targets_and_predictions(sample) -> None:
    """Class 12 is neither a target nor a prediction, so it is not averaged in as 0."""
    y, _, probs = sample
    yhat = probs.argmax(1)
    got = _run(precision_multiclass_torch_metric_factory(C), y, probs)
    with_class_12 = skm.precision_score(y, yhat, average="macro", zero_division=0, labels=list(range(C)))
    assert got != pytest.approx(with_class_12, abs=1e-3)


@pytest.mark.parametrize("k", [1, 3, 5])
@pytest.mark.parametrize("scores", ["probs", "logits"])
def test_topk_matches_scikit_learn(k, scores, sample) -> None:
    y, logits, probs = sample
    values = probs if scores == "probs" else logits
    got = _run(topk_accuracy_multiclass_torch_metric_factory(C, k=k), y, values)
    assert got == pytest.approx(skm.top_k_accuracy_score(y, probs, k=k, labels=list(range(C))), abs=TOL)


@pytest.mark.parametrize("average", ["micro", "macro", "weighted"])
def test_top1_equals_accuracy(average, sample) -> None:
    y, _, probs = sample
    top1 = _run(topk_accuracy_multiclass_torch_metric_factory(C, k=1, average=average), y, probs)
    assert top1 == _run(accuracy_multiclass_torch_metric_factory(C, average), y, probs)


def test_topk_with_one_image_per_batch(sample) -> None:
    """CheckMAITE's default batch size is 1; torchmetrics 1.6.1-1.6.3 crash on it (excluded in pyproject.toml)."""
    y, _, probs = sample
    one_at_a_time = _run(topk_accuracy_multiclass_torch_metric_factory(C, k=3), y, probs, batch_size=1)
    assert one_at_a_time == _run(topk_accuracy_multiclass_torch_metric_factory(C, k=3), y, probs)


def test_topk_grows_with_k(sample) -> None:
    y, _, probs = sample
    values = [_run(topk_accuracy_multiclass_torch_metric_factory(C, k=k), y, probs) for k in (1, 2, 5, 12)]
    assert values == sorted(values)
    assert values[-1] < 1.0


def test_new_factories_with_maite_evaluate(fake_ic_dataset_default, fake_ic_model_default) -> None:
    targets = [int(np.argmax(fake_ic_dataset_default[i][1])) for i in range(len(fake_ic_dataset_default))]
    preds = fake_ic_model_default([fake_ic_dataset_default[i][0] for i in range(len(fake_ic_dataset_default))])
    scores = np.stack([np.asarray(p) for p in preds])
    yhat = scores.argmax(1)
    for metric, key, expected in (
        (
            precision_multiclass_torch_metric_factory(10),
            "precision",
            skm.precision_score(targets, yhat, average="macro", zero_division=0),
        ),
        (
            recall_multiclass_torch_metric_factory(10),
            "recall",
            skm.recall_score(targets, yhat, average="macro", zero_division=0),
        ),
        (
            topk_accuracy_multiclass_torch_metric_factory(10, k=2),
            "top_k_accuracy",
            skm.top_k_accuracy_score(targets, scores, k=2, labels=list(range(10))),
        ),
    ):
        results, _, _ = evaluate(dataset=fake_ic_dataset_default, model=fake_ic_model_default, metric=metric)
        assert float(results[key]) == pytest.approx(expected, abs=TOL)


# --------------------------------------------------------------------------- #
# Metrics that need every class's score (future AUROC and calibration factories)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "make",
    [
        lambda: MulticlassAUROC(num_classes=C),
        lambda: MulticlassAveragePrecision(num_classes=C),
        lambda: MulticlassCalibrationError(num_classes=C),
        lambda: MulticlassAccuracy(num_classes=C, top_k=3),
    ],
)
def test_score_metrics_receive_full_score_vectors(make, sample) -> None:
    y, _, probs = sample
    wrapped = TorchICMulticlassMetric(make(), "value", metric_id="x", preds_as="scores")
    got = _run(wrapped, y, probs)
    direct = make()
    direct.update(torch.tensor(probs), torch.tensor(y))
    assert got == pytest.approx(float(direct.compute()), abs=TOL)


@pytest.mark.parametrize(
    "make",
    [
        lambda: MulticlassAUROC(num_classes=C),
        lambda: MulticlassAveragePrecision(num_classes=C),
        lambda: MulticlassROC(num_classes=C),
        lambda: MulticlassCalibrationError(num_classes=C),
        lambda: MulticlassHingeLoss(num_classes=C),
    ],
)
def test_metrics_that_read_probabilities_reject_logits(make, sample) -> None:
    """torchmetrics softmaxes a batch only if some value is outside [0, 1], so logits would depend on batching."""
    y, logits, probs = sample
    metric = TorchICMulticlassMetric(make(), "value", metric_id="x", preds_as="scores")
    onehot = list(np.eye(C)[y[:4]])
    with pytest.raises(MetricInputDataError, match=r"preds\[0\] is not a probability vector"):
        metric.update(list(logits[:4]), onehot)
    # Values in [0, 1] that do not sum to 1, such as per-class sigmoids, are not probabilities either.
    sigmoid = 1 / (1 + np.exp(-logits[:4]))
    with pytest.raises(MetricInputDataError, match="not a probability vector"):
        metric.update(list(sigmoid), onehot)
    with pytest.raises(MetricInputDataError, match="before any images"):
        metric.compute()  # neither rejected batch was counted
    metric.update(list(probs[:4]), onehot)


@pytest.mark.parametrize("batch_size", [1, 7, 600])
def test_auroc_does_not_depend_on_batching(batch_size, sample) -> None:
    y, _, probs = sample
    metric = TorchICMulticlassMetric(MulticlassAUROC(num_classes=C), "auroc", metric_id="x", preds_as="scores")
    reference = MulticlassAUROC(num_classes=C)
    reference.update(torch.tensor(probs), torch.tensor(y))
    assert _run(metric, y, probs, batch_size=batch_size) == pytest.approx(float(reference.compute()), abs=TOL)


def test_auroc_matches_scikit_learn() -> None:
    rng = np.random.default_rng(1)
    classes = 5
    y = np.arange(200) % classes  # every class is a target
    probs = torch.softmax(torch.tensor(rng.normal(size=(200, classes)) + 1.5 * np.eye(classes)[y]), 1).numpy()
    metric = TorchICMulticlassMetric(MulticlassAUROC(num_classes=classes), "auroc", metric_id="x", preds_as="scores")
    assert _run(metric, y, probs) == pytest.approx(skm.roc_auc_score(y, probs, multi_class="ovr"), abs=TOL)


@pytest.mark.parametrize(
    "metric",
    [
        MulticlassAUROC(num_classes=C),
        MulticlassCalibrationError(num_classes=C),
        MulticlassAccuracy(num_classes=C, top_k=3),
    ],
)
def test_labels_mode_rejects_metrics_that_need_scores(metric) -> None:
    with pytest.raises(InvalidMetricTypeError, match="preds_as='scores'"):
        TorchICMulticlassMetric(metric, "value", metric_id="x")


@pytest.mark.parametrize(
    "metric",
    [
        MultilabelAccuracy(num_labels=C),
        BinaryAccuracy(),
        object(),
        skm.accuracy_score,
    ],
)
@pytest.mark.parametrize("preds_as", ["labels", "scores"])
def test_rejects_non_multiclass_metrics(metric, preds_as) -> None:
    with pytest.raises(InvalidMetricTypeError, match="not a torchmetrics multiclass metric"):
        TorchICMulticlassMetric(metric, "value", metric_id="x", preds_as=preds_as)


def test_rejects_unknown_preds_as() -> None:
    with pytest.raises(ValueError, match="preds_as"):
        TorchICMulticlassMetric(MulticlassAccuracy(num_classes=C), "value", metric_id="x", preds_as="probs")  # type: ignore[arg-type]


@pytest.mark.parametrize("preds", [np.eye(4, dtype=np.int64), np.eye(4, dtype=bool)])
def test_scores_mode_accepts_integer_and_boolean_scores(preds) -> None:
    metric = topk_accuracy_multiclass_torch_metric_factory(4, k=1)
    metric.update(list(preds), list(np.eye(4)))
    assert float(metric.compute()["top_k_accuracy"]) == 1.0


# --------------------------------------------------------------------------- #
# Factory arguments and ids
# --------------------------------------------------------------------------- #

NEW_FACTORIES = {
    precision_multiclass_torch_metric_factory: ("precision", "torch_ic_precision_", "macro"),
    recall_multiclass_torch_metric_factory: ("recall", "torch_ic_recall_", "macro"),
    topk_accuracy_multiclass_torch_metric_factory: ("top_k_accuracy", "torch_ic_topk_accuracy_", "micro"),
}


@pytest.mark.parametrize("factory", list(NEW_FACTORIES))
def test_new_factory_defaults(factory) -> None:
    key, prefix, average = NEW_FACTORIES[factory]
    metric = factory(C)
    assert metric.return_key == key
    assert metric.metadata["id"].startswith(prefix)
    assert metric._ic_metric.average == average
    assert metric._ic_metric.num_classes == C


def test_topk_defaults() -> None:
    metric = topk_accuracy_multiclass_torch_metric_factory(C)
    assert metric._ic_metric.top_k == 5
    assert metric.preds_as == "scores"


def test_every_argument_changes_the_id() -> None:
    ids = [
        precision_multiclass_torch_metric_factory(C).metadata["id"],
        precision_multiclass_torch_metric_factory(C + 1).metadata["id"],
        precision_multiclass_torch_metric_factory(C, "weighted").metadata["id"],
        recall_multiclass_torch_metric_factory(C).metadata["id"],
        recall_multiclass_torch_metric_factory(C + 1).metadata["id"],
        recall_multiclass_torch_metric_factory(C, "weighted").metadata["id"],
        topk_accuracy_multiclass_torch_metric_factory(C).metadata["id"],
        topk_accuracy_multiclass_torch_metric_factory(C + 1).metadata["id"],
        topk_accuracy_multiclass_torch_metric_factory(C, k=3).metadata["id"],
        topk_accuracy_multiclass_torch_metric_factory(C, average="macro").metadata["id"],
    ]
    assert len(set(ids)) == len(ids)
    assert (
        topk_accuracy_multiclass_torch_metric_factory(C).metadata["id"]
        == (topk_accuracy_multiclass_torch_metric_factory(C, k=5, average="micro").metadata["id"])
    )


FIVE_FACTORIES = [
    accuracy_multiclass_torch_metric_factory,
    f1score_multiclass_torch_metric_factory,
    precision_multiclass_torch_metric_factory,
    recall_multiclass_torch_metric_factory,
    topk_accuracy_multiclass_torch_metric_factory,
]


@pytest.mark.parametrize("factory", FIVE_FACTORIES)
@pytest.mark.parametrize("num_classes", [1, 0, True, 3.0, "3"])
def test_rejects_bad_num_classes(factory, num_classes) -> None:
    with pytest.raises(ValueError, match="num_classes"):
        factory(num_classes)


@pytest.mark.parametrize("factory", FIVE_FACTORIES)
@pytest.mark.parametrize("average", ["none", "samples", None])
def test_rejects_bad_average(factory, average) -> None:
    with pytest.raises(ValueError, match="average"):
        factory(C, average=average)


@pytest.mark.parametrize("k", [0, -1, C, C + 1, True, 2.0])
def test_topk_rejects_bad_k(k) -> None:
    with pytest.raises(ValueError, match="k must be"):
        topk_accuracy_multiclass_torch_metric_factory(C, k=k)


# --------------------------------------------------------------------------- #
# Input contract
# --------------------------------------------------------------------------- #

ALL_FACTORIES = [
    accuracy_multiclass_torch_metric_factory,
    f1score_multiclass_torch_metric_factory,
    precision_multiclass_torch_metric_factory,
    recall_multiclass_torch_metric_factory,
    lambda num_classes: topk_accuracy_multiclass_torch_metric_factory(num_classes, k=2),
]
GOOD = [0.7, 0.2, 0.1]
ONE_HOT = [1.0, 0.0, 0.0]


@pytest.mark.parametrize("factory", ALL_FACTORIES)
@pytest.mark.parametrize(
    ("preds", "targets", "match"),
    [
        ([GOOD, GOOD], [ONE_HOT], "not of equal length"),
        ([[0.7, 0.2]], [ONE_HOT], r"preds\[0\] shape: got \(2,\)"),
        ([[GOOD]], [ONE_HOT], r"preds\[0\] shape: got \(1, 3\)"),
        ([GOOD], [[1, 0]], r"targets\[0\] shape: got \(2,\)"),
        ([[0.7, float("nan"), 0.1]], [ONE_HOT], r"preds\[0\] contains NaN or infinite"),
        ([[0.7, float("inf"), 0.1]], [ONE_HOT], r"preds\[0\] contains NaN or infinite"),
        ([GOOD], [[float("nan"), 1.0, 0.0]], r"targets\[0\] contains NaN or infinite"),
        ([GOOD], [[0.0, 0.0, 0.0]], r"targets\[0\] has no single highest value"),
        ([GOOD], [[0.5, 0.5, 0.0]], r"targets\[0\] has no single highest value"),
        ([["a", "b", "c"]], [ONE_HOT], r"preds\[0\] is not an array of numbers"),
        ([np.array([1, 2, 3], dtype=np.complex64)], [ONE_HOT], r"preds\[0\] has complex values"),
    ],
)
def test_rejects_malformed_batches(factory, preds, targets, match) -> None:
    metric = factory(3)
    with pytest.raises(MetricInputDataError, match=match):
        metric.update(preds, targets)


@pytest.mark.parametrize("factory", ALL_FACTORIES)
def test_a_rejected_batch_is_not_counted(factory) -> None:
    good, bad = factory(3), factory(3)
    batch = ([GOOD, [0.1, 0.8, 0.1]], [ONE_HOT, [0.0, 1.0, 0.0]])
    good.update(*batch)
    bad.update(*batch)
    with pytest.raises(MetricInputDataError):
        bad.update([GOOD, GOOD], [ONE_HOT, [0.0, 0.0, 0.0]])
    assert bad.compute() == good.compute()


def test_soft_targets_and_tied_predictions_are_accepted() -> None:
    metric = accuracy_multiclass_torch_metric_factory(3)
    metric.update([[0.5, 0.5, 0.0], [0.2, 0.3, 0.5]], [[0.9, 0.05, 0.05], [0.1, 0.1, 0.8]])
    assert float(metric.compute()["accuracy"]) == 1.0  # a tie goes to the first class


def test_empty_batch_is_a_no_op() -> None:
    metric = accuracy_multiclass_torch_metric_factory(3)
    metric.update([], [])
    metric.update([GOOD], [ONE_HOT])
    assert float(metric.compute()["accuracy"]) == 1.0


def test_compute_with_no_images_raises() -> None:
    """torchmetrics would return 0 with only a warning; an evaluation with no data must fail instead."""
    metric = accuracy_multiclass_torch_metric_factory(3)
    with pytest.raises(MetricInputDataError, match="before any images"):
        metric.compute()
    metric.update([], [])
    with pytest.raises(MetricInputDataError, match="before any images"):
        metric.compute()
    metric.update([GOOD], [ONE_HOT])
    metric.reset()
    with pytest.raises(MetricInputDataError, match="before any images"):
        metric.compute()


@pytest.mark.parametrize("factory", ALL_FACTORIES)
def test_evaluate_from_predictions_with_no_data_raises(factory) -> None:
    with pytest.raises(MetricInputDataError, match="before any images"):
        evaluate_from_predictions(metric=factory(3), pred_batches=[[]], target_batches=[[]], metadata_batches=[[]])


@pytest.mark.skipif(
    not (torch.cuda.is_available() or torch.backends.mps.is_available()), reason="needs a GPU or Apple Silicon"
)
@pytest.mark.parametrize("factory", ALL_FACTORIES)
def test_predictions_on_another_device_are_moved_to_the_metric(factory) -> None:
    device = "cuda" if torch.cuda.is_available() else "mps"
    on_cpu, mixed = factory(3), factory(3)
    batch = [GOOD, [0.1, 0.8, 0.1]], [ONE_HOT, [0.0, 1.0, 0.0]]
    on_cpu.update(*batch)
    mixed.update([torch.tensor(p, device=device) for p in batch[0]], batch[1])
    assert mixed.compute() == on_cpu.compute()


def test_reset() -> None:
    metric = topk_accuracy_multiclass_torch_metric_factory(3, k=1)
    metric.update([GOOD], [[0.0, 1.0, 0.0]])
    metric.reset()
    metric.update([GOOD], [ONE_HOT])
    assert float(metric.compute()["top_k_accuracy"]) == 1.0
