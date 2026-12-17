"""Metrics for multiclass image classification (IC).

Every factory here returns a :class:`TorchICMulticlassMetric`, a MAITE wrapper
around a torchmetrics multiclass metric.

Inputs
------
MAITE hands the metric one prediction and one target per image. Both must be
1-D vectors of length ``num_classes`` with finite numbers:

- **Targets** are one-hot vectors, or score vectors with a single highest
  value. The target class is the position of that value. A target with no
  single highest value, such as all zeros or two tied classes, is rejected.
- **Predictions** are class scores. They may be probabilities or logits: the
  factories here only rank the scores, so they need not sum to 1. Ties are
  allowed. The predicted class is the first position of the highest score.
  Metrics that read the scores as probabilities, such as AUROC and calibration
  error, require probabilities (see :class:`TorchICMulticlassMetric`).

A batch with a wrong shape, NaN or infinite values, or predictions and targets
of different lengths raises :class:`MetricInputDataError` and is not counted.
Predictions and targets are moved to the metric's device.
"""

from collections.abc import Sequence
from typing import Any, Literal

import torch
from maite.protocols import MetricMetadata
from maite.protocols import image_classification as ic
from torchmetrics import Accuracy, F1Score, Precision, Recall
from torchmetrics import Metric as TorchMetric
from torchmetrics.classification import (
    MulticlassCalibrationError,
    MulticlassConfusionMatrix,
    MulticlassHingeLoss,
    MulticlassPrecisionRecallCurve,
)
from torchmetrics.classification.stat_scores import MulticlassStatScores

from checkmaite.core._utils import id_hash

__all__: list[str] = [
    "InvalidMetricTypeError",
    "MetricInputDataError",
    "TorchICMulticlassMetric",
    "accuracy_multiclass_torch_metric_factory",
    "f1score_multiclass_torch_metric_factory",
    "precision_multiclass_torch_metric_factory",
    "recall_multiclass_torch_metric_factory",
    "topk_accuracy_multiclass_torch_metric_factory",
]

Average = Literal["micro", "macro", "weighted"]
_AVERAGES: tuple[str, ...] = ("micro", "macro", "weighted")

#: torchmetrics metrics that apply softmax to a whole batch whenever any of its
#: values is outside [0, 1]. Given logits, a batch of values that all happen to
#: lie in [0, 1] is left alone, so the result would depend on how images are
#: batched. These metrics are therefore given probabilities only.
#: ``MulticlassPrecisionRecallCurve`` covers AUROC, average precision, ROC and
#: the other curve-based metrics, which subclass it.
_NEEDS_PROBABILITIES = (MulticlassPrecisionRecallCurve, MulticlassCalibrationError, MulticlassHingeLoss)

#: How far a row of probabilities may sum from 1, for rounding in low precision.
_PROBABILITY_SUM_TOL = 1e-3


class MetricInputDataError(Exception):
    """A batch of predictions or targets does not meet the metric's input contract."""


class InvalidMetricTypeError(Exception):
    """The wrapped torchmetrics object is not a multiclass metric this wrapper can feed."""


def _as_vectors(
    batch: Sequence[ic.TargetType],
    *,
    batch_name: str,
    num_classes: int,
) -> list[torch.Tensor]:
    """Convert each item to a 1-D tensor of ``num_classes`` finite numbers."""
    tensors = []
    for index, item in enumerate(batch):
        where = f"{batch_name}[{index}]"
        try:
            tensor = torch.as_tensor(item)
        except (TypeError, ValueError, RuntimeError) as error:
            raise MetricInputDataError(f"{where} is not an array of numbers: {error}") from error
        if tensor.ndim != 1 or tensor.shape[0] != num_classes:
            raise MetricInputDataError(
                f"Invalid {where} shape: got {tuple(tensor.shape)}, "
                f"expected ({num_classes},) for multiclass image classification."
            )
        if tensor.dtype == torch.bool:
            tensor = tensor.to(torch.uint8)
        elif tensor.is_complex():
            raise MetricInputDataError(f"{where} has complex values; expected real numbers.")
        elif tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise MetricInputDataError(f"{where} contains NaN or infinite values.")
        tensors.append(tensor)
    return tensors


def _check_single_maximum(targets: Sequence[torch.Tensor]) -> None:
    """Reject target rows whose class is ambiguous, such as all zeros."""
    for index, target in enumerate(targets):
        if int((target == target.max()).sum()) != 1:
            raise MetricInputDataError(
                f"targets[{index}] has no single highest value (got {target.tolist()}); each target must be "
                "one-hot or have exactly one class with the highest score."
            )


def _check_probabilities(preds: torch.Tensor) -> None:
    """Reject score rows that are not probabilities: values in [0, 1] summing to 1."""
    outside = ((preds < 0) | (preds > 1)).any(1)
    off_sum = (preds.double().sum(1) - 1).abs() > _PROBABILITY_SUM_TOL
    bad = torch.nonzero(outside | off_sum).flatten()
    if len(bad):
        index = int(bad[0])
        raise MetricInputDataError(
            f"preds[{index}] is not a probability vector (got {preds[index].tolist()}); this metric needs "
            "probabilities, values in [0, 1] that sum to 1. Apply softmax to logits first."
        )


def _takes_labels(metric: TorchMetric) -> bool:
    """Whether the metric gives correct results from one predicted class per image."""
    if isinstance(metric, MulticlassConfusionMatrix):
        return True
    return isinstance(metric, MulticlassStatScores) and getattr(metric, "top_k", 1) == 1


class TorchICMulticlassMetric(ic.Metric):
    """A MAITE-compliant wrapper for multiclass image classification metrics from torchmetrics.

    It converts MAITE batches, one score vector per image, into the tensors a
    torchmetrics multiclass metric expects. Each image belongs to exactly one
    of two or more classes. Multilabel and binary metrics are not supported.

    Targets are always reduced to class indices, the position of each target's
    highest value. Predictions are passed in one of two ways:

    - ``preds_as="labels"`` (default): reduced to class indices too, the first
      position of each prediction's highest score. Use it for metrics that only
      compare one predicted class per image, such as accuracy, precision,
      recall, F1 and the confusion matrix.
    - ``preds_as="scores"``: passed as an ``(N, num_classes)`` tensor of scores.
      Use it for metrics that need every class's score, such as top-k accuracy,
      AUROC, ROC and calibration error. Integer and boolean scores are converted
      to floating point.

    AUROC, average precision, ROC and the other curve-based metrics,
    calibration error and hinge loss need probabilities: every prediction must
    have values in [0, 1] that sum to 1 (within 1e-3). torchmetrics would
    otherwise apply softmax to a batch only if some value in it is outside
    [0, 1], so logits would give results that depend on how images are batched.
    Other metrics, such as top-k accuracy, accept logits.

    Predictions and targets are moved to the wrapped metric's device, so a
    model may return them on another device. ``compute()`` raises
    :class:`MetricInputDataError` if no image was added.

    The input contract is described in :mod:`checkmaite.metrics.image_classification`.

    Parameters
    ----------
    ic_metric : torchmetrics.Metric
        The torchmetrics multiclass metric to wrap, such as ``MulticlassAccuracy``
        or ``MulticlassAUROC``. It must have an integer ``num_classes`` of at
        least 2.
    return_key : str
        The key of the result in the dictionary ``compute()`` returns.
    metric_id : str
        The ID for the metric metadata. It should change whenever the metric's
        settings change.
    preds_as : {"labels", "scores"}, optional
        How predictions reach the metric, by default ``"labels"``.

    Raises
    ------
    InvalidMetricTypeError
        If the metric is not a torchmetrics multiclass metric, or needs score
        vectors but ``preds_as`` is ``"labels"``.
    ValueError
        If ``preds_as`` is not ``"labels"`` or ``"scores"``.
    """

    def __init__(
        self,
        ic_metric: TorchMetric,
        return_key: str,
        *,
        metric_id: str,
        preds_as: Literal["labels", "scores"] = "labels",
    ) -> None:
        num_classes = getattr(ic_metric, "num_classes", None)
        if (
            not isinstance(ic_metric, TorchMetric)
            or not isinstance(num_classes, int)
            or isinstance(num_classes, bool)
            or num_classes < 2
        ):
            raise InvalidMetricTypeError(
                f"{type(ic_metric).__name__} is not a torchmetrics multiclass metric: expected a "
                "torchmetrics Metric with an integer num_classes of at least 2, such as MulticlassAccuracy "
                "or MulticlassAUROC. Multilabel and binary metrics are not supported."
            )
        if preds_as not in ("labels", "scores"):
            raise ValueError(f"preds_as must be 'labels' or 'scores', got {preds_as!r}.")
        if preds_as == "labels" and not _takes_labels(ic_metric):
            raise InvalidMetricTypeError(
                f"{type(ic_metric).__name__} needs every class's score, not one predicted class per image. "
                "Pass preds_as='scores'."
            )
        self._ic_metric: TorchMetric = ic_metric
        self._num_classes: int = num_classes
        self._needs_probabilities: bool = isinstance(ic_metric, _NEEDS_PROBABILITIES)
        self._n_samples: int = 0
        self.return_key: str = return_key
        self.preds_as: Literal["labels", "scores"] = preds_as
        self.metadata = MetricMetadata(id=metric_id)

    def update(
        self,
        preds: Sequence[ic.TargetType],
        targets: Sequence[ic.TargetType],
        metadatas: Sequence[ic.DatumMetadataType] = [],  # noqa: ARG002
    ) -> None:
        """Add a batch of predictions and targets to the metric.

        Parameters
        ----------
        preds : Sequence[ic.TargetType]
            One score vector of length ``num_classes`` per image.
        targets : Sequence[ic.TargetType]
            One target vector of length ``num_classes`` per image, one-hot or
            with a single highest value.

        Raises
        ------
        MetricInputDataError
            If the batch breaks the input contract: predictions and targets of
            different lengths, a vector of the wrong shape, NaN or infinite
            values, a target without a single highest value, or, for metrics
            that need probabilities, a prediction that is not one. Nothing from
            the batch is counted.
        """
        if len(preds) != len(targets):
            raise MetricInputDataError(
                f"Prediction and target batches are not of equal length: "
                f"{len(preds)} predictions and {len(targets)} targets."
            )
        if len(preds) == 0:
            return

        pred_vectors = _as_vectors(preds, batch_name="preds", num_classes=self._num_classes)
        target_vectors = _as_vectors(targets, batch_name="targets", num_classes=self._num_classes)
        _check_single_maximum(target_vectors)

        device = self._ic_metric.device
        target_labels = torch.stack(target_vectors).argmax(1).to(device)
        pred_scores = torch.stack(pred_vectors).to(device)
        if self.preds_as == "labels":
            self._ic_metric.update(pred_scores.argmax(1), target_labels)
        else:
            if not pred_scores.is_floating_point():
                pred_scores = pred_scores.to(torch.get_default_dtype())
            if self._needs_probabilities:
                _check_probabilities(pred_scores)
            self._ic_metric.update(pred_scores, target_labels)
        self._n_samples += len(preds)

    def compute(self) -> dict[str, Any]:
        """Compute the metric over every batch added since the last reset.

        Returns
        -------
        dict[str, Any]
            The metric value under ``return_key``: a scalar tensor for the
            factories here, or whatever the wrapped metric returns, such as a
            matrix for a confusion matrix or a tuple of curves for ROC.

        Raises
        ------
        MetricInputDataError
            If no image has been added since the last reset.
        """
        if self._n_samples == 0:
            raise MetricInputDataError(
                "compute() called before any images were added via update(); the metric is undefined with no data."
            )
        return {self.return_key: self._ic_metric.compute()}

    def reset(self) -> None:
        """Forget every batch added so far."""
        self._ic_metric.reset()
        self._n_samples = 0


def _check_num_classes(num_classes: int) -> None:
    if not isinstance(num_classes, int) or isinstance(num_classes, bool) or num_classes < 2:
        raise ValueError(f"num_classes must be an integer of at least 2, got {num_classes!r}.")


def _check_average(average: str) -> None:
    if average not in _AVERAGES:
        raise ValueError(f"average must be one of {', '.join(map(repr, _AVERAGES))}, got {average!r}.")


def accuracy_multiclass_torch_metric_factory(
    num_classes: int,
    average: Average = "micro",
) -> TorchICMulticlassMetric:
    """Create a MAITE-compliant wrapper of the multiclass Accuracy TorchMetric.

    ``compute()`` returns ``accuracy``. Predictions and targets follow the
    contract in :mod:`checkmaite.metrics.image_classification`.

    Parameters
    ----------
    num_classes : int
        Number of classes (e.g. Dog, Cat, Fish...) in the IC task.
    average : Literal["micro", "macro", "weighted"], optional
        Type of average to be taken, by default "micro".
        In short, 'micro' averages in the context of Accuracy refers to the
        simple calculation of "number of correct classifications over total
        attempts", while both 'macro' and 'weighted' adjust the statistic
        to consider the per-class distribution of targets in the test data.
        'macro' accuracy is the mean recall over classes; like torchmetrics, it
        leaves out classes that appear in neither the targets nor the
        predictions. It is not scikit-learn's ``balanced_accuracy_score``, which
        also leaves out classes that are only predicted.

        TorchMetrics' Accuracy also accepts ``average="none"``, which returns one
        value per class instead of a single number; this factory rejects it.
        ``multidim_average`` is not a parameter (it is always "global").

    Returns
    -------
    TorchICMulticlassMetric
        A MAITE-compliant metric object.

    Raises
    ------
    ValueError
        If ``num_classes`` is not an integer of at least 2, or ``average`` is
        not one of the values above.
    """
    _check_num_classes(num_classes)
    _check_average(average)
    _tm_accuracy = Accuracy(task="multiclass", num_classes=num_classes, average=average)

    return TorchICMulticlassMetric(
        _tm_accuracy,
        return_key="accuracy",
        metric_id=f"torch_ic_accuracy_{id_hash(num_classes=num_classes, average=average)}",
    )


def f1score_multiclass_torch_metric_factory(
    num_classes: int,
    average: Average = "macro",
) -> TorchICMulticlassMetric:
    """Create a MAITE-compliant wrapper of the multiclass F1Score TorchMetric.

    ``compute()`` returns ``f1_score``. Predictions and targets follow the
    contract in :mod:`checkmaite.metrics.image_classification`.

    Parameters
    ----------
    num_classes : int
        Number of classes (e.g. Dog, Cat, Fish...) in the IC task.
    average : Literal["micro", "macro", "weighted"], optional
        Type of average to be taken, by default "macro".
        Average type 'macro' in the context of F1Score refers to calculating
        the per-class F1 score statistics rather than averaging their results.
        As F1 score is already a derivation of precision and recall
        (statistics which are inherently class-based), we consider 'macro'
        averaging to be the natural default for F1 Score. (TorchMetrics
        does the same.)

        TorchMetrics' F1Score also accepts ``average="none"``, which returns one
        value per class instead of a single number; this factory rejects it.
        ``multidim_average`` is not a parameter (it is always "global").

    Returns
    -------
    TorchICMulticlassMetric
        A MAITE-compliant metric object.

    Raises
    ------
    ValueError
        If ``num_classes`` is not an integer of at least 2, or ``average`` is
        not one of the values above.
    """
    _check_num_classes(num_classes)
    _check_average(average)
    _tm_f1score = F1Score(task="multiclass", num_classes=num_classes, average=average)
    return TorchICMulticlassMetric(
        _tm_f1score,
        return_key="f1_score",
        metric_id=f"torch_ic_f1score_{id_hash(num_classes=num_classes, average=average)}",
    )


def precision_multiclass_torch_metric_factory(
    num_classes: int,
    average: Average = "macro",
) -> TorchICMulticlassMetric:
    """Create a MAITE-compliant wrapper of the multiclass Precision TorchMetric.

    Precision is the share of images predicted as a class that really belong
    to it. ``compute()`` returns ``precision``. Predictions and targets follow
    the contract in :mod:`checkmaite.metrics.image_classification`.

    Parameters
    ----------
    num_classes : int
        Number of classes in the IC task, at least 2.
    average : Literal["micro", "macro", "weighted"], optional
        How per-class precision is combined, by default "macro":

        - ``"macro"``: the plain mean over classes, so rare classes count as much
          as common ones. A class that is never predicted has precision 0.
          Classes that appear in neither the targets nor the predictions are
          left out. This matches scikit-learn's
          ``precision_score(average="macro", zero_division=0)``.
        - ``"weighted"``: the mean weighted by each class's number of targets.
        - ``"micro"``: correct predictions over all images, which equals micro
          accuracy for single-label data.

    Returns
    -------
    TorchICMulticlassMetric
        A MAITE-compliant metric object.

    Raises
    ------
    ValueError
        If ``num_classes`` is not an integer of at least 2, or ``average`` is
        not one of the values above.
    """
    _check_num_classes(num_classes)
    _check_average(average)
    return TorchICMulticlassMetric(
        Precision(task="multiclass", num_classes=num_classes, average=average),
        return_key="precision",
        metric_id=f"torch_ic_precision_{id_hash(num_classes=num_classes, average=average)}",
    )


def recall_multiclass_torch_metric_factory(
    num_classes: int,
    average: Average = "macro",
) -> TorchICMulticlassMetric:
    """Create a MAITE-compliant wrapper of the multiclass Recall TorchMetric.

    Recall is the share of images of a class that are predicted as that class.
    ``compute()`` returns ``recall``. Predictions and targets follow the
    contract in :mod:`checkmaite.metrics.image_classification`.

    Parameters
    ----------
    num_classes : int
        Number of classes in the IC task, at least 2.
    average : Literal["micro", "macro", "weighted"], optional
        How per-class recall is combined, by default "macro":

        - ``"macro"``: the plain mean over classes, so rare classes count as much
          as common ones. A class that is predicted but never a target has
          recall 0. Classes that appear in neither the targets nor the
          predictions are left out. This matches scikit-learn's
          ``recall_score(average="macro", zero_division=0)``, and equals
          ``accuracy_multiclass_torch_metric_factory(average="macro")``.
        - ``"weighted"``: the mean weighted by each class's number of targets.
        - ``"micro"``: correct predictions over all images, which equals micro
          accuracy for single-label data.

    Returns
    -------
    TorchICMulticlassMetric
        A MAITE-compliant metric object.

    Raises
    ------
    ValueError
        If ``num_classes`` is not an integer of at least 2, or ``average`` is
        not one of the values above.
    """
    _check_num_classes(num_classes)
    _check_average(average)
    return TorchICMulticlassMetric(
        Recall(task="multiclass", num_classes=num_classes, average=average),
        return_key="recall",
        metric_id=f"torch_ic_recall_{id_hash(num_classes=num_classes, average=average)}",
    )


def topk_accuracy_multiclass_torch_metric_factory(
    num_classes: int,
    k: int = 5,
    average: Average = "micro",
) -> TorchICMulticlassMetric:
    """Create a MAITE-compliant wrapper of the multiclass Accuracy TorchMetric with ``top_k``.

    Top-k accuracy is how often the true class is among the model's ``k``
    highest scores. It is useful when there are many similar classes. With
    ``k=1`` it equals ordinary accuracy. ``compute()`` returns
    ``top_k_accuracy``.

    Predictions are passed to the metric as full score vectors, so every class
    needs a score; probabilities and logits give the same result. Scores tied
    at the k-th place are broken by ``torch.topk``, so avoid ties if the
    result must not depend on them. Targets follow the contract in
    :mod:`checkmaite.metrics.image_classification`.

    Parameters
    ----------
    num_classes : int
        Number of classes in the IC task, at least 2.
    k : int, optional
        How many of the highest scores count, by default 5. It must be at least
        1 and less than ``num_classes``: with ``k = num_classes`` every image
        counts as correct.
    average : Literal["micro", "macro", "weighted"], optional
        How the result is combined, by default "micro": the share of all images
        whose true class is in the top k, as scikit-learn's
        ``top_k_accuracy_score`` reports. ``"macro"`` takes the mean of that
        share over classes, and ``"weighted"`` weights it by each class's
        number of targets.

    Returns
    -------
    TorchICMulticlassMetric
        A MAITE-compliant metric object.

    Raises
    ------
    ValueError
        If ``num_classes`` is not an integer of at least 2, ``k`` is not an
        integer from 1 to ``num_classes - 1``, or ``average`` is not one of the
        values above.
    """
    _check_num_classes(num_classes)
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k < num_classes:
        raise ValueError(f"k must be an integer from 1 to num_classes - 1 ({num_classes - 1}), got {k!r}.")
    _check_average(average)
    return TorchICMulticlassMetric(
        Accuracy(task="multiclass", num_classes=num_classes, top_k=k, average=average),
        return_key="top_k_accuracy",
        metric_id=f"torch_ic_topk_accuracy_{id_hash(num_classes=num_classes, k=k, average=average)}",
        preds_as="scores",
    )
