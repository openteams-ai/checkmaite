"""Per-example results of image-classification MAITE Evaluation: one row per image.

See :mod:`checkmaite.core._common.per_example_evaluation` for what every task shares.
"""

from collections.abc import Sequence

import maite.protocols.image_classification as ic
import numpy as np
from maite.protocols import ArrayLike

from checkmaite.core._common.per_example_evaluation import (
    EvaluationPerExampleRecord,
    PerExampleMetric,
    _MalformedDatumError,
)
from checkmaite.core._utils import as_numpy


class MaiteEvaluationICPerDatumRecord(EvaluationPerExampleRecord, table_name="maite_evaluation_ic_per_datum"):
    """One row per image of an image-classification MAITE Evaluation run.

    ``predicted_score`` and ``true_label_score`` are the model's raw outputs
    for the predicted and the true class, as the model returned them: they are
    probabilities only if the model outputs probabilities, and may be logits.
    ``margin`` is the difference between the highest and second-highest
    output (null with one class). ``AVG(correct)`` over a run is its top-1
    accuracy.
    """

    true_label: int
    predicted_label: int
    predicted_score: float | None
    true_label_score: float | None
    margin: float | None
    correct: bool


def _datum_array(datum_index: int, value: ArrayLike, what: str) -> np.ndarray:
    """``value`` as a NumPy array; a NumPy masked array is malformed, as its mask would be ignored."""
    if isinstance(value, np.ma.MaskedArray):
        raise _MalformedDatumError(datum_index, f"the {what} is a NumPy masked array; masked values are not supported")
    return as_numpy(value)


def _as_vector(datum_index: int, value: np.ndarray, what: str) -> np.ndarray:
    """``value`` as a 1-D array, allowing extra axes of length 1, such as ``(1, n_classes)``."""
    if value.ndim == 1:
        return value
    if value.ndim == 0 or sum(size != 1 for size in value.shape) > 1:
        raise _MalformedDatumError(datum_index, f"the {what} has shape {value.shape}; expected one value per class")
    return value.reshape(-1)


def _first_true(flags: np.ndarray) -> int:
    """Position of the first ``True`` in ``flags``."""
    return int(np.flatnonzero(flags)[0])


def _index_labels(datum_indices: list[int], arrays: list[np.ndarray], n_classes: int) -> np.ndarray:
    """The labels of targets that are class indices, possibly with axes of length 1."""
    values = np.asarray([array.reshape(()) for array in arrays])
    if values.dtype.kind in "bi":
        values = values.astype(np.int64)
    elif values.dtype.kind == "f":
        # Compared in float64, as float16 cannot hold most class counts above 2048.
        values = values.astype(np.float64)
    elif values.dtype.kind != "u":
        raise _MalformedDatumError(datum_indices[0], f"the target {values[0]!r} is not a class index")
    whole = values == np.floor(values) if values.dtype.kind == "f" else np.ones(len(values), dtype=bool)
    # Also False for NaN.
    in_range = (values >= 0) & (values < n_classes)
    if not (whole & in_range).all():
        position = _first_true(~(whole & in_range))
        # Shown as the target's own type, so a float32 1.9 reads 1.9.
        label = arrays[position].reshape(())[()]
        reason = (
            f"the target label {label!s} is not a whole number"
            if not whole[position]
            else f"the target label {label!s} is not a class index in [0, {n_classes})"
        )
        raise _MalformedDatumError(datum_indices[position], reason)
    return values.astype(np.int64)


class ICPerExampleMetric(PerExampleMetric[ic.TargetType]):
    """Per-image correctness and scores for image classification.

    A prediction must have one score per class, the same number for every
    datum, with no NaN or ``+inf`` (``-inf``, as from masked logits, is
    allowed, but not for every class: such a prediction ranks no class). A
    target is a class index, a whole number in ``[0, n_classes)`` (a target of
    one value is one), or one value per class with a single largest value,
    such as a one-hot vector (an all-zero vector has no class). With one
    class, a target of one value is a class index only if it is a scalar; a
    vector of one value, such as ``[1.0]``, is that class's one-hot vector.
    NumPy masked arrays are not supported. Anything else stops collection;
    see :class:`PerExampleMetric`.
    """

    task = "image_classification"
    records = (MaiteEvaluationICPerDatumRecord,)

    def reset(self) -> None:
        super().reset()
        self._n_classes: int | None = None

    def _update_batch(
        self, indices: np.ndarray, predictions: Sequence[ic.TargetType], targets: Sequence[ic.TargetType]
    ) -> None:
        if not len(predictions):
            return
        datum_indices = indices.tolist()
        scores = self._scores(datum_indices, predictions)
        true_labels = self._true_labels(datum_indices, targets, scores.shape[1])
        predicted = np.argmax(scores, axis=1).astype(np.int64)
        rows = np.arange(len(scores))
        if scores.shape[1] > 1:
            top_two = np.partition(scores, -2, axis=1)
            margin = top_two[:, -1] - top_two[:, -2]
        else:
            margin = np.full(len(scores), np.nan)
        self._append(
            MaiteEvaluationICPerDatumRecord.table_name,
            datum_index=indices,
            true_label=true_labels,
            predicted_label=predicted,
            predicted_score=scores[rows, predicted],
            true_label_score=scores[rows, true_labels],
            margin=margin,
            correct=predicted == true_labels,
        )

    def _scores(self, datum_indices: list[int], predictions: Sequence[ic.TargetType]) -> np.ndarray:
        vectors = [
            _as_vector(datum_index, _datum_array(datum_index, prediction, "prediction"), "prediction")
            for datum_index, prediction in zip(datum_indices, predictions, strict=True)
        ]
        n_classes = self._n_classes if self._n_classes is not None else len(vectors[0])
        for datum_index, vector in zip(datum_indices, vectors, strict=True):
            if len(vector) != n_classes or not n_classes:
                raise _MalformedDatumError(
                    datum_index, f"the prediction has {len(vector)} scores; expected {n_classes or 'at least 1'}"
                )
        self._n_classes = n_classes
        scores = np.stack(vectors).astype(np.float64, copy=False)
        # Not below +inf: NaN or +inf. -inf, as from masked logits, is a valid score.
        bad = ~(scores < np.inf)
        if bad.any():
            position = _first_true(np.asarray(bad.any(axis=1)))
            raise _MalformedDatumError(datum_indices[position], "the prediction has a NaN or +inf score")
        # Every score -inf ranks no class. Checked here, so the result does not depend on NumPy's
        # handling of -inf - -inf in the margin.
        ranks_none = ~(scores > -np.inf).any(axis=1)
        if ranks_none.any():
            position = _first_true(np.asarray(ranks_none))
            raise _MalformedDatumError(datum_indices[position], "every score of the prediction is -inf")
        return scores

    @staticmethod
    def _true_labels(datum_indices: list[int], targets: Sequence[ic.TargetType], n_classes: int) -> np.ndarray:
        if len(targets) != len(datum_indices):
            raise ValueError(f"Got {len(datum_indices)} predictions but {len(targets)} targets.")
        arrays = [
            _datum_array(datum_index, target, "target")
            for datum_index, target in zip(datum_indices, targets, strict=True)
        ]
        labels = np.empty(len(arrays), dtype=np.int64)
        # With one class, a vector of one value, such as [1.0], is a one-hot vector, not the index 1.
        scalar = np.array([target.size == 1 and (n_classes > 1 or target.ndim == 0) for target in arrays], dtype=bool)
        if scalar.any():
            positions = np.flatnonzero(scalar)
            labels[positions] = _index_labels(
                [datum_indices[position] for position in positions],
                [arrays[position] for position in positions],
                n_classes,
            )
        if not scalar.all():
            # One value per class, such as a one-hot vector.
            positions = np.flatnonzero(~scalar)
            vectors = [_as_vector(datum_indices[position], arrays[position], "target") for position in positions]
            for position, vector in zip(positions, vectors, strict=True):
                if len(vector) != n_classes:
                    raise _MalformedDatumError(
                        datum_indices[position],
                        f"the target has {len(vector)} values; expected a class index or {n_classes} values",
                    )
            values = np.stack(vectors).astype(np.float64, copy=False)
            largest = values.max(axis=1)
            # NaN compares unequal, so a target with NaN has no single largest value either.
            undefined = (values == largest[:, None]).sum(axis=1) != 1
            if undefined.any():
                position = positions[_first_true(undefined)]
                raise _MalformedDatumError(
                    datum_indices[position],
                    "the target has no single largest value (for example all zeros, or a NaN), "
                    "so its class is undefined",
                )
            labels[positions] = values.argmax(axis=1)
        return labels
