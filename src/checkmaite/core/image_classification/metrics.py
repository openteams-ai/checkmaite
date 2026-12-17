"""Image classification metrics, re-exported from :mod:`checkmaite.metrics.image_classification`.

The metrics live in :mod:`checkmaite.metrics.image_classification`. This module keeps the
older import path, and class paths in container run plans, working.
"""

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

__all__ = [
    "InvalidMetricTypeError",
    "MetricInputDataError",
    "TorchICMulticlassMetric",
    "accuracy_multiclass_torch_metric_factory",
    "f1score_multiclass_torch_metric_factory",
    "precision_multiclass_torch_metric_factory",
    "recall_multiclass_torch_metric_factory",
    "topk_accuracy_multiclass_torch_metric_factory",
]
