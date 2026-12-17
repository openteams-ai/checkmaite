"""Object detection metrics, re-exported from :mod:`checkmaite.metrics.object_detection`.

The metrics live in :mod:`checkmaite.metrics.object_detection`. This module keeps the
older import path, and class paths in container run plans, working.
"""

from checkmaite.metrics.object_detection import (
    COCO_MAP_KEYS,
    MAX_OUTPUT_ELEMENTS,
    MetricInputDataError,
    MissingTorchMetricKeyError,
    TorchODMapMetric,
    TorchODMetric,
    TorchODMultiClassMap50,
    coco_map_torch_metric_factory,
    map50_torch_metric_factory,
    map_torch_metric_factory,
    multiclass_map50_torch_metric_factory,
)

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
