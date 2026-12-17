"""Multi-object tracking metrics, re-exported from :mod:`checkmaite.metrics.multiobject_tracking`.

The metrics live in :mod:`checkmaite.metrics.multiobject_tracking`. This module keeps the
older import path, and class paths in container run plans, working.
"""

from checkmaite.metrics.multiobject_tracking import (
    DEFAULT_HOTA_IOU_THRESHOLDS,
    DEFAULT_MOT_METRIC_NAMES,
    HotaTrackingMetric,
    MetricInputDataError,
    MotMetricsTrackingMetric,
    clear_mot_metrics_factory,
    hota_metrics_factory,
)

__all__ = [
    "DEFAULT_HOTA_IOU_THRESHOLDS",
    "DEFAULT_MOT_METRIC_NAMES",
    "HotaTrackingMetric",
    "MetricInputDataError",
    "MotMetricsTrackingMetric",
    "clear_mot_metrics_factory",
    "hota_metrics_factory",
]
