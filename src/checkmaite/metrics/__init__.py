"""MAITE metric wrappers and factories for CheckMAITE.

One module per task:

- :mod:`checkmaite.metrics.image_classification`
- :mod:`checkmaite.metrics.object_detection`
- :mod:`checkmaite.metrics.multiobject_tracking`

Each module documents the inputs its metrics expect. Core orchestration
(capabilities, evaluation tasks, caching, reports) never imports this package,
so the metrics could move to their own distribution without changing the core.
The only links are the older paths ``checkmaite.core.<task>.metrics``, which
re-export the same names so existing code and container run plans keep working.

This file imports none of the modules, so using one task's metrics does not
load the others' dependencies.
"""
