"""The metric wrappers live in checkmaite.metrics; the old core paths re-export them."""

import importlib
import pathlib
import subprocess
import sys

import pytest

import checkmaite

TASKS = ["image_classification", "object_detection", "multiobject_tracking"]


@pytest.mark.parametrize("task", TASKS)
def test_old_path_re_exports_every_public_name(task) -> None:
    new = importlib.import_module(f"checkmaite.metrics.{task}")
    old = importlib.import_module(f"checkmaite.core.{task}.metrics")
    assert old.__all__ == new.__all__
    for name in new.__all__:
        assert getattr(old, name) is getattr(new, name), name


@pytest.mark.parametrize(
    "class_path",
    [
        "checkmaite.core.object_detection.metrics.TorchODMetric",
        "checkmaite.core.image_classification.metrics.accuracy_multiclass_torch_metric_factory",
        "checkmaite.core.multiobject_tracking.metrics.clear_mot_metrics_factory",
    ],
)
def test_container_class_paths_still_resolve(class_path) -> None:
    module, _, name = class_path.rpartition(".")
    assert callable(getattr(importlib.import_module(module), name))


def test_core_source_does_not_import_the_metrics_package() -> None:
    """Only the three re-export modules in core may refer to checkmaite.metrics."""
    core = pathlib.Path(checkmaite.__file__).parent / "core"
    allowed = {core / task / "metrics.py" for task in TASKS}
    offenders = [
        str(path.relative_to(core))
        for path in core.rglob("*.py")
        if path not in allowed and "checkmaite.metrics" in path.read_text(encoding="utf-8")
    ]
    assert offenders == []


def test_core_orchestration_does_not_load_the_metrics_package() -> None:
    code = (
        "import sys\n"
        "import checkmaite.core.evaluation_tasks, checkmaite.core.capability_core\n"
        "import checkmaite.core.image_classification, checkmaite.core.object_detection\n"
        "import checkmaite.core.multiobject_tracking\n"
        "print(sorted(m for m in sys.modules if m.startswith('checkmaite.metrics')))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)  # noqa: S603
    assert result.stdout.strip().splitlines()[-1] == "[]"


def test_one_task_does_not_load_the_others() -> None:
    code = (
        "import sys\n"
        "import checkmaite.metrics.image_classification\n"
        "print(sorted(m for m in sys.modules if m.startswith('checkmaite.metrics')))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)  # noqa: S603
    assert result.stdout.strip().splitlines()[-1] == "['checkmaite.metrics', 'checkmaite.metrics.image_classification']"
