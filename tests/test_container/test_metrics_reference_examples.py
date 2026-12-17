"""Keep the run-plan YAML examples in the metrics reference valid against the current API."""

import importlib
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from checkmaite_container import load_plan
from checkmaite_container._loading import instantiate_object, load_capability, load_symbol
from checkmaite_container._plan import ObjectSpec

_REPOSITORY_ROOT = Path(__file__).parents[2]
_METRICS_REFERENCE = _REPOSITORY_ROOT / "docs/reference/metrics.md"
_METRIC_MODULES = [
    "checkmaite.metrics.image_classification",
    "checkmaite.metrics.object_detection",
    "checkmaite.metrics.multiobject_tracking",
]
_YAML_BLOCK = re.compile(r"^```yaml\n(.*?)^```", re.MULTILINE | re.DOTALL)


def _yaml_blocks() -> list[str]:
    blocks = _YAML_BLOCK.findall(_METRICS_REFERENCE.read_text(encoding="utf-8"))
    assert blocks, f"no YAML examples found in {_METRICS_REFERENCE}"
    return blocks


def _metric_specs(block: str, tmp_path: Path) -> dict[str, ObjectSpec]:
    document: dict[str, Any] = yaml.safe_load(block)
    if "version" in document:
        plan_path = tmp_path / "run.yaml"
        plan_path.write_text(block, encoding="utf-8")
        plan = load_plan(plan_path)
        for spec in (plan.datasets | plan.models).values():
            if not spec.class_path.startswith("file:"):
                assert callable(load_symbol(spec.class_path, tmp_path)), spec.class_path
        for task in plan.tasks:
            assert callable(load_capability(task.capability, tmp_path)), task.capability
            assert set(task.metrics or []) <= plan.metrics.keys(), task.name
        return plan.metrics
    # A fragment: just the `metrics` mapping, optionally with the tasks that use it.
    assert set(document) <= {"metrics", "tasks"}, sorted(document)
    return {name: ObjectSpec.model_validate(spec) for name, spec in document["metrics"].items()}


def _example_id(block: str) -> str:
    document = yaml.safe_load(block)
    kind = "plan" if "version" in document else "metrics"
    return f"{kind}-{'-'.join(document.get('metrics') or {})}"


@pytest.mark.parametrize("block", _yaml_blocks(), ids=_example_id)
def test_example_builds_its_metrics(block: str, tmp_path: Path) -> None:
    specs = _metric_specs(block, tmp_path)
    assert specs
    for name, spec in specs.items():
        metric = instantiate_object(spec, plan_root=tmp_path, inject_device=False)
        assert metric.metadata["id"], name


def test_every_factory_has_an_example() -> None:
    documented = {
        spec["class"].rpartition(".")[2]
        for block in _yaml_blocks()
        for spec in (yaml.safe_load(block).get("metrics") or {}).values()
    }
    factories = {
        name
        for module in _METRIC_MODULES
        for name in importlib.import_module(module).__all__
        if name.endswith("_factory")
    }
    assert factories - documented == set()
