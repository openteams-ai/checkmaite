import copy
from typing import Any

import numpy as np
import PIL.Image
import pytest
from dataeval.shift import DriftOutput

from checkmaite.core._common.dataeval_shift_capability import (
    DataevalShiftBase,
    DataevalShiftConfig,
    DataevalShiftDriftOutputs,
    DataevalShiftOODKNNOutput,
    DataevalShiftOODOutputs,
    DataevalShiftOutputs,
    DataevalShiftRun,
    _ood_preview,
    _ood_previews,
    collect_drift,
    collect_ood,
    top_ood_indices,
)
from checkmaite.core.report._gradient import HAS_GRADIENT
from tests.report_assertions import assert_inline_markdown_report


@pytest.fixture(scope="module")
def dummy_shift_capability():
    class DummyShiftCapability(DataevalShiftBase):
        task = "object_detection"

        pass

    return DummyShiftCapability


@pytest.fixture
def test_config():
    return DataevalShiftConfig()


@pytest.fixture
def test_run(dummy_shift_capability, fake_od_dataset_default) -> Any:
    dev_dataset = fake_od_dataset_default
    op_dataset = copy.deepcopy(fake_od_dataset_default)

    capability = dummy_shift_capability()
    return capability.run(use_cache=False, datasets=[dev_dataset, op_dataset])  # smoke test


def test_collect_md_report(fake_od_dataset_default, test_config):
    outputs = DataevalShiftOutputs(
        drift=DataevalShiftDriftOutputs(
            mmd=DriftOutput(False, 0.5, 0.1, "mmd", {"p_val": 0.9}),
            cvm=DriftOutput(False, 0.5, 0.1, "cvm", {"p_val": 0.9, "feature_drift": np.array([False])}),
            ks=DriftOutput(False, 0.5, 0.1, "ks", {"p_val": 0.9, "feature_drift": np.array([False])}),
        ),
        ood=DataevalShiftOODOutputs(
            ood_knn=DataevalShiftOODKNNOutput(
                is_ood=np.array([False, True]),
                instance_score=np.array([0.1, 0.9]),
                feature_score=None,
            )
        ),
    )
    run = DataevalShiftRun(
        capability_id="DataevalShift",
        config=test_config,
        dataset_metadata=[fake_od_dataset_default.metadata, fake_od_dataset_default.metadata],
        model_metadata=[],
        metric_metadata=[],
        outputs=outputs,
    )

    report = run.collect_md_report(threshold=0.0)
    assert_inline_markdown_report(report, capability_id=run.capability_id)
    # Every flagged image is listed even when there is no thumbnail grid.
    assert "Flagged Images (ood_knn)" in report.content
    assert "| 1 | 1 | 0.900000 |" in report.content
    assert "Thumbnails unavailable" in report.content


def test_top_ood_indices_lists_only_flagged_highest_first():
    is_ood = np.array([True, False, True, True])
    scores = np.array([0.5, 0.99, 0.9, 0.7])
    assert top_ood_indices(is_ood, scores) == [2, 3, 0]


def test_ood_preview_renders_grid_of_flagged_images(fake_od_dataset_default):
    n = len(fake_od_dataset_default)
    is_ood = np.zeros(n, dtype=bool)
    is_ood[:2] = True
    preview = _ood_preview(fake_od_dataset_default, is_ood, np.linspace(0, 1, n))
    assert isinstance(preview, PIL.Image.Image)
    assert _ood_preview(fake_od_dataset_default, np.zeros(n, dtype=bool), np.zeros(n)) is None


def test_report_embeds_ood_thumbnails_as_jpeg(fake_od_dataset_default, test_config):
    n = len(fake_od_dataset_default)
    is_ood = np.ones(n, dtype=bool)
    scores = np.linspace(1, 0, n)
    outputs = DataevalShiftOutputs(
        drift=DataevalShiftDriftOutputs(
            mmd=DriftOutput(False, 0.5, 0.1, "mmd", {"p_val": 0.9}),
            cvm=DriftOutput(False, 0.5, 0.1, "cvm", {"p_val": 0.9, "feature_drift": np.array([False])}),
            ks=DriftOutput(False, 0.5, 0.1, "ks", {"p_val": 0.9, "feature_drift": np.array([False])}),
        ),
        ood=DataevalShiftOODOutputs(
            ood_knn=DataevalShiftOODKNNOutput(
                is_ood=is_ood,
                instance_score=scores,
                feature_score=None,
            )
        ),
        ood_previews={"ood_knn": _ood_preview(fake_od_dataset_default, is_ood, scores)},
    )
    run = DataevalShiftRun(
        capability_id="DataevalShift",
        config=test_config,
        dataset_metadata=[fake_od_dataset_default.metadata, fake_od_dataset_default.metadata],
        model_metadata=[],
        metric_metadata=[],
        outputs=outputs,
    )

    content = run.collect_md_report(threshold=0.0).content
    assert "data:image/jpeg;base64," in content
    assert f"Top {min(n, 8)} of {n} flagged images" in content


class _HalfHeightFirstImage:
    """Wraps a dataset so image 0 is half the height of the rest."""

    def __init__(self, dataset):
        self._dataset = dataset
        self.metadata = dataset.metadata

    def __len__(self):
        return len(self._dataset)

    def __getitem__(self, i):
        image, target, md = self._dataset[i]
        if i == 0:
            image = np.asarray(image)[:, : np.asarray(image).shape[1] // 2, :]
        return image, target, md


def test_ood_preview_handles_mixed_image_sizes(fake_od_dataset_default):
    dataset = _HalfHeightFirstImage(fake_od_dataset_default)
    n = len(dataset)
    assert np.asarray(dataset[0][0]).shape != np.asarray(dataset[1][0]).shape
    is_ood = np.zeros(n, dtype=bool)
    is_ood[:2] = True
    assert _ood_preview(dataset, is_ood, np.linspace(1, 0, n)) is not None


def test_preview_failure_keeps_shift_results(dummy_shift_capability, fake_od_dataset_default, monkeypatch):
    import checkmaite.core._common.dataeval_shift_capability as shift_module

    def _boom(*args, **kwargs):
        raise RuntimeError("preview failed")

    monkeypatch.setattr(shift_module, "_ood_preview", _boom)
    run = dummy_shift_capability().run(
        use_cache=False, datasets=[fake_od_dataset_default, copy.deepcopy(fake_od_dataset_default)]
    )
    assert run.outputs.ood_previews == {}
    assert run.outputs.drift.mmd is not None


def test_previews_survive_cache_roundtrip(dummy_shift_capability, fake_od_dataset_default, monkeypatch):
    import checkmaite.core._common.dataeval_shift_capability as shift_module

    monkeypatch.setattr(shift_module, "_ood_preview", lambda *args: PIL.Image.new("RGB", (20, 10), "red"))
    datasets = [fake_od_dataset_default, copy.deepcopy(fake_od_dataset_default)]
    capability = dummy_shift_capability()

    capability.run(use_cache=True, datasets=datasets)
    # A second run that recomputed would drop the preview, so a preview here came from the cache.
    monkeypatch.setattr(shift_module, "_ood_preview", lambda *args: None)
    cached = capability.run(use_cache=True, datasets=datasets)

    assert cached.outputs.ood_previews.keys() == {"ood_knn"}
    assert isinstance(cached.outputs.ood_previews["ood_knn"], PIL.Image.Image)
    assert cached.outputs.ood_previews["ood_knn"].size == (20, 10)


def test_preview_that_is_not_an_image_is_skipped(fake_od_dataset_default, monkeypatch):
    import checkmaite.core._common.dataeval_shift_capability as shift_module

    # A plotting result that is not a figure fails conversion inside the best-effort guard.
    monkeypatch.setattr(shift_module.dep, "plot", lambda *args, **kwargs: object())
    n = len(fake_od_dataset_default)
    ood = DataevalShiftOODOutputs(
        ood_knn=DataevalShiftOODKNNOutput(
            is_ood=np.ones(n, dtype=bool), instance_score=np.linspace(1, 0, n), feature_score=None
        )
    )
    assert _ood_previews(fake_od_dataset_default, ood) == {}


def test_flagged_table_is_capped(fake_od_dataset_default, test_config):
    n = 60
    outputs = DataevalShiftOutputs(
        drift=DataevalShiftDriftOutputs(
            mmd=DriftOutput(False, 0.5, 0.1, "mmd", {"p_val": 0.9}),
            cvm=DriftOutput(False, 0.5, 0.1, "cvm", {"p_val": 0.9, "feature_drift": np.array([False])}),
            ks=DriftOutput(False, 0.5, 0.1, "ks", {"p_val": 0.9, "feature_drift": np.array([False])}),
        ),
        ood=DataevalShiftOODOutputs(
            ood_knn=DataevalShiftOODKNNOutput(
                is_ood=np.ones(n, dtype=bool), instance_score=np.linspace(1, 0.5, n), feature_score=None
            )
        ),
    )
    run = DataevalShiftRun(
        capability_id="DataevalShift",
        config=test_config,
        dataset_metadata=[fake_od_dataset_default.metadata, fake_od_dataset_default.metadata],
        model_metadata=[],
        metric_metadata=[],
        outputs=outputs,
    )

    content = run.collect_md_report(threshold=0.0).content
    assert f"Showing top 50 of {n} flagged images." in content
    assert "| 50 | 49 |" in content
    assert "| 51 |" not in content


@pytest.mark.optional
@pytest.mark.skipif(not HAS_GRADIENT, reason="gradient package is required for this test")
def test_collect_report_consumables(test_run):
    with pytest.warns(DeprecationWarning):
        consumables = test_run.collect_report_consumables(threshold=0.0)
    assert consumables  # smoke test for non-empty report consumables


def test_run_drift(dummy_shift_capability, fake_od_dataset_default, test_config):
    capability = dummy_shift_capability()
    outputs = capability._run_drift(
        dataset_1=fake_od_dataset_default,
        dataset_2=fake_od_dataset_default,
        config=test_config,
    )

    assert outputs.model_dump()  # smoke-test for Pydantic model


@pytest.mark.optional
@pytest.mark.skipif(not HAS_GRADIENT, reason="gradient package is required for this test")
def test_collect_drift(fake_od_dataset_default, dummy_shift_capability, test_config):
    capability = dummy_shift_capability()
    outputs = capability._run_drift(
        dataset_1=fake_od_dataset_default,
        dataset_2=fake_od_dataset_default,
        config=test_config,
    )
    assert collect_drift(
        "fake-deck",
        drift_outputs=outputs,
        dataset_ids=["DummyDataset1", "DummyDataset2"],
    )  # smoke-test for non-empty collect


def test_run_ood(dummy_shift_capability, fake_od_dataset_default, test_config):
    dataset_2 = copy.deepcopy(fake_od_dataset_default)

    capability = dummy_shift_capability()
    outputs = capability._run_ood(
        dataset_1=fake_od_dataset_default,
        dataset_2=dataset_2,
        config=test_config,
    )

    assert outputs.model_dump()  # smoke-test for Pydantic model


@pytest.mark.optional
@pytest.mark.skipif(not HAS_GRADIENT, reason="gradient package is required for this test")
def test_collect_ood(fake_od_dataset_default, dummy_shift_capability, test_config):
    dataset_2 = copy.deepcopy(fake_od_dataset_default)
    capability = dummy_shift_capability()
    outputs = capability._run_ood(
        dataset_1=fake_od_dataset_default,
        dataset_2=dataset_2,
        config=test_config,
    )
    assert collect_ood(
        "fake-deck",
        ood_outputs=outputs,
        dataset_ids=["DummyDataset1", "DummyDataset2"],
    )  # smoke-test for non-empty collect
