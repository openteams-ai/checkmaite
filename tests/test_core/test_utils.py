import logging
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from checkmaite.core._utils import CountAndDrop, as_numpy, set_device


@pytest.fixture
def threshold_od() -> float:
    return 0.3


@pytest.fixture
def metric_results() -> dict:
    return {
        "map50": 0.12,
        "airports": 0.43,
        "elephants": 0.56,
    }


def test_set_device_default_behavior():
    if torch.cuda.is_available():
        expected_device = "cuda"
    elif torch.backends.mps.is_available():
        expected_device = "mps"
    else:
        expected_device = "cpu"
    device = set_device(None)
    assert device.type == expected_device


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_set_device_cuda():
    assert set_device(None).type == "cuda"


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_set_device_mps():
    assert set_device(None).type == "mps"


def test_set_device_auto_detects_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    assert set_device(None).type == "cuda"


def test_set_device_auto_detects_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    assert set_device(None).type == "mps"


def test_set_device_auto_detects_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    assert set_device(None).type == "cpu"


def test_set_device_idempotency():
    device1 = set_device("cpu")
    device2 = set_device(device1)
    assert device1 == device2


def test_set_device_with_torch_device():
    for dev in ["cpu", "cuda", "mps"]:
        expected_device = torch.device(dev)
        actual_device = set_device(expected_device)
        assert actual_device == expected_device


def test_create_metrics_bar_plot(metric_results, threshold_od):
    from matplotlib.figure import Figure

    from checkmaite.core.report._plotting_utils import create_metrics_bar_plot

    fig = create_metrics_bar_plot(metric_results, metric_key="map_50", threshold=threshold_od)
    assert isinstance(fig, Figure)


def test_save_figure_to_tempfile(metric_results, threshold_od):
    from checkmaite.core.report._plotting_utils import create_metrics_bar_plot, save_figure_to_tempfile

    fig = create_metrics_bar_plot(metric_results, metric_key="map_50", threshold=threshold_od)
    filename = save_figure_to_tempfile(fig)
    assert Path(filename).exists


def test_count_and_drop_counts_and_suppresses() -> None:
    # Create a record without going through the logging system.
    rec = logging.LogRecord(
        name="dataeval.core._hash",
        level=logging.WARNING,
        pathname=__file__,
        lineno=1,
        msg="Image too small for perceptual hashing: min_dim=%d",
        args=(8,),
        exc_info=None,
    )

    f = CountAndDrop(lambda r: "perceptual" in r.getMessage().lower() and "hash" in r.getMessage().lower())

    assert f.filter(rec) is False
    assert f.count == 1
    assert f.first == "Image too small for perceptual hashing: min_dim=8"

    # second match increments count but doesn't change first
    rec2 = logging.LogRecord(
        name="dataeval.core._hash",
        level=logging.WARNING,
        pathname=__file__,
        lineno=2,
        msg="Image too small for perceptual hashing: min_dim=%d",
        args=(8,),
        exc_info=None,
    )
    assert f.filter(rec2) is False
    assert f.count == 2
    assert f.first == "Image too small for perceptual hashing: min_dim=8"

    # non-match passes through
    rec3 = logging.LogRecord(
        name="dataeval.core._hash",
        level=logging.WARNING,
        pathname=__file__,
        lineno=3,
        msg="Some other warning",
        args=(),
        exc_info=None,
    )
    assert f.filter(rec3) is True
    assert f.count == 2


def test_as_numpy_returns_arrays_as_they_are() -> None:
    values = np.arange(3.0)
    assert as_numpy(values) is values


def test_as_numpy_converts_tensors_numpy_has_no_type_for() -> None:
    assert as_numpy(torch.tensor([0.5, 2.0]).to(torch.bfloat16)).tolist() == [0.5, 2.0]
    if hasattr(torch, "float8_e4m3fn"):
        assert as_numpy(torch.tensor([0.5, 2.0]).to(torch.float8_e4m3fn)).tolist() == [0.5, 2.0]
    # Types NumPy has are kept as they are, not narrowed.
    assert as_numpy(torch.tensor([0.1], dtype=torch.float64)).dtype == np.float64
    assert as_numpy(torch.tensor([0.1], dtype=torch.float16)).dtype == np.float16


def test_as_numpy_dequantizes_quantized_tensors() -> None:
    try:
        with warnings.catch_warnings():
            # Recent torch versions deprecate quantized tensors; models may still return them.
            warnings.simplefilter("ignore", UserWarning)
            quantized = torch.quantize_per_tensor(torch.tensor([0.5, 2.0]), scale=0.5, zero_point=0, dtype=torch.quint8)
    except (RuntimeError, NotImplementedError, AttributeError) as error:
        pytest.skip(f"torch quantization is unavailable: {error}")
    values = as_numpy(quantized)
    assert values.dtype == np.float32
    assert values.tolist() == [0.5, 2.0]


def test_as_numpy_detaches_tensors_that_require_grad() -> None:
    values = as_numpy(torch.tensor([1.0, 2.0], requires_grad=True))
    assert isinstance(values, np.ndarray)
    assert values.tolist() == [1.0, 2.0]


def test_as_numpy_converts_sequences() -> None:
    assert as_numpy([1, 2]).tolist() == [1, 2]
