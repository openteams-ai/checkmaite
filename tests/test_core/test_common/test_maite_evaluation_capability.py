import pytest
import torch

from checkmaite.core._common.maite_evaluation_capability import (
    NO_NUMERIC_RESULT_KEY,
    MaiteEvaluationConfig,
    MaiteEvaluationOutputs,
    MaiteEvaluationRun,
    MaiteMetricResult,
)
from checkmaite.core.image_classification.maite_evaluation_capability import MaiteEvaluation
from checkmaite.core.report._gradient import HAS_GRADIENT
from tests.report_assertions import assert_inline_markdown_report


@pytest.fixture
def test_run_ic(fake_ic_model_default, fake_ic_dataset_default, fake_ic_metric_default):
    capability = MaiteEvaluation()
    output = capability.run(
        datasets=[fake_ic_dataset_default], metrics=[fake_ic_metric_default], models=[fake_ic_model_default]
    )
    assert output.model_dump()  # smoke test

    return output


def test_collect_md_report_ic(test_run_ic):
    report = test_run_ic.collect_md_report(threshold=0.5)
    assert_inline_markdown_report(report, capability_id=test_run_ic.capability_id)


def test_maite_evaluation_extract_preserves_overall_and_class_metrics() -> None:
    run = MaiteEvaluationRun(
        capability_id="maite-evaluation",
        config=MaiteEvaluationConfig(),
        dataset_metadata=[{"id": "dataset"}],
        model_metadata=[{"id": "model"}],
        metric_metadata=[{"id": "accuracy"}],
        outputs=MaiteEvaluationOutputs(
            metrics={
                "accuracy": MaiteMetricResult(
                    metric_id="accuracy",
                    overall_metric_name="accuracy",
                    result={"accuracy": 0.75},
                    scalar_values={"accuracy": 0.75},
                    class_metrics={"cat": 0.5, "dog": None},
                )
            }
        ),
    )

    records = run.extract()

    assert {(record.scope, record.class_name, record.output_value) for record in records} == {
        ("overall", None, 0.75),
        ("class", "cat", 0.5),
    }


def _overall_rows(run: MaiteEvaluationRun) -> dict[tuple[str, str], tuple[float | None, bool]]:
    return {
        (record.metric_id, record.output_key): (record.output_value, record.is_primary)
        for record in run.extract()
        if record.scope == "overall"
    }


def test_a_metric_with_only_an_array_result_gets_a_marker_record(
    fake_ic_model_default, fake_ic_dataset_default, fake_ic_metric_default
) -> None:
    from tests.conftest import FakeICMetric

    confusion = FakeICMetric(
        calculated_metrics={"confusion": torch.eye(2)}, metric_metadata={"id": "confusion"}, return_key="confusion"
    )
    run = MaiteEvaluation().run(
        datasets=[fake_ic_dataset_default],
        metrics=[fake_ic_metric_default, confusion],
        models=[fake_ic_model_default],
        use_cache=False,
    )

    rows = _overall_rows(run)
    assert rows[("confusion", NO_NUMERIC_RESULT_KEY)] == (None, False)
    assert [key for metric_id, key in rows if metric_id == "confusion"] == [NO_NUMERIC_RESULT_KEY]
    # The numeric metric's records are unchanged: one per numeric value, and no marker.
    metric_id = fake_ic_metric_default.metadata["id"]
    numeric = run.outputs.metrics[metric_id]
    assert numeric.scalar_values
    assert [(key, value) for (mid, key), value in rows.items() if mid == metric_id] == [
        (key, (value, key == numeric.overall_metric_name)) for key, value in numeric.scalar_values.items()
    ]
    assert run.outputs.metrics["confusion"].scalar_values == {}


@pytest.mark.parametrize("undefined", [float("nan"), float("inf"), torch.tensor(float("nan")), None])
def test_undefined_results_get_null_valued_records_under_their_own_key(
    undefined, fake_ic_model_default, fake_ic_dataset_default
) -> None:
    from tests.conftest import FakeICMetric

    metric = FakeICMetric(
        calculated_metrics={"accuracy": torch.tensor(0.5), "precision": undefined, "curve": torch.arange(3)},
        metric_metadata={"id": "scores"},
        return_key="accuracy",
    )
    run = MaiteEvaluation().run(
        datasets=[fake_ic_dataset_default],
        metrics=[metric],
        models=[fake_ic_model_default],
        config=MaiteEvaluationConfig(metric_keys={"scores": "accuracy"}, per_example=False),
        use_cache=False,
    )

    assert _overall_rows(run) == {("scores", "accuracy"): (0.5, True), ("scores", "precision"): (None, False)}
    # scalar_values and the highlighted value leave the undefined value out, as before.
    assert run.outputs.metrics["scores"].scalar_values == {"accuracy": 0.5}
    assert run.outputs.metrics["scores"].overall_metric_value == 0.5


def test_a_metric_with_only_undefined_results_gets_no_marker() -> None:
    run = MaiteEvaluationRun(
        capability_id="maite-evaluation",
        config=MaiteEvaluationConfig(),
        dataset_metadata=[{"id": "dataset"}],
        model_metadata=[{"id": "model"}],
        metric_metadata=[{"id": "ratio"}],
        outputs=MaiteEvaluationOutputs(
            metrics={
                "ratio": MaiteMetricResult(
                    metric_id="ratio",
                    overall_metric_name=None,
                    result={"ratio": None},
                    scalar_values={},
                    class_metrics=None,
                )
            }
        ),
    )

    assert _overall_rows(run) == {("ratio", "ratio"): (None, False)}


def test_maite_evaluation_rejects_malformed_per_class_metric(
    fake_ic_model_default, fake_ic_dataset_default, fake_ic_metric_default
) -> None:
    metric = type(fake_ic_metric_default)(
        calculated_metrics={
            "per_class_flag": torch.tensor(1.0),
            "fake_metric": torch.tensor(0.75),
            "unexpected": torch.tensor(0.1),
        },
        return_key="fake_metric",
    )

    with pytest.raises(RuntimeError, match="one overall value plus class values"):
        MaiteEvaluation().run(datasets=[fake_ic_dataset_default], models=[fake_ic_model_default], metrics=[metric])


def test_maite_evaluation_omits_undefined_secondary_values(
    fake_ic_model_default, fake_ic_dataset_default, fake_ic_metric_default
) -> None:
    metric = type(fake_ic_metric_default)(
        calculated_metrics={"fake_metric": torch.tensor(0.75), "undefined": torch.tensor(float("nan"))},
        return_key="fake_metric",
    )

    run = MaiteEvaluation().run(datasets=[fake_ic_dataset_default], models=[fake_ic_model_default], metrics=[metric])

    (metric_result,) = run.outputs.metrics.values()
    assert metric_result.scalar_values == {"fake_metric": pytest.approx(0.75)}
    assert metric_result.result["undefined"] is None


def test_maite_evaluation_rejects_an_undefined_headline_value(
    fake_ic_model_default, fake_ic_dataset_default, fake_ic_metric_default
) -> None:
    metric = type(fake_ic_metric_default)(
        calculated_metrics={"fake_metric": torch.tensor(float("inf")), "other": torch.tensor(0.5)},
    )
    config = MaiteEvaluationConfig(metric_keys={metric.metadata["id"]: "fake_metric"})

    with pytest.raises(RuntimeError, match="'fake_metric' is undefined for this evaluation"):
        MaiteEvaluation().run(
            datasets=[fake_ic_dataset_default], models=[fake_ic_model_default], metrics=[metric], config=config
        )


@pytest.mark.optional
@pytest.mark.skipif(not HAS_GRADIENT, reason="gradient package is required for this test")
def test_collect_report_consumables_ic(test_run_ic):
    assert test_run_ic.collect_report_consumables(threshold=0.5)  # smoke test
