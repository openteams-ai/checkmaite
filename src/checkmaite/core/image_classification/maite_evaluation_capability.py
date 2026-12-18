import maite.protocols.image_classification as ic

from checkmaite.core._common.maite_evaluation_capability import MaiteEvaluationBase, MaiteEvaluationConfig
from checkmaite.core.image_classification._per_example_evaluation import ICPerExampleMetric


class MaiteEvaluation(MaiteEvaluationBase[ic.Dataset, ic.Model, ic.Metric]):
    """Evaluate one image-classification model and dataset with one or more metrics."""

    task = "image_classification"

    @classmethod
    def _create_config(cls) -> MaiteEvaluationConfig:
        return MaiteEvaluationConfig()

    def _per_example_metric(self, _config: MaiteEvaluationConfig) -> ICPerExampleMetric:
        return ICPerExampleMetric()
