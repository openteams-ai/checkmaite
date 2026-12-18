import logging
from typing import Any, cast

import dataeval_plots as dep
import maite.protocols.generic as gen
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import pydantic
import torch
from dataeval import Embeddings
from dataeval.extractors import TorchExtractor
from dataeval.shift import DriftMMD, DriftOutput, DriftUnivariate, OODKNeighbors
from pydantic import Field

from checkmaite.core._common.datum_factors import DatumFactorCollector, datum_factor_batch, warn_skipped_factors
from checkmaite.core._common.datum_ids import MetadataIdRecorder, has_metadata_accessor, recorded_datum_ids
from checkmaite.core._common.feature_extractor import load_feature_extractor, pca_projector
from checkmaite.core._types import Device, Image, ModelSpec, TorchvisionModelSpec, _to_image
from checkmaite.core._utils import (
    CHECKMAITE_PLUGINS_UNSUPPORTED_INSTALL_HINT,
    deprecated,
    requires_optional_dependency,
)
from checkmaite.core.analytics_store._schema import BaseRecord, PerExampleRecord, RecordBatch
from checkmaite.core.capability_core import (
    Capability,
    CapabilityConfigBase,
    CapabilityOutputsBase,
    CapabilityRunBase,
    Number,
    TDataset,
    TMetric,
    TModel,
)
from checkmaite.core.report import InlineTextReport
from checkmaite.core.report import _gradient as gd
from checkmaite.core.report._markdown import MarkdownOutput
from checkmaite.core.report._plotting_utils import temp_image_file

logger = logging.getLogger(__name__)

# Flagged images shown as thumbnails, and rows in the report's flagged-image table.
OOD_PREVIEW_COUNT = 8
OOD_TABLE_LIMIT = 50


class DataevalShiftConfig(CapabilityConfigBase):
    model_config = pydantic.ConfigDict(arbitrary_types_allowed=True)
    device: Device = torch.device("cpu")
    batch_size: int = Field(default=1, description="Batch size to use when encoding images.")
    feature_extractor_spec: ModelSpec = Field(
        default_factory=TorchvisionModelSpec,
        description=(
            "Spec for model used to turn each image into a numeric feature vector (embeddings). "
            "This is not the model-under-test; it's just for representation."
        ),
    )
    target_embedding_dim: int = Field(
        default=256,
        ge=1,
        description=(
            "Requested embedding size after any optional PCA step. "
            "If the extractor outputs more than this, we reduce with PCA; "
            "if it outputs <= this, we keep the native size."
        ),
    )
    per_example: bool = Field(
        default=True,
        description=(
            "Also keep each evaluation datum's OOD flag and score, written to the analytics store's "
            "dataeval_shift_per_datum table, and the evaluation datums' metadata factors (datum_factors)."
        ),
    )


class DataevalShiftDriftOutputs(CapabilityOutputsBase):
    # We can not put DriftOutput[DriftMMD.Stats] type specifications
    # due dataeval using TypedDict from typing and
    # Pydantic Error: pydantic.errors.PydanticUserError: Please use `typing_extensions.TypedDict`
    # instead of `typing.TypedDict` on Python < 3.12.
    mmd: DriftOutput  #  [DriftMMD.Stats]
    cvm: DriftOutput  #  [DriftUnivariate.Stats]
    ks: DriftOutput  #  [DriftUnivariate.Stats]


class DataevalShiftOODKNNOutput(CapabilityOutputsBase):
    is_ood: np.ndarray
    instance_score: np.ndarray
    feature_score: np.ndarray | None


def top_ood_indices(is_ood: np.ndarray, instance_score: np.ndarray) -> list[int]:
    """Indices of flagged images, highest OOD score first."""
    flagged = np.flatnonzero(is_ood)
    return flagged[np.argsort(-instance_score[flagged], kind="stable")].tolist()


class DataevalShiftOODOutputs(CapabilityOutputsBase):
    ood_knn: DataevalShiftOODKNNOutput


class DataevalShiftOutputs(CapabilityOutputsBase):
    """Drift and OOD results.

    ``evaluation_datum_ids`` and ``evaluation_datum_id_schemes`` identify the
    evaluation (second) dataset's datums, in the order of the per-sample OOD
    arrays, when the config's ``per_example`` is set.
    ``evaluation_datum_factors`` holds the evaluation datums' metadata
    factors then, as columns for the ``datum_factors`` table.
    """

    drift: DataevalShiftDriftOutputs
    ood: DataevalShiftOODOutputs
    # Report-only thumbnail grids of the top flagged images, keyed by OOD method. Rendered at
    # run time because reports do not have the dataset. A method is missing when nothing was
    # flagged or its preview could not be rendered.
    ood_previews: dict[str, Image] = Field(default_factory=dict)
    evaluation_datum_ids: list[str] | None = None
    evaluation_datum_id_schemes: list[str] | None = None
    evaluation_datum_factors: dict[str, list[Any]] | None = None


class DataevalShiftRecord(BaseRecord, table_name="dataeval_shift"):
    """Record for DataevalShift capability results.

    Stores drift detection and out-of-distribution (OOD) summary metrics.
    Shift is a two-dataset capability (reference vs evaluation), so it uses
    ``reference_dataset_id`` and ``evaluation_dataset_id`` instead of the
    single ``dataset_id`` convention used by single-dataset capabilities.
    """

    reference_dataset_id: str
    evaluation_dataset_id: str

    # Drift: MMD (Maximum Mean Discrepancy)
    mmd_drifted: bool
    mmd_distance: float
    mmd_p_val: float
    mmd_threshold: float

    # Drift: CVM (Cramer-von Mises)
    cvm_drifted: bool
    cvm_distance: float
    cvm_p_val: float
    cvm_threshold: float
    cvm_feature_drift_count: int  # number of individually drifted features

    # Drift: KS (Kolmogorov-Smirnov)
    ks_drifted: bool
    ks_distance: float
    ks_p_val: float
    ks_threshold: float
    ks_feature_drift_count: int  # number of individually drifted features

    # OOD: KNN summary (aggregated from per-sample arrays)
    ood_count: int
    ood_total: int
    ood_ratio: float
    ood_mean_instance_score: float
    ood_std_instance_score: float
    ood_max_instance_score: float


class DataevalShiftPerDatumRecord(PerExampleRecord, table_name="dataeval_shift_per_datum"):
    """One row per datum of the evaluation (second) dataset of a DataEval Shift run.

    ``dataset_id`` is the evaluation dataset, the one the datum belongs to,
    and ``reference_dataset_id`` the dataset it is compared against.
    ``is_ood`` is the k-nearest-neighbours OOD detector's flag and
    ``instance_score`` its score (higher is further from the reference data).
    Join it with other per-example tables on ``datum_id``.
    """

    dataset_id: str
    reference_dataset_id: str
    is_ood: bool
    instance_score: float | None


class DataevalShiftRun(CapabilityRunBase[DataevalShiftConfig, DataevalShiftOutputs]):
    config: DataevalShiftConfig
    outputs: DataevalShiftOutputs

    def extract(self) -> list[DataevalShiftRecord]:
        """Extract summary metrics from this DataevalShift run.

        Returns a single record with drift test results (MMD, CVM, KS)
        and aggregated OOD statistics from per-sample arrays.
        """
        drift = self.outputs.drift
        ood_knn = self.outputs.ood.ood_knn

        is_ood = ood_knn.is_ood
        ood_count = int(np.sum(is_ood))
        ood_total = len(is_ood)

        return [
            DataevalShiftRecord(
                run_uid=self.run_uid,
                reference_dataset_id=self.dataset_metadata[0]["id"],
                evaluation_dataset_id=self.dataset_metadata[1]["id"],
                # MMD
                mmd_drifted=drift.mmd.drifted,
                mmd_distance=drift.mmd.distance,
                mmd_p_val=drift.mmd.details["p_val"],
                mmd_threshold=drift.mmd.threshold,
                # CVM
                cvm_drifted=drift.cvm.drifted,
                cvm_distance=drift.cvm.distance,
                cvm_p_val=drift.cvm.details["p_val"],
                cvm_threshold=drift.cvm.threshold,
                cvm_feature_drift_count=int(np.sum(drift.cvm.details["feature_drift"])),
                # KS
                ks_drifted=drift.ks.drifted,
                ks_distance=drift.ks.distance,
                ks_p_val=drift.ks.details["p_val"],
                ks_threshold=drift.ks.threshold,
                ks_feature_drift_count=int(np.sum(drift.ks.details["feature_drift"])),
                # OOD aggregates
                ood_count=ood_count,
                ood_total=ood_total,
                ood_ratio=ood_count / ood_total if ood_total > 0 else 0.0,
                ood_mean_instance_score=float(np.mean(ood_knn.instance_score)) if ood_total > 0 else 0.0,
                ood_std_instance_score=float(np.std(ood_knn.instance_score)) if ood_total > 0 else 0.0,
                ood_max_instance_score=float(np.max(ood_knn.instance_score)) if ood_total > 0 else 0.0,
            )
        ]

    def extract_per_example(self) -> list[RecordBatch]:
        """Extract each evaluation datum's OOD flag and score, and the evaluation datums' ``datum_factors``."""
        outputs = self.outputs
        if outputs.evaluation_datum_ids is None or outputs.evaluation_datum_id_schemes is None:
            return []
        ood_knn = outputs.ood.ood_knn
        instance_score = np.asarray(ood_knn.instance_score, dtype=np.float64)
        factors = (
            None
            if outputs.evaluation_datum_factors is None
            else datum_factor_batch(
                outputs.evaluation_datum_factors,
                dataset_id=self.dataset_metadata[1]["id"],
                datum_ids=outputs.evaluation_datum_ids,
                datum_id_schemes=outputs.evaluation_datum_id_schemes,
            )
        )
        return [
            RecordBatch.from_columns(
                DataevalShiftPerDatumRecord,
                {
                    "run_uid": self.run_uid,
                    "datum_index": np.arange(len(outputs.evaluation_datum_ids)),
                    "datum_id": outputs.evaluation_datum_ids,
                    "datum_id_scheme": outputs.evaluation_datum_id_schemes,
                    "dataset_id": self.dataset_metadata[1]["id"],
                    "reference_dataset_id": self.dataset_metadata[0]["id"],
                    "is_ood": np.asarray(ood_knn.is_ood, dtype=bool),
                    # Non-finite scores are stored as null.
                    "instance_score": pl.Series(np.where(np.isfinite(instance_score), instance_score, np.nan)).fill_nan(
                        None
                    ),
                },
            ),
            *([factors] if factors is not None else []),
        ]

    @requires_optional_dependency("gradient", install_hint=CHECKMAITE_PLUGINS_UNSUPPORTED_INSTALL_HINT)
    @deprecated(replacement="collect_md_report")
    def collect_report_consumables(self, threshold: float) -> list[dict[str, Any]]:  # noqa: ARG002 # pragma: no cover
        """Convert results from drift and OOD detection into a Gradient-consumable list of slides.

        Parameters
        ----------
        threshold
            Minimum acceptable score. Results meeting or exceeding `threshold` are considered acceptable.
            Results below `threshold` require further inspection or are treated as failures.

        Returns
        -------
            A list of dictionaries, where each dictionary represents a slide
            for the Gradient report.
        """

        outputs = self.outputs

        deck = self.capability_id

        report_consumables = []

        dataset_ids = [d["id"] for d in self.dataset_metadata]

        drift_slide = collect_drift(deck, outputs.drift, dataset_ids=dataset_ids)
        report_consumables.append(drift_slide)

        ood_slide = collect_ood(deck, outputs.ood, dataset_ids=dataset_ids)
        report_consumables.append(ood_slide)

        return report_consumables

    def collect_md_report(self, threshold: float) -> InlineTextReport:
        """Convert results from drift and OOD detection into Markdown format.

        Parameters
        ----------
        threshold : float
            Present for the shared report API; shift significance comes from the capability configuration.

        Returns
        -------
        InlineTextReport
            Typed inline Markdown report.
        """
        _ = threshold  # TODO: Remove threshold as a keyword argument in a future MR.

        outputs = self.outputs
        dataset_ids = [d["id"] for d in self.dataset_metadata]

        md = MarkdownOutput("Dataset Shift Analysis")

        collect_drift_md(md, outputs.drift, dataset_ids=dataset_ids)

        md.add_section_divider()

        collect_ood_md(md, outputs.ood, dataset_ids=dataset_ids, previews=outputs.ood_previews)

        md.add_provenance(self)

        return InlineTextReport(
            media_type="text/markdown",
            content=md.render(),
            filename=f"{self.capability_id}.md",
        )


class DataevalShiftBase(Capability[DataevalShiftOutputs, TDataset, TModel, TMetric, DataevalShiftConfig]):
    """Detects dataset shift between two datasets using various methods.

    Performs three drift detection and two out-of-distribution tests
    against dataset 2 using dataset 1 as the reference.
    - Drift: Maximum mean discrepancy, Cramer-von Mises, and Kolmogorov-Smirnov
    - OOD: Autoencoder (AE)

    Attributes
    ----------
    _RUN_TYPE
        The type of the run object associated with this capability.
    """

    _RUN_TYPE = DataevalShiftRun
    cache_dependencies = ("dataeval",)
    # 2: outputs gained the evaluation datum IDs for per-example results.
    version = "2"

    @classmethod
    def _create_config(cls) -> DataevalShiftConfig:
        return DataevalShiftConfig()

    @property
    def supports_datasets(self) -> Number:
        """Number of datasets this capability supports.

        Returns
        -------
        Number
            An enumeration value indicating dataset support.
        """
        return Number.TWO

    @property
    def supports_models(self) -> Number:
        """Number of models this capability supports.

        Returns
        -------
        Number
            An enumeration value indicating model support.
        """
        return Number.ZERO

    @property
    def supports_metrics(self) -> Number:
        """Number of metrics this capability supports.

        Returns
        -------
        Number
            An enumeration value indicating metric support.
        """
        return Number.ZERO

    def _run(
        self,
        models: list[TModel],  # noqa: ARG002
        datasets: list[TDataset],
        metrics: list[TMetric],  # noqa: ARG002
        config: DataevalShiftConfig,
        use_prediction_and_evaluation_cache: bool,  # noqa: ARG002
    ) -> DataevalShiftOutputs:
        """Run methods for drift and OOD detectors.

        Returns
        -------
            An object containing the combined outputs from drift and OOD
            detection.
        """
        dataset_1 = datasets[0]
        dataset_2 = datasets[1]
        # Without get_metadata, the evaluation datums' IDs and factors are recorded while
        # their embeddings are computed, rather than by reading every datum again.
        factors = DatumFactorCollector() if config.per_example else None
        recorder = None
        embedded_2 = dataset_2
        if config.per_example and not has_metadata_accessor(dataset_2):
            recorder = MetadataIdRecorder(dataset_2, factors=factors)
            embedded_2 = cast(TDataset, recorder)
        drift = self._run_drift(dataset_1=dataset_1, dataset_2=embedded_2, config=config)
        ood = self._run_ood(dataset_1=dataset_1, dataset_2=embedded_2, config=config)
        datum_ids, schemes = (None, None)
        if factors is not None:
            datum_ids, schemes = recorded_datum_ids(dataset_2, recorder, factors=factors)
            warn_skipped_factors(factors.skipped, stacklevel=2)
        return DataevalShiftOutputs.model_validate(
            {
                "drift": drift,
                "ood": ood,
                "ood_previews": _ood_previews(dataset_2, ood),
                "evaluation_datum_ids": datum_ids,
                "evaluation_datum_id_schemes": schemes,
                "evaluation_datum_factors": None if factors is None else factors.columns(),
            }
        )

    def _run_drift(
        self, dataset_1: TDataset, dataset_2: TDataset, config: DataevalShiftConfig
    ) -> DataevalShiftDriftOutputs:
        """Run MMD, CVM, and KS drift detection methods.

        Compares embeddings of`dataset_2` against`dataset_1`.

        Returns
        -------
        An object containing the outputs from MMD, CVM, and KS drift
        detectors.
        """

        # Drift feature extraction logic:
        # Use the same feature extractor + preprocessing on both datasets so “differences” reflect data shift.
        # Optionally fit PCA on reference embeddings (dataset_1) and apply same projection to both sides to
        # compare in lower-dimensional space without leaking information from dataset_2 into projection.
        fe = load_feature_extractor(device=config.device, model_spec=config.feature_extractor_spec)

        if len(dataset_1) < 2 or len(dataset_2) < 2:
            raise ValueError(
                "Dataset drift detection is computed using unbiased statistics which require "
                f"at least 2 datapoints, {min(len(dataset_1), len(dataset_2))} "
                "datapoints were provided. Please provide more images as datapoints."
            )
        extractor = TorchExtractor(fe.model, transforms=fe.transforms, device=config.device)
        emb_1 = Embeddings(
            dataset_1,
            extractor=extractor,
            batch_size=config.batch_size,
        )[:]

        emb_2 = Embeddings(
            dataset_2,
            extractor=extractor,
            batch_size=config.batch_size,
        )[:]

        n1, d1 = emb_1.shape

        if config.target_embedding_dim < d1:
            k_max = min(n1, d1)
            k = min(config.target_embedding_dim, k_max)

            if k != config.target_embedding_dim:
                logger.warning(
                    f"Requested target_embedding_dim={config.target_embedding_dim}, but PCA is limited to "
                    f"min(N_ref, D)={k_max} (N_ref={n1}, D={d1}). Using {k} components.",
                )

            if k < d1:
                proj = pca_projector(emb_1, out_dim=k)
                emb_1 = proj.transform(emb_1)
                emb_2 = proj.transform(emb_2)
        else:
            logger.warning(
                f"Cannot reduce embeddings to target_embedding_dim={config.target_embedding_dim}: feature "
                f"extractor already outputs {d1}-D embeddings. Returning {d1}-D embeddings without PCA.",
            )

        detectors = {
            "mmd": DriftMMD(device=config.device),
            "cvm": DriftUnivariate(method="cvm"),
            "ks": DriftUnivariate(method="ks"),
        }
        return DataevalShiftDriftOutputs.model_validate(
            {name: detector.fit(emb_1).predict(emb_2).data() for name, detector in detectors.items()}
        )

    def _run_ood(
        self, dataset_1: TDataset, dataset_2: TDataset, config: DataevalShiftConfig
    ) -> DataevalShiftOODOutputs:
        """Run Autoencoder (AE) based Out-of-Distribution (OOD) detection.

         Trains an AE on`dataset_1` and then detects OOD samples in
        `dataset_2`.

        Returns
        -------
        An object containing the outputs from the OOD AE detector.
        """
        # OOD feature extraction logic:
        # Embed both datasets with the same feature extractor so OOD scoring compares like-with-like.
        # consistent space. Optionally compress embeddings with PCA fitted on reference set (dataset_1).
        fe = load_feature_extractor(device=config.device, model_spec=config.feature_extractor_spec)
        extractor = TorchExtractor(fe.model, transforms=fe.transforms, device=config.device)
        emb_1 = Embeddings(
            dataset_1,
            extractor=extractor,
            batch_size=config.batch_size,
        )[:]

        emb_2 = Embeddings(
            dataset_2,
            extractor=extractor,
            batch_size=config.batch_size,
        )[:]

        n1, d = emb_1.shape

        if config.target_embedding_dim < d:
            k_max = min(n1, d)
            k = min(config.target_embedding_dim, k_max)

            if k != config.target_embedding_dim:
                logger.warning(
                    f"Requested target_embedding_dim={config.target_embedding_dim}, but PCA is limited to "
                    f"min(N_ref, D)={k_max} (N_ref={n1}, D={d}). Using {k} components.",
                )

            if k < d:
                proj = pca_projector(emb_1, out_dim=k)
                emb_1 = proj.transform(emb_1)
                emb_2 = proj.transform(emb_2)
        else:
            logger.warning(
                f"Cannot reduce embeddings to target_embedding_dim={config.target_embedding_dim}: feature "
                f"extractor already outputs {d}-D embeddings. Returning {d}-D embeddings without PCA.",
            )

        detectors = {"ood_knn": OODKNeighbors(k=min(10, n1 - 1), threshold_perc=99, distance_metric="cosine")}

        for detector in detectors.values():
            detector.fit(emb_1)

        return DataevalShiftOODOutputs.model_validate(
            {name: detector.predict(emb_2).data() for name, detector in detectors.items()}
        )


def _ood_previews(dataset: gen.Dataset[Any, Any, Any], ood: DataevalShiftOODOutputs) -> dict[str, Image]:
    """Thumbnail grid per OOD method, skipping methods with nothing flagged or a failed preview."""
    previews = {}
    for method, output in ood:
        try:
            preview = _ood_preview(dataset, output.is_ood, output.instance_score)
        except Exception:  # noqa: BLE001 - previews are best-effort
            # Thumbnails are best-effort; never lose the drift and OOD results over them.
            logger.warning("OOD thumbnail preview for %s failed; continuing without it.", method, exc_info=True)
            continue
        if preview is not None:
            previews[method] = preview
    return previews


def _ood_preview(dataset: gen.Dataset[Any, Any, Any], is_ood: np.ndarray, instance_score: np.ndarray) -> Image | None:
    """Thumbnail grid of the top flagged images, labelled with index and score, or None."""
    idxs = top_ood_indices(is_ood, instance_score)[:OOD_PREVIEW_COUNT]
    if not idxs:
        return None
    per_row = min(4, len(idxs))
    rows = -(-len(idxs) // per_row)
    fig = dep.plot(
        dataset,
        backend="matplotlib",  # always a Figure, whatever the user's default dataeval_plots backend
        indices=idxs,
        images_per_row=per_row,
        figsize=(3 * per_row, 3.3 * rows),
        show_metadata=["index", "score"],
        additional_metadata=[{"index": i, "score": f"{instance_score[i]:.3f}"} for i in idxs],
    )
    if not isinstance(fig, matplotlib.figure.Figure):
        raise TypeError(f"Expected a matplotlib Figure from dataeval_plots, got {type(fig).__name__}")
    plt.close(fig)  # closed figures still save; avoids leaking open figures per run
    # Convert here, not in output validation, so a conversion failure stays inside the caller's try.
    return _to_image(fig)


def collect_drift(
    deck: str, drift_outputs: DataevalShiftDriftOutputs, *, dataset_ids: list[str]
) -> dict[str, Any]:  # pragma: no cover
    """Generate Gradient compliant kwargs for drift detection results.

    Uses outputs from MMD, KS, and CVM methods.

    Parameters
    ----------
    drift_outputs
        Outputs from the drift detection methods (MMD, KS, CVM).
    dataset_ids
        A list containing the IDs of the two datasets being compared.

    Returns
    -------
    A dictionary representing a`SectionByItem` slide, containing
    drift analysis text and a corresponding DataFrame.
    """
    drift_fields = {
        field_name: {
            "drifted": field_value.drifted,
            "distance": field_value.distance,
            "p_val": field_value.details["p_val"],
        }
        for field_name, field_value in drift_outputs
    }

    any_drift = any(d["drifted"] for d in drift_fields.values())

    drift_df = pd.DataFrame(
        {
            "Method": [drift_output[0] for drift_output in drift_outputs],
            "Has drifted?": ["Yes" if d["drifted"] else "No" for d in drift_fields.values()],
            "Test statistic": [d["distance"] for d in drift_fields.values()],
            "P-value": [d["p_val"] for d in drift_fields.values()],
        },
    )

    title = f"Dataset 1: {dataset_ids[0]} - Dataset 2: {dataset_ids[1]} | Category: Dataset Shift"
    heading = "Metric: Drift"
    text = [
        [gd.SubText("Result:", bold=True)],
        f"• {dataset_ids[1]} has{' ' if any_drift else ' not '}drifted from {dataset_ids[0]}",
        [gd.SubText("Tests for:", bold=True)],
        "• Covariate shift",
        [gd.SubText("Risks:", bold=True)],
        "• Degradation of model performance",
        "• Real-world performance no longer meets performance requirements",
        [gd.SubText("Action:", bold=True)],
        f"• {'Retrain model (augmentation, transfer learning)' if any_drift else 'No action required'}",
    ]
    content = [gd.Text(t, fontsize=16) for t in text]

    return {
        "deck": deck,
        "layout_name": "SectionByItem",
        "layout_arguments": {
            gd.SectionByItem.ArgKeys.TITLE.value: title,
            gd.SectionByItem.ArgKeys.LINE_SECTION_HEADING.value: heading,
            gd.SectionByItem.ArgKeys.LINE_SECTION_BODY.value: content,
            gd.SectionByItem.ArgKeys.ITEM_SECTION_BODY.value: drift_df,
        },
    }


def collect_ood(
    deck: str, ood_outputs: DataevalShiftOODOutputs, *, dataset_ids: list[str]
) -> dict[str, Any]:  # pragma: no cover
    """Parse OOD results into a report-consumable slide.

    Creates a table showing the number of OOD samples and the threshold
    used for their calculation.
    Note: Image path access and index retrieval from the dataset are not
    currently implemented.

    Parameters
    ----------
    ood_outputs
        Outputs from the OOD detection methods, containing`is_ood`,
        `instance_scores`, and`feature_scores`.
    dataset_ids
        A list containing the IDs of the two datasets.

    Returns
    -------
    A dictionary representing a`SectionByItem` slide, containing
    OOD analysis text and a corresponding DataFrame.
    """
    ood_fields = {
        field_name: {"is_ood": field_value.is_ood, "instance_score": field_value.instance_score}
        for field_name, field_value in ood_outputs
        if hasattr(field_value, "is_ood") and hasattr(field_value, "instance_score")
    }

    percents = np.array([round(np.sum(x["is_ood"]) * 100 / len(x["is_ood"]), 1) for x in ood_fields.values()])
    counts = np.array([np.sum(x["is_ood"], dtype=int) for x in ood_fields.values()])

    # NOTE: Not the true threshold. Currently not available in OODOutput so smallest score found in outliers used
    # Gets minimum of outlier-only scores or takes max of all scores if no outliers
    thresholds = [
        np.min(x["instance_score"][x["is_ood"]]) if sum(x["is_ood"]) else np.max(x["instance_score"])
        for x in ood_fields.values()
    ]

    ood_df = pd.DataFrame(
        {
            "Method": [ood_output[0] for ood_output in ood_outputs],
            "OOD Count": counts,
            "OOD Percent": percents,
            "Threshold": thresholds,
        },
    )

    title = f"Dataset 1: {dataset_ids[0]} - Dataset 2: {dataset_ids[1]} | Category: Dataset Shift"
    heading = "Metric: Out-of-distribution (OOD)"
    text = [
        [gd.SubText("Result:", bold=True)],
        f"• {max(percents)}% OOD images were found in {dataset_ids[1]}",
        [gd.SubText("Tests for:", bold=True)],
        f"• {dataset_ids[1]} data that is OOD from {dataset_ids[0]}",
        [gd.SubText("Risks:", bold=True)],
        "• Degradation of model performance",
        "• Real-world performance no longer meets requirements",
        [gd.SubText("Action:", bold=True)],
        f"• {'Retrain model (augmentation, transfer learning)' if sum(percents) else 'No action required'}",
        f"{'• Examine OOD samples to learn source of covariate shift' if sum(percents) else ''}",
    ]

    content = [gd.Text(t, fontsize=16) for t in text]

    return {
        "deck": deck,
        "layout_name": "SectionByItem",
        "layout_arguments": {
            gd.SectionByItem.ArgKeys.TITLE.value: title,
            gd.SectionByItem.ArgKeys.LINE_SECTION_HALF.value: True,
            gd.SectionByItem.ArgKeys.LINE_SECTION_HEADING.value: heading,
            gd.SectionByItem.ArgKeys.LINE_SECTION_BODY.value: content,
            gd.SectionByItem.ArgKeys.ITEM_SECTION_BODY.value: ood_df,
        },
    }


# ============================================================================
# Markdown Report Generation Functions
# ============================================================================


def collect_drift_md(
    md: MarkdownOutput,
    drift_outputs: DataevalShiftDriftOutputs,
    *,
    dataset_ids: list[str],
) -> None:
    """Generate Markdown content for drift detection results.

    Uses outputs from MMD, KS, and CVM methods.

    Parameters
    ----------
    md : MarkdownOutput
        The MarkdownOutput instance to add content to.
    drift_outputs : DataevalShiftDriftOutputs
        Outputs from the drift detection methods (MMD, KS, CVM).
    dataset_ids : list[str]
        A list containing the IDs of the two datasets being compared.
    """
    drift_fields = {
        field_name: {
            "drifted": field_value.drifted,
            "distance": field_value.distance,
            "p_val": field_value.details["p_val"],
            "feature_drift": field_value.details.get("feature_drift", None),
        }
        for field_name, field_value in drift_outputs
    }

    any_drift = any(d["drifted"] for d in drift_fields.values())

    md.add_text(f"**Dataset 1**: {dataset_ids[0]}")
    md.add_text(f"**Dataset 2**: {dataset_ids[1]}")
    md.add_text("**Category**: Dataset Shift")

    md.add_section(heading="Drift Detection")
    md.add_text(f"**Result:** {dataset_ids[1]} has{' ' if any_drift else ' not '}drifted from {dataset_ids[0]}")
    md.add_blank_line()
    md.add_text("**Tests for:**")
    md.add_bulleted_list(["Covariate shift"])
    md.add_text("**Risks:**")
    md.add_bulleted_list(
        [
            "Degradation of model performance",
            "Real-world performance no longer meets performance requirements",
        ]
    )
    md.add_text("**Action:**")
    action = "Retrain model (augmentation, transfer learning)" if any_drift else "No action required"
    md.add_bulleted_list([action])

    md.add_subsection(heading="Drift Test Results")
    rows = [
        [
            field_name,
            "Yes" if d["drifted"] else "No",
            f"{d['distance']:.6f}",
            f"{d['p_val']:.6f}",
            str(int(np.sum(d["feature_drift"]))) if d["feature_drift"] is not None else "N/A",
        ]
        for field_name, d in drift_fields.items()
    ]
    md.add_table(
        headers=[
            "Method",
            "Has drifted?",
            "Test statistic",
            "P-value (KS/CVM: mean over features)",
            "Features drifted",
        ],
        rows=rows,
    )


def collect_ood_md(
    md: MarkdownOutput,
    ood_outputs: DataevalShiftOODOutputs,
    *,
    dataset_ids: list[str],
    previews: dict[str, Image] | None = None,
) -> None:
    """Generate Markdown content for OOD detection results.

    Creates a table showing the number of OOD samples and the threshold
    used for their calculation.

    Parameters
    ----------
    md : MarkdownOutput
        The MarkdownOutput instance to add content to.
    ood_outputs : DataevalShiftOODOutputs
        Outputs from the OOD detection methods, containing `is_ood`,
        `instance_scores`, and `feature_scores`.
    dataset_ids : list[str]
        A list containing the IDs of the two datasets.
    previews : dict[str, Image] or None
        Thumbnail grids of the top flagged images, keyed by OOD method.
    """
    previews = previews or {}
    ood_fields = {
        field_name: {
            "is_ood": field_value.is_ood,
            "instance_score": field_value.instance_score,
        }
        for field_name, field_value in ood_outputs
        if hasattr(field_value, "is_ood") and hasattr(field_value, "instance_score")
    }

    percents = np.array([round(np.sum(x["is_ood"]) * 100 / len(x["is_ood"]), 1) for x in ood_fields.values()])
    counts = np.array([np.sum(x["is_ood"], dtype=int) for x in ood_fields.values()])

    # NOTE: Not the true threshold. Currently not available in OODOutput so smallest score found in outliers used
    # Gets minimum of outlier-only scores or takes max of all scores if no outliers
    thresholds = [
        (np.min(x["instance_score"][x["is_ood"]]) if sum(x["is_ood"]) else np.max(x["instance_score"]))
        for x in ood_fields.values()
    ]

    md.add_section(heading="Out-of-Distribution (OOD) Detection")
    md.add_text(f"**Result:** {max(percents)}% OOD images were found in {dataset_ids[1]}")
    md.add_blank_line()
    md.add_text("**Tests for:**")
    md.add_bulleted_list([f"{dataset_ids[1]} data that is OOD from {dataset_ids[0]}"])
    md.add_text("**Risks:**")
    md.add_bulleted_list(
        [
            "Degradation of model performance",
            "Real-world performance no longer meets requirements",
        ]
    )
    md.add_text("**Action:**")
    actions = []
    if sum(percents):
        actions.append("Retrain model (augmentation, transfer learning)")
        actions.append("Examine OOD samples to learn source of covariate shift")
    else:
        actions.append("No action required")
    md.add_bulleted_list(actions)

    md.add_subsection(heading="OOD Test Results")
    rows = [
        [
            ood_output[0],
            str(counts[idx]),
            f"{percents[idx]:.1f}%",
            f"{thresholds[idx]:.6f}",
        ]
        for idx, ood_output in enumerate(ood_outputs)
    ]
    md.add_table(
        headers=["Method", "OOD Count", "OOD Percent", "Threshold (approx.)"],
        rows=rows,
    )
    md.add_text(
        "Threshold is approximate: DataEval does not report the true threshold, so this is the lowest score among "
        "the flagged images, or the highest score overall when none are flagged."
    )

    for method, output in ood_outputs:
        if not isinstance(output, DataevalShiftOODKNNOutput):
            continue
        ranked = top_ood_indices(output.is_ood, output.instance_score)
        if not ranked:
            continue
        md.add_subsection(heading=f"Flagged Images ({method})")
        shown = min(len(ranked), OOD_PREVIEW_COUNT)
        listed = min(len(ranked), OOD_TABLE_LIMIT)
        preview = previews.get(method)
        if preview is not None:
            md.add_text(
                f"Top {shown} of {len(ranked)} flagged images in {dataset_ids[1]} by OOD score; "
                + (
                    f"all {len(ranked)} are listed in the table below."
                    if listed == len(ranked)
                    else f"the top {listed} are listed in the table below."
                )
            )
            # Photo thumbnails: JPEG is several times smaller than PNG here; charts stay PNG.
            md.add_embedded_image(
                temp_image_file(preview.convert("RGB"), suffix=".jpg"),
                alt_text=f"Top OOD images ({method})",
                remove_source=True,
            )
        else:
            md.add_text("Thumbnails unavailable for this run.")
        if listed < len(ranked):
            md.add_text(f"Showing top {listed} of {len(ranked)} flagged images.")
        md.add_table(
            headers=["Rank", "Image index", "OOD score"],
            rows=[[str(rank), str(i), f"{output.instance_score[i]:.6f}"] for rank, i in enumerate(ranked[:listed], 1)],
        )
