import logging
import shutil
from collections import defaultdict
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import uuid4

import numpy as np
import pandas as pd
import polars as pl
from dataeval import Metadata
from dataeval.core import image_stats, label_stats
from dataeval.flags import ImageStats
from dataeval.quality import Outliers
from dataeval.types import SourceIndex
from dataeval.utils.thresholds import ZScoreThreshold
from pydantic import Field

if TYPE_CHECKING:
    from dataeval.core import LabelStatsResult, StatsResult
    from dataeval.quality import DuplicatesOutput


from checkmaite import cache_path
from checkmaite.core._common.datum_factors import DatumFactorCollector, datum_factor_batch, warn_skipped_factors
from checkmaite.core._common.datum_ids import dataset_datum_ids
from checkmaite.core._utils import (
    CHECKMAITE_PLUGINS_UNSUPPORTED_INSTALL_HINT,
    deprecated,
    requires_optional_dependency,
    squash_repeated_warnings,
)
from checkmaite.core.analytics_store._schema import (
    BaseRecord,
    PerExampleRecord,
    RecordBatch,
)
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
from checkmaite.core.report._plotting_utils import (
    DIMENSION_LIST,
    RATIO_LIST,
    VISUAL_LIST,
    collect_issues,
    create_metric_dataframe_data,
    label_table,
    plot_blank_or_single_image,
    plot_stat_metrics,
    prepare_histograms,
    prepare_ratio_histograms,
    split_into_chunks,
)

logger = logging.getLogger(__name__)


def _normalize_duplicates_output(duplicates: "DuplicatesOutput") -> dict[str, Sequence[Sequence[int]] | None]:
    """
    Normalize duplicates output into a single-dataset index format.

    This helper converts the duplicates result into `{"exact": ..., "near": ...}` where
    each entry is a sequence of groups and each group is a sequence of `int` indices
    referring to items within a single dataset. This is the only form supported by the
    reporting and downstream consumers.

    If the duplicates output contains non-`int` identifiers (e.g., tuples/records that
    encode dataset membership), that indicates a cross-dataset duplicate check. Those
    are not supported yet and will raise a `TypeError`.
    """

    exact = duplicates.exact
    near = duplicates.near

    if len(exact) > 0:
        # exact is Sequence[Sequence[int]]
        if not isinstance(exact[0][0], int):
            raise TypeError("Cross-dataset exact-duplicate checks not currently supported.")
        exact_norm = cast(Sequence[Sequence[int]], [list(group) for group in exact])
    else:
        exact_norm = None

    if len(near) == 0:
        near_norm = None
    else:
        near_norm: Sequence[Sequence[int]] | None = []
        # near is Sequence[tuple[Sequence[int], Sequence[str]]]
        for group in near:
            if not isinstance(group[0][0], int):
                raise TypeError("Cross-dataset near-duplicate checks not currently supported.")
            indices = cast(Sequence[int], group[0])
            near_norm.append(list(indices))

    return {"exact": exact_norm, "near": near_norm}


class DataevalCleaningRecord(BaseRecord, table_name="dataeval_cleaning"):
    """Record for DataevalCleaning capability results.

    Stores dataset quality metrics including duplicates, outliers,
    label statistics, image geometry, and visual properties.
    """

    dataset_id: str

    # Exact/near duplicates inflate effective dataset size and bias training.
    exact_duplicate_count: int
    exact_duplicate_ratio: float
    near_duplicate_count: int
    near_duplicate_ratio: float

    # Outlier counts quantify how many images deviate statistically, signalling data collection issues.
    image_outlier_count: int
    image_outlier_ratio: float

    # Basic dataset dimensions needed to contextualise all other metrics.
    class_count: int
    label_count: int
    image_count: int

    # Target outliers (for object detection only)
    # Separately tracked because bounding-box outliers have different causes than image-level ones.
    target_outlier_count: int | None = None
    target_outlier_ratio: float | None = None

    # Mean resolution reveals the pixel budget available for learning; large std_aspect_ratio
    # signals mixed orientations that will require aggressive cropping or padding.
    mean_width: float
    mean_height: float
    std_aspect_ratio: float

    # Brightness, contrast, and sharpness are the three strongest predictors of visual
    # quality issues. Together they characterise lighting, dynamic range, and focus.
    mean_brightness: float
    mean_contrast: float
    mean_sharpness: float

    # Imbalance ratio (max/min class count) is a single number that captures skew;
    # min/max counts anchor it to absolute sample sizes so analysts can judge severity.
    class_imbalance_ratio: float
    min_class_image_count: int
    max_class_image_count: int

    # Distinguishes classification (~1.0) from sparse OD (~5) from dense OD (~50+).
    mean_labels_per_image: float


class DataevalCleaningConfig(CapabilityConfigBase):
    """Configuration options for the Cleaning capability."""

    per_example: bool = Field(
        default=True,
        description=(
            "Also identify every datum so per-image statistics, outliers and duplicate groups are written to the "
            "analytics store's per-example tables, with the datums' metadata factors (datum_factors)."
        ),
    )


# Per-image statistics written to ``dataeval_cleaning_per_datum``, by the outputs they come from.
_PER_DATUM_DIMENSION_STATS = ("width", "height", "channels", "size", "aspect_ratio", "depth")
_PER_DATUM_VISUAL_STATS = ("brightness", "contrast", "darkness", "sharpness", "missing", "zeros")


class DataevalCleaningPerDatumRecord(PerExampleRecord, table_name="dataeval_cleaning_per_datum"):
    """One row per image of a DataEval Cleaning run: its statistics, outlier flag and duplicate membership.

    Statistics are as in the cleaning report (brightness and darkness on the
    0-255 display range). ``is_outlier`` is true when any of the image's
    dimension or visual statistics is a z-score outlier; the statistics
    are in ``dataeval_cleaning_outliers``. ``is_exact_duplicate`` and
    ``is_near_duplicate`` mark membership of a duplicate group; the groups are
    in ``dataeval_cleaning_duplicates``.
    """

    dataset_id: str
    label_count: int
    width: float | None
    height: float | None
    channels: float | None
    size: float | None
    aspect_ratio: float | None
    depth: float | None
    brightness: float | None
    contrast: float | None
    darkness: float | None
    sharpness: float | None
    missing: float | None
    zeros: float | None
    is_outlier: bool
    outlier_count: int
    is_exact_duplicate: bool
    is_near_duplicate: bool


class DataevalCleaningOutlierRecord(PerExampleRecord, table_name="dataeval_cleaning_outliers"):
    """One row per outlying statistic of an image, or of a box when ``box_index`` is set.

    ``box_index`` is the box's position among the image's targets (object
    detection only). ``metric_value`` is the statistic's value; ``ratio_*``
    metrics are box-to-image ratios above 1, which a box inside its image
    cannot have.
    """

    dataset_id: str
    box_index: int | None = None
    metric_name: str
    metric_value: float | None


class DataevalCleaningDuplicateRecord(PerExampleRecord, table_name="dataeval_cleaning_duplicates"):
    """One row per member of a duplicate group of a DataEval Cleaning run.

    ``kind`` is ``"exact"`` (identical pixels) or ``"near"`` (perceptually
    similar). Datums with the same ``kind`` and ``group_id`` are duplicates of
    each other.
    """

    dataset_id: str
    kind: Literal["exact", "near"]
    group_id: int


class DataevalCleaningDuplicatesOutputs(CapabilityOutputsBase):
    exact: Sequence[Sequence[int]] | None
    near: Sequence[Sequence[int]] | None


class DataevalCleaningDimensionStatsOutputs(CapabilityOutputsBase):
    # Dataeval ImageStats.DIMENSION
    offset_x: np.ndarray
    offset_y: np.ndarray
    width: np.ndarray
    height: np.ndarray
    channels: np.ndarray
    size: np.ndarray
    aspect_ratio: np.ndarray
    depth: np.ndarray
    center: np.ndarray
    distance_center: np.ndarray
    distance_edge: np.ndarray
    invalid_box: np.ndarray


class DataevalCleaningVisualStatsOutputs(CapabilityOutputsBase):
    # Dataeval ImageStats.VISUAL
    brightness: np.ndarray
    contrast: np.ndarray
    darkness: np.ndarray
    sharpness: np.ndarray
    percentiles: np.ndarray
    # Dataeval ImageStats.PIXEL_ZEROS | ImageStats.PIXEL_MISSING
    # TODO: Should we add others ImageStats.PIXEL ?
    # - mean, std, var, skew, kurt, entropy, histogram
    missing: np.ndarray
    zeros: np.ndarray


class DataevalCleaningStatsOutputs(CapabilityOutputsBase):
    source_index: Sequence[SourceIndex]
    object_count: list[int]
    image_count: int
    invalid_box_count: list[int]
    dim_stats: DataevalCleaningDimensionStatsOutputs
    vis_stats: DataevalCleaningVisualStatsOutputs
    ratio_stats: DataevalCleaningDimensionStatsOutputs | None = None


class DataevalCleaningLabelStatsOutputs(CapabilityOutputsBase):
    label_counts_per_class: Mapping[int, int]
    label_counts_per_image: Sequence[int]
    image_counts_per_class: Mapping[int, int]
    image_indices_per_class: Mapping[int, Sequence[int]]
    image_count: int
    class_count: int
    label_count: int
    class_names: Sequence[str]
    # TODO: Add these stats
    # classes_per_image: Sequence[Sequence[int]]
    # empty_image_indices: Sequence[int]
    # empty_image_count: int


class DataevalCleaningOutputs(CapabilityOutputsBase):
    """Cleaning results.

    ``datum_ids`` and ``datum_id_schemes`` identify the dataset's datums by
    position, when the config's ``per_example`` is set, and
    ``datum_factors`` holds their metadata factors, as columns for the
    ``datum_factors`` table.
    """

    duplicates: DataevalCleaningDuplicatesOutputs
    image_outliers: dict[int, dict[str, float]]

    image_stats: DataevalCleaningStatsOutputs

    label_stats: DataevalCleaningLabelStatsOutputs
    box_outliers: dict[int, dict[str, float]] | None
    box_stats: DataevalCleaningStatsOutputs | None
    datum_ids: list[str] | None = None
    datum_id_schemes: list[str] | None = None
    datum_factors: dict[str, list[Any]] | None = None


class DataevalCleaningRun(CapabilityRunBase[DataevalCleaningConfig, DataevalCleaningOutputs]):
    config: DataevalCleaningConfig
    outputs: DataevalCleaningOutputs

    def extract_per_example(self) -> list[RecordBatch]:
        """Extract per-image statistics and flags, outlying statistics, duplicate groups and ``datum_factors``."""
        outputs = self.outputs
        if outputs.datum_ids is None or outputs.datum_id_schemes is None:
            return []
        ids = pl.Series("datum_id", outputs.datum_ids, dtype=pl.String)
        schemes = pl.Series("datum_id_scheme", outputs.datum_id_schemes, dtype=pl.String)
        tables: list[tuple[type[PerExampleRecord], dict[str, Any]]] = [
            (DataevalCleaningPerDatumRecord, _per_datum_columns(outputs, len(ids))),
            (DataevalCleaningOutlierRecord, _outlier_columns(outputs)),
            (DataevalCleaningDuplicateRecord, _duplicate_columns(outputs)),
        ]
        batches = []
        for record_type, columns in tables:
            datum_index = pl.Series("datum_index", columns.pop("datum_index"), dtype=pl.Int64)
            if not len(datum_index):
                continue
            batches.append(
                RecordBatch.from_columns(
                    record_type,
                    {
                        "run_uid": self.run_uid,
                        "dataset_id": self.dataset_metadata[0]["id"],
                        "datum_index": datum_index,
                        "datum_id": ids.gather(datum_index),
                        "datum_id_scheme": schemes.gather(datum_index),
                        **columns,
                    },
                )
            )
        if outputs.datum_factors is not None:
            factors = datum_factor_batch(
                outputs.datum_factors,
                dataset_id=self.dataset_metadata[0]["id"],
                datum_ids=ids,
                datum_id_schemes=schemes,
            )
            batches.extend([factors] if factors is not None else [])
        return batches

    @requires_optional_dependency("gradient", install_hint=CHECKMAITE_PLUGINS_UNSUPPORTED_INSTALL_HINT)
    @deprecated(replacement="collect_md_report")
    def collect_report_consumables(self, threshold: float) -> list[dict[str, Any]]:  # noqa: ARG002 # pragma: no cover
        """Collect reports for duplicates and outliers for image and target data.

        Parameters
        ----------
        threshold
            Minimum acceptable score. Results meeting or exceeding `threshold` are considered acceptable.
            Results below `threshold` require further inspection or are treated as failures.

        Returns
        -------
            A list of slide definitions for the full report.
        """

        deck = self.capability_id

        table_of_contents = generate_table_of_contents(deck)

        outputs = self.outputs

        index2label = self.dataset_metadata[0]["index2label"]  # pyright: ignore[reportTypedDictNotRequiredAccess]
        dataset_id = self.dataset_metadata[0]["id"]

        duplicates = generate_duplicates_report(
            deck=deck, duplicates=outputs.duplicates, dataset_size=outputs.label_stats.image_count
        )
        stat_list = generate_stats_report(
            deck=deck,
            img_stats=outputs.image_stats,
            label_stats=outputs.label_stats,
            box_stats=outputs.box_stats if outputs.box_stats is not None else None,
            index2label=index2label,
        )
        image_list = generate_image_outliers_report(
            deck=deck,
            img_outliers=outputs.image_outliers,
            img_stats=outputs.image_stats,
            dataset_size=outputs.label_stats.image_count,
        )

        if outputs.box_stats is not None:
            target_list = generate_target_outliers_report(
                deck=deck,
                target_outliers=outputs.box_outliers,
                box_stats=outputs.box_stats,
                total_targets=outputs.label_stats.label_count,
            )

            return [
                table_of_contents,
                duplicates,
                stat_list[0],
                *image_list[0:],
                *stat_list[1:],
                *target_list[0:],
                generate_next_steps_report(deck=deck, dataset_id=dataset_id),
            ]

        return [
            table_of_contents,
            duplicates,
            stat_list[0],
            *image_list[0:],
            *stat_list[1:],
            generate_next_steps_report(deck=deck, dataset_id=dataset_id),
        ]

    def collect_md_report(self, threshold: float) -> InlineTextReport:
        """Collect Markdown-formatted report for duplicates and outliers.

        Parameters
        ----------
        threshold : float
            Present for the shared report API; cleaning results have no threshold-based interpretation.

        Returns
        -------
        InlineTextReport
            Typed inline Markdown report.
        """
        _ = threshold  # TODO: Remove threshold as a keyword argument in a future MR.

        outputs = self.outputs
        dataset_id = self.dataset_metadata[0]["id"]
        index2label = self.dataset_metadata[0]["index2label"]  # pyright: ignore[reportTypedDictNotRequiredAccess]

        artifact_dir = Path(cache_path() / "cleaning-artifacts" / self.run_uid / uuid4().hex)
        artifact_dir.mkdir(parents=True, exist_ok=True)

        try:
            md = MarkdownOutput(f"Dataset Cleaning Analysis - {dataset_id}")

            generate_table_of_contents_md(md)

            md.add_section_divider()
            generate_duplicates_report_md(md, outputs.duplicates, outputs.label_stats.image_count)

            md.add_section_divider()
            generate_image_property_histograms_report_md(
                md,
                img_stats=outputs.image_stats,
                artifact_dir=artifact_dir,
            )

            md.add_section_divider()
            generate_image_outliers_report_md(
                md,
                img_outliers=outputs.image_outliers,
                img_stats=outputs.image_stats,
                dataset_size=outputs.label_stats.image_count,
            )

            md.add_section_divider()
            generate_label_analysis_report_md(
                md,
                label_stats=outputs.label_stats,
                index2label=index2label,
            )

            if outputs.box_stats is not None:
                md.add_section_divider()
                generate_target_property_histograms_report_md(
                    md,
                    box_stats=outputs.box_stats,
                    artifact_dir=artifact_dir,
                )

                md.add_section_divider()
                generate_target_outliers_report_md(
                    md,
                    target_outliers=outputs.box_outliers,
                    box_stats=outputs.box_stats,
                    total_targets=outputs.label_stats.label_count,
                )

            md.add_section_divider()
            generate_next_steps_report_md(md, dataset_id)
            md.add_provenance(self)
            content = md.render()
        finally:
            shutil.rmtree(artifact_dir, ignore_errors=True)
            with suppress(OSError):
                artifact_dir.parent.rmdir()

        return InlineTextReport(
            media_type="text/markdown",
            content=content,
            filename=f"{self.capability_id}.md",
        )

    def extract(self) -> list[DataevalCleaningRecord]:
        """Extract metrics from this DataevalCleaning run.

        Returns a single record for the dataset used in this run.
        """
        outputs = self.outputs

        total_images = outputs.label_stats.image_count
        duplicates = outputs.duplicates
        exact_dup_count = sum(len(d) for d in duplicates.exact) if duplicates.exact is not None else 0
        near_dup_count = sum(len(d) for d in duplicates.near) if duplicates.near is not None else 0
        img_outlier_count = len(outputs.image_outliers)

        # Handle optional target outliers (for object detection)
        target_outlier_count: int | None = None
        target_outlier_ratio: float | None = None
        if outputs.box_outliers is not None:
            total_targets = outputs.label_stats.label_count
            target_outlier_count = len(outputs.box_outliers)
            target_outlier_ratio = target_outlier_count / total_targets if total_targets > 0 else 0.0

        widths = outputs.image_stats.dim_stats.width.astype(float)
        heights = outputs.image_stats.dim_stats.height.astype(float)
        aspect_ratios = outputs.image_stats.dim_stats.aspect_ratio.astype(float)

        brightness = outputs.image_stats.vis_stats.brightness.astype(float)
        contrast = outputs.image_stats.vis_stats.contrast.astype(float)
        sharpness = outputs.image_stats.vis_stats.sharpness.astype(float)

        image_counts_per_class = outputs.label_stats.image_counts_per_class
        # DataEval lists every class in index2label, including ones with no images. Keep the
        # ratio over the classes that appear so a single absent class doesn't make it inf.
        class_image_counts = [count for count in image_counts_per_class.values() if count > 0] or [0]
        min_class_count = min(class_image_counts)
        max_class_count = max(class_image_counts)
        imbalance_ratio = float(max_class_count) / min_class_count if min_class_count > 0 else float("inf")

        return [
            DataevalCleaningRecord(
                run_uid=self.run_uid,
                dataset_id=self.dataset_metadata[0]["id"],
                exact_duplicate_count=exact_dup_count,
                exact_duplicate_ratio=exact_dup_count / total_images if total_images > 0 else 0.0,
                near_duplicate_count=near_dup_count,
                near_duplicate_ratio=near_dup_count / total_images if total_images > 0 else 0.0,
                image_outlier_count=img_outlier_count,
                image_outlier_ratio=img_outlier_count / total_images if total_images > 0 else 0.0,
                class_count=outputs.label_stats.class_count,
                label_count=outputs.label_stats.label_count,
                image_count=total_images,
                target_outlier_count=target_outlier_count,
                target_outlier_ratio=target_outlier_ratio,
                mean_width=float(np.mean(widths)),
                mean_height=float(np.mean(heights)),
                std_aspect_ratio=float(np.std(aspect_ratios)),
                mean_brightness=float(np.mean(brightness)),
                mean_contrast=float(np.mean(contrast)),
                mean_sharpness=float(np.mean(sharpness)),
                class_imbalance_ratio=imbalance_ratio,
                min_class_image_count=min_class_count,
                max_class_image_count=max_class_count,
                mean_labels_per_image=outputs.label_stats.label_count / total_images if total_images > 0 else 0.0,
            )
        ]


def _per_datum_columns(outputs: DataevalCleaningOutputs, n_datums: int) -> dict[str, Any]:
    """Per-image statistics, outlier flags and duplicate flags, by datum index."""
    image_stats = outputs.image_stats
    rows = np.asarray([source.item for source in image_stats.source_index], dtype=np.int64)
    columns: dict[str, Any] = {"datum_index": np.arange(n_datums)}
    for group, names in (
        (image_stats.dim_stats, _PER_DATUM_DIMENSION_STATS),
        (image_stats.vis_stats, _PER_DATUM_VISUAL_STATS),
    ):
        for name in names:
            values = np.full(n_datums, np.nan)
            values[rows] = np.asarray(getattr(group, name), dtype=np.float64).reshape(len(rows))
            columns[name] = pl.Series(name, values).fill_nan(None)
    label_counts = np.zeros(n_datums, dtype=np.int64)
    per_image = np.asarray(outputs.label_stats.label_counts_per_image, dtype=np.int64)
    label_counts[: len(per_image)] = per_image
    columns["label_count"] = label_counts
    outlier_count = np.zeros(n_datums, dtype=np.int64)
    for index, metrics in outputs.image_outliers.items():
        outlier_count[int(index)] = len(metrics)
    columns["outlier_count"] = outlier_count
    columns["is_outlier"] = outlier_count > 0
    for kind in ("exact", "near"):
        flags = np.zeros(n_datums, dtype=bool)
        for group in getattr(outputs.duplicates, kind) or []:
            flags[np.asarray(group, dtype=np.int64)] = True
        columns[f"is_{kind}_duplicate"] = flags
    return columns


def _outlier_columns(outputs: DataevalCleaningOutputs) -> dict[str, list[Any]]:
    """One entry per outlying image or box statistic."""
    columns: dict[str, list[Any]] = {"datum_index": [], "box_index": [], "metric_name": [], "metric_value": []}
    sources: list[tuple[dict[int, dict[str, float]], DataevalCleaningStatsOutputs | None]] = [
        (outputs.image_outliers, None),
        (outputs.box_outliers or {}, outputs.box_stats),
    ]
    for outliers, box_stats in sources:
        for index, metrics in sorted(outliers.items()):
            source = box_stats.source_index[int(index)] if box_stats is not None else None
            for name, value in metrics.items():
                columns["datum_index"].append(int(source.item) if source is not None else int(index))
                columns["box_index"].append(None if source is None else source.target)
                columns["metric_name"].append(name)
                columns["metric_value"].append(float(value) if np.isfinite(value) else None)
    return columns


def _duplicate_columns(outputs: DataevalCleaningOutputs) -> dict[str, list[Any]]:
    columns: dict[str, list[Any]] = {"datum_index": [], "kind": [], "group_id": []}
    for kind in ("exact", "near"):
        for group_id, group in enumerate(getattr(outputs.duplicates, kind) or []):
            for index in group:
                columns["datum_index"].append(int(index))
                columns["kind"].append(kind)
                columns["group_id"].append(group_id)
    return columns


class DataevalCleaningBase(Capability[DataevalCleaningOutputs, TDataset, TModel, TMetric, DataevalCleaningConfig]):
    """
    Performs dataset cleaning by identifying duplicates (exact and near)
    as well as statistical outliers using various pixel and image
    statistics on the dataset.
    """

    _RUN_TYPE = DataevalCleaningRun
    cache_dependencies = ("dataeval",)
    # 2: config and outputs gained per-example datum IDs.
    version = "2"

    @classmethod
    def _create_config(cls) -> DataevalCleaningConfig:
        return DataevalCleaningConfig()

    @property
    def supports_datasets(self) -> Number:
        """Number of datasets this capability supports.

        Returns
        -------
        Number
            An enumeration value indicating dataset support.
        """
        return Number.ONE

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

    def _run_basic_stats(self, dataset: TDataset) -> tuple["StatsResult", "LabelStatsResult"]:
        """Compute statistics for the images in the dataset.

        Parameters
        ----------
        dataset : TDataset
            input dataset.

        Returns
        -------
        tuple[StatsResult, LabelStatsResult]
            Type containing hash, dimension, visual, and label statistics.
        """

        flags = (
            ImageStats.DIMENSION
            | ImageStats.HASH_XXHASH
            | ImageStats.HASH_PHASH
            | ImageStats.VISUAL
            | ImageStats.PIXEL_ZEROS
            | ImageStats.PIXEL_MISSING
        )

        # dataeval hasher does not work for images smaller than 8x8
        # pixels e.g. bbox, resulting in very noisy, repeated warnings.
        # instead we squash the repeated warnings into a single warning
        # and explain to the user what has happened.
        def is_small_perceptual_hash_warning(record: logging.LogRecord) -> bool:
            """Identify dataeval warnings related to perceptual hashing of too-small images."""
            if record.levelno != logging.WARNING:
                return False
            if not record.name.startswith("dataeval."):
                return False
            msg = record.getMessage().lower()
            # Keep this loose so it survives minor wording / formatting changes in dataeval.
            return "perceptual" in msg and "hash" in msg

        with squash_repeated_warnings("dataeval", is_small_perceptual_hash_warning) as filt:
            stats = image_stats(
                dataset,
                stats=flags,
                per_target=False,
            )
            logger.warning(
                f"Suppressed {filt.count} dataeval perceptual-hash warnings. "
                "This usually occurs when hashing very small crops (e.g., <8x8 px), "
                f"which cannot be perceptually hashed. Example warning: {filt.first}"
            )

        metadata = Metadata(dataset)
        # Kept for _datum_id_outputs, so datum IDs and factors need no second pass over the dataset.
        self._datum_metadata = metadata.raw

        label_stats_result = label_stats(
            metadata.class_labels,
            metadata.item_indices,
            index2label=metadata.index2label,
            image_count=len(dataset),
        )
        return stats, label_stats_result

    def _datum_id_outputs(self, dataset: TDataset, config: DataevalCleaningConfig) -> dict[str, Any]:
        """Return the per-example outputs: datum IDs, their schemes and ``datum_factors``; nothing when off.

        Uses the datum metadata DataEval read in :meth:`_run_basic_stats`, in
        this process, so neither the IDs nor the factors need another pass
        over the dataset. Failing that, it uses the dataset's ``get_metadata``,
        or else reads every datum once.
        """
        datum_metadata = getattr(self, "_datum_metadata", None)
        self._datum_metadata = None
        if not config.per_example:
            return {}
        if datum_metadata is not None and len(datum_metadata) != len(dataset):
            datum_metadata = None
        factors = DatumFactorCollector()
        datum_ids, schemes = dataset_datum_ids(dataset, datum_metadata=datum_metadata, factors=factors)
        warn_skipped_factors(factors.skipped, stacklevel=3)
        return {"datum_ids": datum_ids, "datum_id_schemes": schemes, "datum_factors": factors.columns()}

    def _compute_basic_outliers(self, stats: "StatsResult") -> dict[int, dict[str, float]]:
        """
        Compute z-score-based outliers for selected dimension and visual metrics.

        This method applies a z-score threshold of 3 to identify outliers
        in the dataset's statistics. It filters the results to include
        only categories defined in `DIMENSION_LIST` or `VISUAL_LIST`.

        Parameters
        ----------
        stats : StatsResult
            dataset statistics.

        Returns
        -------
        dict[int, dict[str, float]]
            A dictionary of outliers.
        """
        base_outliers = Outliers(outlier_threshold=ZScoreThreshold(3)).from_stats(stats)
        outliers_dict = defaultdict(dict)

        base_outliers_df = base_outliers[["item_index", "metric_name", "metric_value"]]
        for k, category, value in base_outliers_df.iter_rows():
            if category in DIMENSION_LIST or category in VISUAL_LIST:
                outliers_dict[k][category] = value

        return dict(outliers_dict)

    def _outlier_at_1(
        self,
        outlier_result: dict[int, dict[str, float]],
        stats: "StatsResult",
        categories: list[str],
    ) -> dict[int, dict[str, float]]:
        """
        Identifies outliers in a given metric.

        Enforces an upper threshold of 1.0 for ratio-based metrics when
        necessary. (A ratio of bounding-box to image should never exceed
        one as the bounding-box should always be contained inside the image.)

        This function performs a simple check to see if the value is
        greater than 1.0. If so, it flags the value as an outlier.

        Parameters
        ----------
        outlier_result : dict[int, dict[str, float]]
            The dictionary to store outlier results.
        stats : StatsResult
            Type containing dimension statistics.
        categories : list[str]
            List of categories to check.

        Returns
        -------
        dict[int, dict[str, float]]
            The updated outlier results dictionary.
        """
        for category in categories:
            data = stats["stats"][category]
            if over_1 := np.flatnonzero(data > 1).tolist():
                for idx in over_1:
                    if idx not in outlier_result:
                        outlier_result[idx] = {}
                    if f"ratio_{category}" not in outlier_result[idx]:
                        outlier_result[idx].update({f"ratio_{category}": float(data[idx])})

        return outlier_result

    def _dictionary_merge(
        self, dict1: dict[int, dict[str, float]], dict2: dict[int, dict[str, float]]
    ) -> dict[int, dict[str, float]]:
        """Merge two outlier result dictionaries together.

        Parameters
        ----------
        dict1 : dict[int, dict[str, float]]
            The first dictionary.
        dict2 : dict[int, dict[str, float]]
            The second dictionary.

        Returns
        -------
        dict[int, dict[str, float]]
            The merged dictionary.
        """
        for key, inner in dict2.items():
            if key in dict1:
                dict1[key].update(inner)
            else:
                dict1[key] = inner
        return dict1

    def _compute_ratio_outliers(self, stats: "StatsResult") -> dict[int, dict[str, float]]:
        """
        Compute z-score-based outliers for selected ratio metrics.

        This method applies a z-score threshold of 3 to identify outliers
        in the dataset's statistics. It filters the results to include
        only categories defined in `RATIO_LIST`.

        Parameters
        ----------
        stats : StatsResult
            Type containing dimension statistics.

        Returns
        -------
        dict[int, dict[str, float]]
            A dictionary of outliers.
        """
        outliers_dict = {}
        base_outliers = Outliers(outlier_threshold=ZScoreThreshold(3)).from_stats(stats)
        outliers_dict = defaultdict(dict)

        base_outliers_df = base_outliers[["item_index", "metric_name", "metric_value"]]
        for k, category, value in base_outliers_df.iter_rows():
            if category in RATIO_LIST:
                outliers_dict[k][category] = value

        return outliers_dict

    def _compute_box_outliers(self, box_stats: "StatsResult", ratiostats: "StatsResult") -> dict[int, dict[str, float]]:
        """
        Compute outliers related to bounding boxes.

        This includes standard visual/dimensional outliers from bounding
        box stats, as well as adjusted outliers for ratio metrics.

        Parameters
        ----------
        box_stats : StatsResult
            Bounding box dimension and visual statistics.
        ratiostats : StatsResult
            Ratio statistics.

        Returns
        -------
        dict[int, dict[str, float]]
            A dictionary of outliers.
        """

        box_result = self._compute_basic_outliers(box_stats)
        ratio_result = self._compute_ratio_outliers(ratiostats)

        ratio_categories = ["offset_x", "offset_y", "width", "height", "size"]
        adjusted_ratio_result = self._outlier_at_1(ratio_result, ratiostats, ratio_categories)

        return self._dictionary_merge(box_result, adjusted_ratio_result)

    def _get_common_stats(self, stats: "StatsResult") -> dict:
        return {
            key: stats[key]
            for key in [
                "source_index",
                "object_count",
                "image_count",
                "invalid_box_count",
            ]
        }

    def _get_img_stats(self, stats: "StatsResult") -> dict:
        common_img_stats = self._get_common_stats(stats)
        return common_img_stats | {
            "dim_stats": {key: stats["stats"][key] for key in DataevalCleaningDimensionStatsOutputs.model_fields},
            "vis_stats": {key: stats["stats"][key] for key in DataevalCleaningVisualStatsOutputs.model_fields},
        }

    def _get_box_stats(self, box_stats: "StatsResult", ratio_stats: "StatsResult") -> dict:
        common_box_stats = self._get_common_stats(box_stats)
        return common_box_stats | {
            "dim_stats": {key: box_stats["stats"][key] for key in DataevalCleaningDimensionStatsOutputs.model_fields},
            "vis_stats": {key: box_stats["stats"][key] for key in DataevalCleaningVisualStatsOutputs.model_fields},
            "ratio_stats": {
                key: ratio_stats["stats"][key] for key in DataevalCleaningDimensionStatsOutputs.model_fields
            },
        }

    def _convert_label_stats(self, label_stats_result: "LabelStatsResult") -> dict:
        index2label = label_stats_result["index2label"]
        return {
            key: list(index2label.values()) if key == "class_names" else label_stats_result[key]
            for key in DataevalCleaningLabelStatsOutputs.model_fields
        }


def add_slide(
    deck: str,
    title: str,
    text: gd.Text,
    metrics_subset: list[str],
    all_metrics: dict[str, list],
    total: int,
    is_images: bool = True,
) -> dict[str, Any]:  # pragma: no cover
    """Add a slide with a table of metrics to the report.

    Parameters
    ----------
    deck : str
        The deck to add the slide to.
    title : str
        The title of the slide.
    text : Text
        The text content of the slide.
    metrics_subset : list[str]
        A subset of metrics to display.
    all_metrics : dict[str, list]
        All available metrics.
    total : int
        The total number of items.
    is_images : bool, optional
        Whether the metrics are for images, by default True.

    Returns
    -------
    dict[str, Any]
        The slide definition.
    """
    metric_df = create_metric_dataframe_data(
        is_images=is_images, metrics_subset=metrics_subset, all_metrics=all_metrics, total=total
    )
    return gd.create_table_text_slide(deck=deck, title=title, text=text, data=metric_df)


def generate_table_of_contents(deck: str) -> dict[str, Any]:  # pragma: no cover
    """Generate a table of contents for the report.

    Returns
    -------
    dict[str, Any]
        The slide definition for the table of contents.
    """
    right_item = [
        "\n",
        "* Image Duplicate Analysis",
        "* Image Property Histograms",
        gd.Text("Used for adjusting the outlier analysis thresholds.", indent=1),
        "* Image Outlier Analysis",
        "* Label Analysis",
        "* Target Property Histograms",
        gd.Text("Used for adjusting the outlier analysis thresholds.", indent=1),
        "* Target Outlier Analysis",
        "* Next Steps",
    ]

    left_item = [
        "\n",
        "This report covers the following analyses:",
    ]
    return gd.create_two_item_text_slide(
        deck=deck, title="Table of Contents", left_item=left_item, right_item=right_item
    )


def generate_duplicates_report(
    deck: str, duplicates: DataevalCleaningDuplicatesOutputs, dataset_size: int
) -> dict[str, Any]:  # pragma: no cover
    """Generate a report for image duplicates.

    Parameters
    ----------
    deck
        Name of the slide deck
    duplicates
        The duplicate analysis outputs.
    dataset_size
        The total size of the dataset.

    Returns
    -------
    dict[str, Any]
        The slide definition for the duplicates report.
    """
    exact = duplicates.exact
    near = duplicates.near

    total_ed = sum(len(d) for d in exact) if exact is not None else 0
    total_nd = sum(len(d) for d in near) if near is not None else 0

    title = "Image Duplicate Analysis"

    duplicates_df = pd.DataFrame(
        {
            "": ["Percentage of Images", "Number of Images"],
            "Exact Duplicates": [
                f"{total_ed / dataset_size:.2%}",
                f"{total_ed}",
            ],
            "Near Duplicates": [
                f"{total_nd / dataset_size:.2%}",
                f"{total_nd}",
            ],
        }
    )

    content = gd.Text(
        [
            gd.SubText("Description: ", bold=True),
            gd.SubText("Identify images which are identical or almost identical.\n"),
        ],
        fontsize=22,
    )

    return gd.create_table_text_slide(deck=deck, title=title, text=content, data=duplicates_df)


def generate_stats_report(
    deck: str,
    img_stats: DataevalCleaningStatsOutputs,
    label_stats: DataevalCleaningLabelStatsOutputs,
    box_stats: DataevalCleaningStatsOutputs | None,
    index2label: dict[int, str],
) -> list[dict[str, Any]]:  # pragma: no cover
    """Generate a report for image and target statistics.

    Parameters
    ----------
    deck
        Name of the slide deck
    img_stats
        Image dimension and visual statistics.
    label_stats
        Label statistics.
    box_stats
        Bounding box dimension and visual statistics.
    index2label
        Mapping from integer labels to corresponding string descriptions.

    Returns
    -------
        A list of slide definitions for the statistics report.
    """
    stat_slides = []

    content = [
        gd.Text("Description: ", bold=True, fontsize=22),
        gd.Text(
            "Visual overview of potential outliers in image properties. Vertical lines are the outlier thresholds"
            "(computed internally). Values outside of the vertical lines will be flagged as outliers.",
            fontsize=22,
        ),
    ]

    # build gradient slide for image outlier histograms
    img_hist_list = prepare_histograms((img_stats.dim_stats, img_stats.vis_stats))
    dir_ = Path(cache_path() / "cleaning-artifacts")
    dir_.mkdir(parents=True, exist_ok=True)
    title = "Image Property Histograms"
    filepath = dir_ / "img_stats_histogram_plots.png"
    plot_stat_metrics(is_image=True, plot_list=img_hist_list, filepath=filepath)
    stat_slides.append(
        gd.create_item_by_narrow_text_slide(deck=deck, title=title, content=content, body_value=filepath)
    )

    # build gradient slide for label analysis
    result_content, label_df = label_table(label_stats, index2label=index2label)
    title = "Label Analysis"
    content = []
    content.append(gd.Text("Description: ", bold=True, fontsize=22))
    content.append(gd.Text("Numerical analysis of label properties.\n\n", fontsize=22))
    for t in result_content:
        content.append(gd.Text(t, fontsize=16))
    stat_slides.append(
        gd.create_section_by_item_slide_extra_caption(
            deck=deck, title=title, heading=gd.Text(" "), content=content, body_value=label_df
        )
    )

    content = [
        gd.Text("Description: ", bold=True, fontsize=22),
        gd.Text(
            "Visual overview of potential outliers in target properties. Vertical lines are the outlier thresholds"
            " (computed internally). Values outside of the vertical lines will be flagged as outliers.",
            fontsize=22,
        ),
    ]

    if box_stats is not None and box_stats.ratio_stats is not None:
        box_hist_list = prepare_histograms((box_stats.dim_stats, box_stats.vis_stats))
        box_hist_list = prepare_ratio_histograms(box_stats.ratio_stats, box_hist_list)
        dir_ = Path(cache_path() / "cleaning-artifacts")
        dir_.mkdir(parents=True, exist_ok=True)
        filepath = dir_ / "box_stats_histogram_plots.png"
        plot_stat_metrics(is_image=False, plot_list=box_hist_list, filepath=filepath)
        title = "Target Property Histograms"
        stat_slides.append(
            gd.create_item_by_narrow_text_slide(deck=deck, title=title, content=content, body_value=filepath)
        )

    return stat_slides


def generate_image_outliers_report(
    deck: str,
    img_outliers: dict[int, dict[str, float]],
    img_stats: DataevalCleaningStatsOutputs,
    dataset_size: int,
) -> list[dict[str, Any]]:  # pragma: no cover
    """Generate a report for image outliers.

    Parameters
    ----------
    deck
        Name of the slide deck
    img_outliers
        Image outlier data.
    img_stats
        Image dimension and visual statistics.
    dataset_size
        The total size of the dataset.

    Returns
    -------
    list[dict[str, Any]]
        A list of slide definitions for the image outliers report.
    """
    outlier_slides = []
    # chosen based on expert analysis on what is/isn't most relevant to users
    metrics = DIMENSION_LIST + VISUAL_LIST

    image_source_indices = list(img_stats.source_index)

    # construct collection of all bounding boxes with issues
    issues = collect_issues(
        outliers=img_outliers, source_indices=image_source_indices, valid_metrics=metrics, use_box_indices=False
    )

    # now construct slides for outlier data
    all_metrics = {k: issues.get(k, []) for k in metrics if k not in ["channels", "distance_center", "distance_edge"]}
    # looks better if we limit to 4 entries per slide...
    metric_chunks = split_into_chunks(all_metrics, chunk_sizes=[4])
    captions = ["Dimensional", "Visual", "Pixel"]
    for idx, chunk in enumerate(metric_chunks):
        title = f"Image {captions[idx]} Outliers"
        text = gd.Text(
            [
                gd.SubText("Description: ", bold=True),
                f" Numerical analysis of {captions[idx].lower()} outliers in images.",
            ],
            fontsize=21,
        )
        outlier_slides.append(
            add_slide(
                deck=deck,
                title=title,
                text=text,
                metrics_subset=chunk,
                all_metrics=all_metrics,
                total=dataset_size,
                is_images=True,
            )
        )

    return outlier_slides


def generate_target_outliers_report(
    deck: str,
    target_outliers: dict[int, dict[str, float]] | None,
    box_stats: DataevalCleaningStatsOutputs,
    total_targets: int,
) -> list[dict[str, Any]]:  # pragma: no cover
    """Generate a report for target outliers.

    Parameters
    ----------
    deck
        Name of the slide deck
    target_outliers
        Target outlier data.
    box_stats
        Bounding box dimension and visual statistics.
    total_targets
        The total number of targets.

    Returns
    -------
    list[dict[str, Any]]
        A list of slide definitions for the target outliers report,
        or an empty list if no target outliers.
    """
    if target_outliers is None:
        return []

    outlier_slides = []
    metrics = DIMENSION_LIST + VISUAL_LIST + [f"ratio_{cat}" for cat in RATIO_LIST]

    # construct collection of all bounding boxes with issues
    issues = collect_issues(
        outliers=target_outliers,
        source_indices=list(box_stats.source_index),
        valid_metrics=metrics,
        use_box_indices=True,
    )

    # now construct slides for outlier data
    all_metrics = {k: issues.get(k, []) for k in metrics if k not in ["ratio_offset_x", "channels"]}
    all_metrics["ratio_offset_y"].extend(issues.get("ratio_offset_x", []))
    # looks better if we chunk according to the number of metrics in each category
    metric_chunks = split_into_chunks(all_metrics, chunk_sizes=[4, 4, 2, 5])
    captions = ["Dimensional", "Visual", "Pixel", "Ratio"]
    for idx, chunk in enumerate(metric_chunks):
        title = f"Target {captions[idx]} Outliers"
        text = gd.Text(
            [
                gd.SubText("Description: ", bold=True),
                f" Numerical analysis of {captions[idx].lower()} outliers in targets.",
            ],
            fontsize=21,
        )
        outlier_slides.append(
            add_slide(
                deck=deck,
                title=title,
                text=text,
                metrics_subset=chunk,
                all_metrics=all_metrics,
                total=total_targets,
                is_images=False,
            )
        )

    return outlier_slides


def generate_next_steps_report(deck: str, dataset_id: str) -> dict[str, Any]:  # pragma: no cover
    """Generate a report for next steps.

    Provides recommendations for investigating issues that may arise
    during analysis.

    Returns
    -------
    dict[str, Any]
        The slide definition for the next steps report.
    """
    dir_ = Path(cache_path() / "cleaning-artifacts")
    dir_.mkdir(parents=True, exist_ok=True)
    filepath = dir_ / "blank_img.png"
    plot_blank_or_single_image(filepath)

    title = f"Dataset: {dataset_id} | Category: Cleaning"
    heading = "Next Steps\n"
    content = [
        gd.Text(t, fontsize=14)
        for t in (
            "Below are the recommended next steps to investigating issues that may arise during analysis.",
            [gd.SubText("In general:", bold=True)],
            "- Remove the images/targets flagged in the Basic Check reports for images and targets",
            "- Manually review the images/targets flagged in the Outlier reports",
            [gd.SubText("For images:", bold=True)],
            "- Check if images come up in multiple outlier categories. If so, remove.",
            "- Make sure images are representative of their respective environment/class. If not, remove.",
            [gd.SubText("For targets:", bold=True)],
            "- Run bias analysis with bounding box stats and ensure there are no correlations between a statistic and a class",  # noqa: E501
            "- Make sure targets are representative of their respective class. If not, remove.",
        )
    ]

    return {
        "deck": deck,
        "layout_name": "SectionByItem",
        "layout_arguments": {
            gd.SectionByItem.ArgKeys.TITLE.value: title,
            gd.SectionByItem.ArgKeys.LINE_SECTION_HEADING.value: heading,
            gd.SectionByItem.ArgKeys.LINE_SECTION_BODY.value: content,
            gd.SectionByItem.ArgKeys.LINE_SECTION_HALF.value: True,
            gd.SectionByItem.ArgKeys.ITEM_SECTION_BODY.value: filepath,
        },
    }


# ============================================================================
# Markdown Report Generation Functions
# ============================================================================


def generate_table_of_contents_md(md: MarkdownOutput) -> None:
    """Generate Markdown table of contents for the cleaning report.

    Parameters
    ----------
    md : MarkdownOutput
        The MarkdownOutput instance to add content to.
    """
    md.add_section(heading="Table of Contents")
    md.add_bulleted_list(
        [
            "[Image Duplicate Analysis](#image-duplicate-analysis)",
            "[Image Property Histograms](#image-property-histograms)",
            "[Image Outlier Analysis](#image-outlier-analysis)",
            "[Label Analysis](#label-analysis)",
            "[Target Property Histograms](#target-property-histograms)",
            "[Target Outlier Analysis](#target-outlier-analysis)",
            "[Next Steps](#next-steps)",
        ]
    )


def generate_duplicates_report_md(
    md: MarkdownOutput,
    duplicates: DataevalCleaningDuplicatesOutputs,
    dataset_size: int,
) -> None:
    """Format duplicates results as Markdown.

    Parameters
    ----------
    md : MarkdownOutput
        The MarkdownOutput instance to add content to.
    duplicates : DataevalCleaningDuplicatesOutputs
        The duplicate analysis outputs.
    dataset_size : int
        The total size of the dataset.
    """
    exact = duplicates.exact
    near = duplicates.near

    total_ed = sum(len(d) for d in exact) if exact is not None else 0
    total_nd = sum(len(d) for d in near) if near is not None else 0

    md.add_section(heading="Image Duplicate Analysis")
    md.add_text("**Description:** Identify images which are identical or almost identical.")

    md.add_table(
        headers=["", "Exact Duplicates", "Near Duplicates"],
        rows=[
            [
                "Percentage of Images",
                f"{total_ed / dataset_size:.2%}",
                f"{total_nd / dataset_size:.2%}",
            ],
            ["Number of Images", f"{total_ed}", f"{total_nd}"],
        ],
    )


def generate_image_stats_report_md(
    md: MarkdownOutput,
    img_stats: DataevalCleaningStatsOutputs,
    label_stats: DataevalCleaningLabelStatsOutputs,
    index2label: dict[int, str],
) -> None:
    """Format image statistics as Markdown.

    Convenience wrapper that combines image histograms and label analysis.
    """
    generate_image_property_histograms_report_md(md, img_stats=img_stats)
    generate_label_analysis_report_md(md, label_stats=label_stats, index2label=index2label)


def generate_image_outliers_report_md(
    md: MarkdownOutput,
    img_outliers: dict[int, dict[str, float]],
    img_stats: DataevalCleaningStatsOutputs,
    dataset_size: int,
) -> None:
    """Format image outliers as Markdown.

    Parameters
    ----------
    md : MarkdownOutput
        The MarkdownOutput instance to add content to.
    img_outliers : dict[int, dict[str, float]]
        Image outlier data.
    img_stats : DataevalCleaningStatsOutputs
        Image dimension and visual statistics.
    dataset_size : int
        The total size of the dataset.
    """
    metrics = DIMENSION_LIST + VISUAL_LIST

    issues = collect_issues(
        outliers=img_outliers,
        source_indices=list(img_stats.source_index),
        valid_metrics=metrics,
        use_box_indices=False,
    )

    all_metrics = {k: issues.get(k, []) for k in metrics if k not in ["channels", "distance_center", "distance_edge"]}

    md.add_section(heading="Image Outlier Analysis")
    md.add_text("**Description:** Numerical analysis of outliers in images.")

    md.add_subsection(heading="Summary")
    total_outlier_images = len(img_outliers)
    md.add_text(f"Total images with outliers: {total_outlier_images} ({total_outlier_images / dataset_size:.2%})")

    dimensional_metrics = [k for k in all_metrics if k in DIMENSION_LIST]
    if dimensional_metrics:
        md.add_subsection(heading="Dimensional Outliers")
        dim_rows = []
        for metric in dimensional_metrics:
            outlier_count = len(all_metrics[metric])
            percentage = outlier_count / dataset_size
            dim_rows.append([metric, str(outlier_count), f"{percentage:.2%}"])

        md.add_table(
            headers=["Metric", "Count", "Percentage"],
            rows=dim_rows,
        )

    visual_metrics = [k for k in all_metrics if k in VISUAL_LIST]
    if visual_metrics:
        md.add_subsection(heading="Visual Outliers")
        vis_rows = []
        for metric in visual_metrics:
            outlier_count = len(all_metrics[metric])
            percentage = outlier_count / dataset_size
            vis_rows.append([metric, str(outlier_count), f"{percentage:.2%}"])

        md.add_table(
            headers=["Metric", "Count", "Percentage"],
            rows=vis_rows,
        )


def generate_target_stats_report_md(
    md: MarkdownOutput,
    box_stats: DataevalCleaningStatsOutputs,
) -> None:
    """Format target statistics as Markdown.

    Convenience wrapper around target property histograms.
    """
    generate_target_property_histograms_report_md(md, box_stats=box_stats)


def generate_target_outliers_report_md(
    md: MarkdownOutput,
    target_outliers: dict[int, dict[str, float]] | None,
    box_stats: DataevalCleaningStatsOutputs,
    total_targets: int,
) -> None:
    """Format target outliers as Markdown.

    Parameters
    ----------
    md : MarkdownOutput
        The MarkdownOutput instance to add content to.
    target_outliers : dict[int, dict[str, float]] | None
        Bounding box outlier data.
    box_stats : DataevalCleaningStatsOutputs
        Bounding box dimension and visual statistics.
    total_targets : int
        The total number of targets.
    """
    if target_outliers is None:
        return

    metrics = DIMENSION_LIST + VISUAL_LIST + [f"ratio_{cat}" for cat in RATIO_LIST]

    issues = collect_issues(
        outliers=target_outliers,
        source_indices=list(box_stats.source_index),
        valid_metrics=metrics,
        use_box_indices=True,
    )

    all_metrics = {k: issues.get(k, []) for k in metrics if k not in ["ratio_offset_x", "channels"]}
    if "ratio_offset_x" in issues:
        all_metrics.setdefault("ratio_offset_y", []).extend(issues["ratio_offset_x"])

    md.add_section(heading="Target Outlier Analysis")
    md.add_text("**Description:** Numerical analysis of outliers in targets (bounding boxes).")

    md.add_subsection(heading="Summary")
    total_outlier_targets = len(target_outliers)
    md.add_text(f"Total targets with outliers: {total_outlier_targets} ({total_outlier_targets / total_targets:.2%})")

    dimensional_metrics = [k for k in all_metrics if k in DIMENSION_LIST]
    if dimensional_metrics:
        md.add_subsection(heading="Dimensional Outliers")
        dim_rows = []
        for metric in dimensional_metrics:
            outlier_count = len(all_metrics[metric])
            percentage = outlier_count / total_targets
            dim_rows.append([metric, str(outlier_count), f"{percentage:.2%}"])

        md.add_table(
            headers=["Metric", "Count", "Percentage"],
            rows=dim_rows,
        )

    visual_metrics = [k for k in all_metrics if k in VISUAL_LIST]
    if visual_metrics:
        md.add_subsection(heading="Visual Outliers")
        vis_rows = []
        for metric in visual_metrics:
            outlier_count = len(all_metrics[metric])
            percentage = outlier_count / total_targets
            vis_rows.append([metric, str(outlier_count), f"{percentage:.2%}"])

        md.add_table(
            headers=["Metric", "Count", "Percentage"],
            rows=vis_rows,
        )

    ratio_metrics = [k for k in all_metrics if k.startswith("ratio_")]
    if ratio_metrics:
        md.add_subsection(heading="Ratio Outliers")
        ratio_rows = []
        for metric in ratio_metrics:
            outlier_count = len(all_metrics[metric])
            percentage = outlier_count / total_targets
            ratio_rows.append([metric, str(outlier_count), f"{percentage:.2%}"])

        md.add_table(
            headers=["Metric", "Count", "Percentage"],
            rows=ratio_rows,
        )


def generate_next_steps_report_md(
    md: MarkdownOutput,
    dataset_id: str,  # noqa: ARG001
) -> None:
    """Format next steps as Markdown.

    Parameters
    ----------
    md : MarkdownOutput
        The MarkdownOutput instance to add content to.
    dataset_id : str
        The dataset identifier.
    """
    md.add_section(heading="Next Steps")
    md.add_text("Below are the recommended next steps to investigating issues that may arise during analysis.")

    md.add_subsection(heading="In General")
    md.add_bulleted_list(
        [
            "Remove the images/targets flagged in the Basic Check reports for images and targets",
            "Manually review the images/targets flagged in the Outlier reports",
        ]
    )

    md.add_subsection(heading="For Images")
    md.add_bulleted_list(
        [
            "Check if images come up in multiple outlier categories. If so, remove.",
            "Make sure images are representative of their respective environment/class. If not, remove.",
        ]
    )

    md.add_subsection(heading="For Targets")
    md.add_bulleted_list(
        [
            "Run bias analysis with bounding box stats and ensure there are no correlations between a statistic "
            "and a class",
            "Make sure targets are representative of their respective class. If not, remove.",
        ]
    )


def generate_image_property_histograms_report_md(
    md: MarkdownOutput,
    img_stats: DataevalCleaningStatsOutputs,
    artifact_dir: Path | None = None,
) -> None:
    """Markdown analogue of the 'Image Property Histograms' slide."""
    md.add_section(heading="Image Property Histograms")
    md.add_text(
        "**Description:** Visual overview of potential outliers in image properties. "
        "Vertical lines are the outlier thresholds (computed internally). "
        "Values outside of the vertical lines will be flagged as outliers."
    )

    img_hist_list = prepare_histograms((img_stats.dim_stats, img_stats.vis_stats))

    artifact_dir = artifact_dir or Path(cache_path() / "cleaning-artifacts")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    filepath = artifact_dir / "img_stats_histogram_plots.png"

    plot_stat_metrics(is_image=True, plot_list=img_hist_list, filepath=filepath)

    md.add_embedded_image(filepath, alt_text="Image Property Histograms", remove_source=True)


def generate_label_analysis_report_md(
    md: MarkdownOutput,
    label_stats: DataevalCleaningLabelStatsOutputs,
    index2label: dict[int, str],
) -> None:
    """Markdown analogue of the 'Label Analysis' slide.

    NOTE: Keep this Markdown-only. We avoid calling `label_table()` because it is typed
    to accept DataEval's `LabelStatsOutput`, while we hold an internal outputs model.
    """
    md.add_section(heading="Label Analysis")
    md.add_text("Numerical analysis of label properties.")

    avg_labels = float(np.mean(list(label_stats.label_counts_per_image))) if label_stats.label_counts_per_image else 0.0
    md.add_bulleted_list(
        [
            f"**Class Count:** {int(label_stats.class_count)}",
            f"**Label Count:** {int(label_stats.label_count)}",
            f"**Average # Labels per Image:** {round(avg_labels, 2)}",
        ]
    )

    # Prefer the class_names captured in outputs; fall back to index2label if needed.
    class_names = (
        list(label_stats.class_names)
        if label_stats.class_names
        else [index2label.get(i, str(i)) for i in range(int(label_stats.class_count))]
    )

    rows: list[list[str]] = []
    for cls_idx, name in enumerate(class_names):
        total = int(label_stats.label_counts_per_class.get(cls_idx, 0))
        img_count = int(label_stats.image_counts_per_class.get(cls_idx, 0))
        rows.append([str(name), str(total), str(img_count)])

    md.add_table(headers=["Label", "Total Count", "Image Count"], rows=rows)


def generate_target_property_histograms_report_md(
    md: MarkdownOutput,
    box_stats: DataevalCleaningStatsOutputs | None,
    artifact_dir: Path | None = None,
) -> None:
    """Markdown analogue of the 'Target Property Histograms' slide."""
    if box_stats is None or box_stats.ratio_stats is None:
        return

    md.add_section(heading="Target Property Histograms")
    md.add_text(
        "**Description:** Visual overview of potential outliers in target properties. "
        "Vertical lines are the outlier thresholds (computed internally). "
        "Values outside of the vertical lines will be flagged as outliers."
    )

    box_hist_list = prepare_histograms((box_stats.dim_stats, box_stats.vis_stats))
    box_hist_list = prepare_ratio_histograms(box_stats.ratio_stats, box_hist_list)

    artifact_dir = artifact_dir or Path(cache_path() / "cleaning-artifacts")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    filepath = artifact_dir / "box_stats_histogram_plots.png"

    plot_stat_metrics(is_image=False, plot_list=box_hist_list, filepath=filepath)

    md.add_embedded_image(filepath, alt_text="Target Property Histograms", remove_source=True)
