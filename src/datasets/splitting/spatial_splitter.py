from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .bbox_selector import IntegralBBoxSelector
from .config import BoundingBox, SpatialSplitConfig
from .diagnostics import AuthorSplitDiagnostics
from .line_aligner import LineBand, LineBoundsAligner
from .morphological import MorphologicalAnalyzer

if TYPE_CHECKING:
    from ..loaders.author_metadata_loader import AuthorInfo


@dataclass(frozen=True)
class SpatialSplitPlan:
    """Complete spatial partitioning plan for a single author document."""

    author_id: str
    test_region: BoundingBox
    binary_mask: np.ndarray
    dilated_mask: np.ndarray
    test_excluded_mask: np.ndarray
    validation_mask: np.ndarray
    training_regions: list[BoundingBox]
    validation_regions: list[BoundingBox]
    valid_lines: list[LineBand]
    diagnostics: AuthorSplitDiagnostics


class SpatialDocumentSplitter:
    """
    Orchestrates Phases 2-4 and computes disjoint spatial regions for
    Test, Validation, and Training before patch extraction.
    """

    def __init__(self, config: SpatialSplitConfig | None = None) -> None:
        self.config = config or SpatialSplitConfig()
        self.morphological_analyzer = MorphologicalAnalyzer(self.config)
        self.bbox_selector = IntegralBBoxSelector(self.config)
        self.line_aligner = LineBoundsAligner(self.config)

    def plan(
        self,
        preprocessed_image: np.ndarray,
        info: AuthorInfo,
    ) -> SpatialSplitPlan:
        """
        Compute non-overlapping spatial extraction regions for Test, Validation, and Training.

        Args:
            preprocessed_image: Inverted binary/grayscale image (H, W) with white ink on black background.
            info: AuthorInfo metadata for the document.
        """
        height, width = preprocessed_image.shape
        test_top = max(0, min(info.test_area_top, height))
        test_bottom = max(test_top, min(info.test_area_bottom, height))
        test_region = BoundingBox(y0=test_top, y1=test_bottom, x0=0, x1=width)

        # Phase 1 exclusion mask (immutable test region).
        test_excluded_mask = np.zeros((height, width), dtype=bool)
        if not test_region.is_empty:
            test_excluded_mask[test_region.y0 : test_region.y1, :] = True

        # Phase 2: Morphological analysis strictly on a copy outside Test.
        morph = self.morphological_analyzer.analyze(
            image=preprocessed_image,
            excluded_mask=test_excluded_mask,
        )

        # Phase 3: Foreground bounding box selection via Integral Image.
        bbox_result = self.bbox_selector.select(
            dilated_mask=morph.dilated_mask,
            excluded_mask=test_excluded_mask,
            centroid=morph.centroid,
        )

        # Phase 4: Line alignment and effective extraction bounds.
        align_result = self.line_aligner.align(
            foreground_bounds=bbox_result.foreground_bounds,
            binary_mask=morph.binary_mask,
            info=info,
        )

        # Build exact validation exclusion mask from extraction_bounds.
        validation_mask = np.zeros((height, width), dtype=bool)
        for box in align_result.extraction_bounds:
            validation_mask[box.y0 : box.y1, box.x0 : box.x1] = True

        # Combined mask of all pixels forbidden for Training (Test U Validation).
        forbidden_for_train = test_excluded_mask | validation_mask

        # Phase 6 preparation: disjoint contiguous horizontal training regions per valid line.
        training_regions = self._compute_training_regions(
            valid_lines=align_result.valid_lines,
            forbidden_mask=forbidden_for_train,
            image_width=width,
        )

        warnings = list(bbox_result.warnings) + list(align_result.warnings)
        if not align_result.extraction_bounds:
            warnings.append("no_validation_regions_available")
        if not training_regions:
            warnings.append("no_training_regions_available")

        diagnostics = AuthorSplitDiagnostics(
            author_id=info.author_id,
            total_foreground_pixels=morph.total_foreground_pixels,
            centroid=morph.centroid,
            target_validation_ratio=self.config.validation_target_ratio,
            foreground_bounds=bbox_result.foreground_bounds,
            aligned_bounds=align_result.aligned_bounds,
            extraction_bounds=align_result.extraction_bounds,
            initial_validation_foreground_ratio=bbox_result.foreground_ratio,
            final_validation_foreground_ratio=align_result.final_validation_foreground_ratio,
            warnings=warnings,
        )

        return SpatialSplitPlan(
            author_id=info.author_id,
            test_region=test_region,
            binary_mask=morph.binary_mask,
            dilated_mask=morph.dilated_mask,
            test_excluded_mask=test_excluded_mask,
            validation_mask=validation_mask,
            training_regions=training_regions,
            validation_regions=align_result.extraction_bounds,
            valid_lines=align_result.valid_lines,
            diagnostics=diagnostics,
        )

    def _compute_training_regions(
        self,
        valid_lines: list[LineBand],
        forbidden_mask: np.ndarray,
        image_width: int,
    ) -> list[BoundingBox]:
        """
        For each valid line band, extract contiguous horizontal spans that have
        zero overlap with forbidden_mask and meet min_region_width_px.

        Separated spans are never concatenated.
        """
        regions: list[BoundingBox] = []
        min_width = self.config.min_region_width_px

        for band in valid_lines:
            # A column x is blocked if ANY row inside [band.ext_y0, band.ext_y1) is forbidden.
            blocked_cols = forbidden_mask[band.ext_y0 : band.ext_y1, :].any(axis=0)
            free_cols = ~blocked_cols

            # Find contiguous runs of True in free_cols.
            padded = np.concatenate(([False], free_cols, [False]))
            diff = np.diff(padded.astype(np.int8))
            starts = np.where(diff == 1)[0]
            ends = np.where(diff == -1)[0]

            for x0, x1 in zip(starts, ends):
                x0_int = int(x0)
                x1_int = min(int(x1), image_width)
                if (x1_int - x0_int) >= min_width:
                    regions.append(
                        BoundingBox(
                            y0=band.ext_y0,
                            y1=band.ext_y1,
                            x0=x0_int,
                            x1=x1_int,
                        )
                    )

        return regions
