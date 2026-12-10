from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import SpatialSplitConfig


@dataclass(frozen=True)
class MorphologicalAnalysisResult:
    """Outputs of Phase 2 morphological analysis (strictly for spatial planning)."""

    binary_mask: np.ndarray  # uint8 {0, 1}, test region excluded
    dilated_mask: np.ndarray  # uint8 {0, 1}, test region re-excluded after dilation
    total_foreground_pixels: int  # white pixel count on dilated_mask
    raw_foreground_pixels: int  # white pixel count on binary_mask
    centroid: tuple[float, float] | None  # (cy, cx) on dilated_mask


class MorphologicalAnalyzer:
    """
    Phase 2: Compute binary and dilated foreground masks and 2D centroid.

    Dilation is applied strictly to a copy for spatial distribution analysis
    and never modifies the image used for patch extraction.
    """

    def __init__(self, config: SpatialSplitConfig) -> None:
        self.config = config
        kh, kw = config.dilation_kernel_size
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw, kh))

    def analyze(
        self,
        image: np.ndarray,
        excluded_mask: np.ndarray,
    ) -> MorphologicalAnalysisResult:
        """
        Analyze foreground spatial distribution outside excluded_mask.

        Args:
            image: Preprocessed inverted image (H, W) with white ink on black background.
            excluded_mask: Boolean mask (H, W) where True marks excluded pixels (e.g. test).
        """
        if image.ndim != 2:
            raise ValueError(f"Expected 2D grayscale/binary image, got shape {image.shape}.")
        if excluded_mask.shape != image.shape:
            raise ValueError(
                f"excluded_mask shape {excluded_mask.shape} != image shape {image.shape}."
            )

        binary_mask = (
            (image >= self.config.foreground_threshold) & (~excluded_mask)
        ).astype(np.uint8)

        if self.config.dilation_iterations > 0:
            dilated_mask = cv2.dilate(
                binary_mask,
                self.kernel,
                iterations=self.config.dilation_iterations,
            )
            # Re-enforce excluded region so dilation never bleeds into test.
            dilated_mask[excluded_mask] = 0
            dilated_mask = (dilated_mask > 0).astype(np.uint8)
        else:
            dilated_mask = binary_mask.copy()

        raw_foreground_pixels = int(binary_mask.sum(dtype=np.int64))
        total_foreground_pixels = int(dilated_mask.sum(dtype=np.int64))

        centroid = self._compute_centroid(dilated_mask, total_foreground_pixels)

        return MorphologicalAnalysisResult(
            binary_mask=binary_mask,
            dilated_mask=dilated_mask,
            total_foreground_pixels=total_foreground_pixels,
            raw_foreground_pixels=raw_foreground_pixels,
            centroid=centroid,
        )

    @staticmethod
    def _compute_centroid(
        mask: np.ndarray,
        total_pixels: int,
    ) -> tuple[float, float] | None:
        if total_pixels == 0:
            return None

        ys, xs = np.nonzero(mask)
        cy = float(np.mean(ys))
        cx = float(np.mean(xs))
        return (cy, cx)
