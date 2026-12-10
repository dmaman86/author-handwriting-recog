from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .config import BoundingBox, SpatialSplitConfig

if TYPE_CHECKING:
    from ..loaders.author_metadata_loader import AuthorInfo


@dataclass(frozen=True)
class LineBand:
    """Raw and Y-extended vertical bounds for a single valid document line."""

    raw_y0: int
    raw_y1: int
    ext_y0: int
    ext_y1: int


@dataclass(frozen=True)
class LineAlignmentResult:
    """Outputs of Phase 4 line alignment and extraction bounds adjustment."""

    aligned_bounds: list[BoundingBox]
    extraction_bounds: list[BoundingBox]
    valid_lines: list[LineBand]
    final_validation_foreground_ratio: float
    warnings: list[str]


class LineBoundsAligner:
    """
    Phase 4: Translate foreground_bounds to the un-dilated preprocessed image,
    align vertical bounds to original document lines, preserve horizontal limits,
    and apply existing Hebrew handwriting Y/X extensions while respecting Test exclusion.
    """

    def __init__(self, config: SpatialSplitConfig) -> None:
        self.config = config

    def compute_valid_lines(
        self,
        info: AuthorInfo,
        image_height: int,
    ) -> list[LineBand]:
        """
        Compute clamped raw and Y-extended line bands strictly outside the test region.

        Reuses the existing +15% vertical offset and line_height framing designed
        to preserve Hebrew descenders.
        """
        test_top = max(0, min(info.test_area_top, image_height))
        test_bottom = max(test_top, min(info.test_area_bottom, image_height))
        half = info.line_height // 2
        offset = int(info.line_height * self.config.line_y_offset_ratio)

        valid_lines: list[LineBand] = []
        for start, end in info.lines:
            raw_y0 = max(0, min(start, image_height))
            raw_y1 = max(raw_y0, min(end, image_height))
            if raw_y1 <= raw_y0:
                continue

            # Exclude lines whose center lies inside the test region.
            raw_center = (raw_y0 + raw_y1) // 2
            if test_top <= raw_center < test_bottom:
                continue

            # Existing Y-extension logic for Hebrew handwriting.
            center = raw_center + offset
            ext_y0 = max(0, center - half)
            ext_y1 = min(image_height, center + half)

            # Clip extended bounds so they never invade [test_top, test_bottom).
            if raw_center < test_top:
                raw_y1 = min(raw_y1, test_top)
                ext_y1 = min(ext_y1, test_top)
            else:
                raw_y0 = max(raw_y0, test_bottom)
                ext_y0 = max(ext_y0, test_bottom)

            if ext_y1 > ext_y0 and raw_y1 > raw_y0:
                valid_lines.append(
                    LineBand(
                        raw_y0=raw_y0,
                        raw_y1=raw_y1,
                        ext_y0=ext_y0,
                        ext_y1=ext_y1,
                    )
                )

        return valid_lines

    def align(
        self,
        foreground_bounds: BoundingBox | None,
        binary_mask: np.ndarray,
        info: AuthorInfo,
    ) -> LineAlignmentResult:
        """
        Align foreground_bounds to valid document lines and compute extraction_bounds.

        Args:
            foreground_bounds: Phase 3 bounding box (from dilated mask).
            binary_mask: Un-dilated binary foreground mask (H, W) with Test already excluded.
            info: AuthorInfo metadata containing lines and test area bounds.
        """
        image_height, image_width = binary_mask.shape
        valid_lines = self.compute_valid_lines(info, image_height)
        warnings: list[str] = []

        if foreground_bounds is None or foreground_bounds.is_empty:
            warnings.append("no_foreground_bounds_to_align")
            return LineAlignmentResult(
                aligned_bounds=[],
                extraction_bounds=[],
                valid_lines=valid_lines,
                final_validation_foreground_ratio=0.0,
                warnings=warnings,
            )

        if not valid_lines:
            warnings.append("no_valid_lines_outside_test")
            return LineAlignmentResult(
                aligned_bounds=[],
                extraction_bounds=[],
                valid_lines=[],
                final_validation_foreground_ratio=0.0,
                warnings=warnings,
            )

        test_top = max(0, min(info.test_area_top, image_height))
        test_bottom = max(test_top, min(info.test_area_bottom, image_height))

        # Split foreground_bounds if it crosses the excluded Test band.
        pieces = foreground_bounds.split_around_y_band(test_top, test_bottom)
        if len(pieces) > 1:
            warnings.append("foreground_bounds_split_around_test_region")
        elif not pieces:
            warnings.append("foreground_bounds_fully_inside_test_region")
            return LineAlignmentResult(
                aligned_bounds=[],
                extraction_bounds=[],
                valid_lines=valid_lines,
                final_validation_foreground_ratio=0.0,
                warnings=warnings,
            )

        aligned_bounds: list[BoundingBox] = []
        extraction_bounds: list[BoundingBox] = []
        seen_line_indices: set[int] = set()

        for piece in pieces:
            matched_indices = [
                idx
                for idx, band in enumerate(valid_lines)
                if piece.y0 < band.raw_y1 and band.raw_y0 < piece.y1
            ]

            if not matched_indices:
                # Pick nearest valid line on the same side of Test if piece fell in whitespace.
                piece_cy = 0.5 * (piece.y0 + piece.y1)
                same_side = [
                    idx
                    for idx, band in enumerate(valid_lines)
                    if (piece.y1 <= test_top and band.raw_y1 <= test_top)
                    or (piece.y0 >= test_bottom and band.raw_y0 >= test_bottom)
                ]
                candidates = same_side if same_side else list(range(len(valid_lines)))
                nearest_idx = min(
                    candidates,
                    key=lambda idx: abs(
                        0.5 * (valid_lines[idx].raw_y0 + valid_lines[idx].raw_y1)
                        - piece_cy
                    ),
                )
                matched_indices = [nearest_idx]
                warnings.append("aligned_to_nearest_valid_line")

            for idx in matched_indices:
                if idx in seen_line_indices:
                    continue
                seen_line_indices.add(idx)
                band = valid_lines[idx]

                aligned_box = BoundingBox(
                    y0=band.raw_y0,
                    y1=band.raw_y1,
                    x0=piece.x0,
                    x1=piece.x1,
                ).clip(image_height, image_width)

                ext_x0 = max(0, piece.x0 - self.config.x_extension_px)
                ext_x1 = min(image_width, piece.x1 + self.config.x_extension_px)

                ext_x0, ext_x1, width_warning = self._ensure_min_width(
                    x0=ext_x0,
                    x1=ext_x1,
                    image_width=image_width,
                )
                if width_warning and width_warning not in warnings:
                    warnings.append(width_warning)

                ext_box = BoundingBox(
                    y0=band.ext_y0,
                    y1=band.ext_y1,
                    x0=ext_x0,
                    x1=ext_x1,
                ).clip(image_height, image_width)

                if not aligned_box.is_empty and not ext_box.is_empty:
                    aligned_bounds.append(aligned_box)
                    extraction_bounds.append(ext_box)

        # Recalculate effective white-pixel ratio on the un-dilated binary mask.
        total_raw_fg = int(binary_mask.sum(dtype=np.int64))
        final_ratio = self._compute_union_ratio(
            binary_mask, extraction_bounds, total_raw_fg
        )

        # If final ratio exceeds max_ratio and boxes have horizontal slack above
        # min_region_width_px, trim horizontally toward target_ratio.
        if (
            total_raw_fg > 0
            and final_ratio > self.config.validation_max_ratio
            and any(b.width > self.config.min_region_width_px for b in extraction_bounds)
        ):
            extraction_bounds, final_ratio = self._refine_horizontal_bounds(
                binary_mask=binary_mask,
                extraction_bounds=extraction_bounds,
                total_raw_fg=total_raw_fg,
            )

        if not (
            self.config.validation_min_ratio
            <= final_ratio
            <= self.config.validation_max_ratio
        ):
            warnings.append(
                f"final_foreground_ratio_outside_target_range:{final_ratio:.4f}"
            )

        return LineAlignmentResult(
            aligned_bounds=aligned_bounds,
            extraction_bounds=extraction_bounds,
            valid_lines=valid_lines,
            final_validation_foreground_ratio=final_ratio,
            warnings=warnings,
        )

    def _ensure_min_width(
        self,
        x0: int,
        x1: int,
        image_width: int,
    ) -> tuple[int, int, str | None]:
        min_w = self.config.min_region_width_px
        width = x1 - x0
        if width >= min_w:
            return x0, x1, None

        if image_width < min_w:
            return 0, image_width, "image_narrower_than_min_patch_width"

        center = (x0 + x1) // 2
        half = min_w // 2
        new_x0 = center - half
        new_x1 = new_x0 + min_w

        if new_x0 < 0:
            new_x0 = 0
            new_x1 = min_w
        elif new_x1 > image_width:
            new_x1 = image_width
            new_x0 = image_width - min_w

        return new_x0, new_x1, "expanded_x_to_min_patch_width"

    @staticmethod
    def _compute_union_ratio(
        binary_mask: np.ndarray,
        boxes: list[BoundingBox],
        total_raw_fg: int,
    ) -> float:
        if total_raw_fg == 0 or not boxes:
            return 0.0
        selected = np.zeros(binary_mask.shape, dtype=bool)
        for box in boxes:
            selected[box.y0 : box.y1, box.x0 : box.x1] = True
        selected_fg = int(binary_mask[selected].sum(dtype=np.int64))
        return selected_fg / total_raw_fg

    def _refine_horizontal_bounds(
        self,
        binary_mask: np.ndarray,
        extraction_bounds: list[BoundingBox],
        total_raw_fg: int,
    ) -> tuple[list[BoundingBox], float]:
        """Symmetrically trim wide validation boxes horizontally toward target_ratio."""
        target = self.config.validation_target_ratio
        min_w = self.config.min_region_width_px
        current = list(extraction_bounds)
        current_ratio = self._compute_union_ratio(binary_mask, current, total_raw_fg)

        for step in (32, 16, 8, 4):
            for _ in range(16):
                if current_ratio <= self.config.validation_max_ratio:
                    return current, current_ratio

                best_next: list[BoundingBox] | None = None
                best_ratio = current_ratio
                best_diff = abs(current_ratio - target)

                for idx, box in enumerate(current):
                    if box.width - step < min_w:
                        continue
                    for cand_box in (
                        BoundingBox(box.y0, box.y1, box.x0 + step, box.x1),
                        BoundingBox(box.y0, box.y1, box.x0, box.x1 - step),
                    ):
                        trial = list(current)
                        trial[idx] = cand_box
                        trial_ratio = self._compute_union_ratio(
                            binary_mask, trial, total_raw_fg
                        )
                        diff = abs(trial_ratio - target)
                        if diff < best_diff:
                            best_diff = diff
                            best_next = trial
                            best_ratio = trial_ratio

                if best_next is None:
                    break
                current = best_next
                current_ratio = best_ratio

        return current, current_ratio
