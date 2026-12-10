from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import BoundingBox, SpatialSplitConfig


class IntegralImage:
    """Summed-Area Table for O(1) rectangular sum queries on 2D binary/numeric masks."""

    def __init__(self, mask: np.ndarray) -> None:
        if mask.ndim != 2:
            raise ValueError(f"Expected 2D mask, got shape {mask.shape}.")
        self.height, self.width = mask.shape
        padded = np.zeros((self.height + 1, self.width + 1), dtype=np.int64)
        padded[1:, 1:] = mask
        self._table = padded.cumsum(axis=0).cumsum(axis=1)

    def query(self, box: BoundingBox) -> int:
        """Return the sum of mask values inside [y0, y1) x [x0, x1) in O(1) time."""
        clipped = box.clip(self.height, self.width)
        if clipped.is_empty:
            return 0
        t = self._table
        return int(
            t[clipped.y1, clipped.x1]
            - t[clipped.y0, clipped.x1]
            - t[clipped.y1, clipped.x0]
            + t[clipped.y0, clipped.x0]
        )


@dataclass(frozen=True)
class BBoxSelectionResult:
    """Outputs of Phase 3 foreground bounding box selection."""

    foreground_bounds: BoundingBox | None
    reference_point: tuple[int, int] | None  # (ref_y, ref_x) actually used
    foreground_ratio: float
    warnings: list[str]


class IntegralBBoxSelector:
    """
    Phase 3: Select a 2D bounding box around the foreground centroid containing
    between validation_min_ratio and validation_max_ratio (target 17.5%) of the
    dilated foreground pixels, using an Integral Image for O(1) queries.
    """

    def __init__(self, config: SpatialSplitConfig) -> None:
        self.config = config

    def select(
        self,
        dilated_mask: np.ndarray,
        excluded_mask: np.ndarray,
        centroid: tuple[float, float] | None,
    ) -> BBoxSelectionResult:
        height, width = dilated_mask.shape
        integral = IntegralImage(dilated_mask)
        total_pixels = integral.query(BoundingBox(0, height, 0, width))
        warnings: list[str] = []

        if total_pixels == 0 or centroid is None:
            warnings.append("empty_foreground_mask")
            return BBoxSelectionResult(
                foreground_bounds=None,
                reference_point=None,
                foreground_ratio=0.0,
                warnings=warnings,
            )

        ref_y, ref_x, ref_warnings = self._resolve_reference_point(
            dilated_mask=dilated_mask,
            excluded_mask=excluded_mask,
            centroid=centroid,
        )
        warnings.extend(ref_warnings)

        # Compute foreground spread around reference point so the 2D box aspect ratio
        # naturally adapts to the document's spatial layout (e.g. few lines vs full page).
        ys, xs = np.nonzero(dilated_mask)
        std_y = max(float(np.sqrt(np.mean((ys - ref_y) ** 2))), 1.0)
        std_x = max(float(np.sqrt(np.mean((xs - ref_x) ** 2))), 1.0)

        max_scale_y = max(ref_y, height - 1 - ref_y) / std_y
        max_scale_x = max(ref_x, width - 1 - ref_x) / std_x
        high = max(max_scale_y, max_scale_x, 1.0)
        low = 0.0

        target_ratio = self.config.validation_target_ratio
        best_box = self._box_for_scale(ref_y, ref_x, std_y, std_x, low, height, width)
        best_ratio = integral.query(best_box) / total_pixels
        best_diff = abs(best_ratio - target_ratio)

        # Binary search on scale: O(log(max(H, W))) O(1) integral queries.
        for _ in range(32):
            mid = 0.5 * (low + high)
            candidate = self._box_for_scale(
                ref_y, ref_x, std_y, std_x, mid, height, width
            )
            ratio = integral.query(candidate) / total_pixels
            diff = abs(ratio - target_ratio)
            if diff < best_diff:
                best_box = candidate
                best_ratio = ratio
                best_diff = diff

            if ratio < target_ratio:
                low = mid
            else:
                high = mid

        # Fine-tune sides deterministically if outside [min_ratio, max_ratio].
        best_box, best_ratio = self._refine_box(
            box=best_box,
            integral=integral,
            total_pixels=total_pixels,
            height=height,
            width=width,
        )

        if not (
            self.config.validation_min_ratio
            <= best_ratio
            <= self.config.validation_max_ratio
        ):
            warnings.append(
                f"foreground_ratio_outside_target_range:{best_ratio:.4f}"
            )

        return BBoxSelectionResult(
            foreground_bounds=best_box,
            reference_point=(ref_y, ref_x),
            foreground_ratio=best_ratio,
            warnings=warnings,
        )

    @staticmethod
    def _resolve_reference_point(
        dilated_mask: np.ndarray,
        excluded_mask: np.ndarray,
        centroid: tuple[float, float],
    ) -> tuple[int, int, list[str]]:
        height, width = dilated_mask.shape
        cy, cx = centroid
        ref_y = int(np.clip(round(cy), 0, height - 1))
        ref_x = int(np.clip(round(cx), 0, width - 1))
        warnings: list[str] = []

        inside_excluded = bool(excluded_mask[ref_y, ref_x])
        on_empty = dilated_mask[ref_y, ref_x] == 0

        if inside_excluded or on_empty:
            ys, xs = np.nonzero(dilated_mask)
            # Row-major np.argmin guarantees deterministic tie-breaking by (y, x).
            dist_sq = (ys - cy) ** 2 + (xs - cx) ** 2
            nearest_idx = int(np.argmin(dist_sq))
            ref_y = int(ys[nearest_idx])
            ref_x = int(xs[nearest_idx])
            if inside_excluded:
                warnings.append("centroid_inside_excluded_region_relocated")
            else:
                warnings.append("centroid_in_empty_space_relocated")

        return ref_y, ref_x, warnings

    @staticmethod
    def _box_for_scale(
        ref_y: int,
        ref_x: int,
        std_y: float,
        std_x: float,
        scale: float,
        height: int,
        width: int,
    ) -> BoundingBox:
        dy = int(round(scale * std_y))
        dx = int(round(scale * std_x))
        return BoundingBox(
            y0=max(0, ref_y - dy),
            y1=min(height, ref_y + dy + 1),
            x0=max(0, ref_x - dx),
            x1=min(width, ref_x + dx + 1),
        )

    def _refine_box(
        self,
        box: BoundingBox,
        integral: IntegralImage,
        total_pixels: int,
        height: int,
        width: int,
    ) -> tuple[BoundingBox, float]:
        target = self.config.validation_target_ratio
        current = box
        current_ratio = integral.query(current) / total_pixels

        for step in (32, 16, 8, 4, 2, 1):
            for _ in range(16):
                if (
                    self.config.validation_min_ratio
                    <= current_ratio
                    <= self.config.validation_max_ratio
                ):
                    return current, current_ratio

                candidates: list[BoundingBox] = []
                if current_ratio < target:
                    if current.y0 > 0:
                        candidates.append(
                            BoundingBox(
                                max(0, current.y0 - step),
                                current.y1,
                                current.x0,
                                current.x1,
                            )
                        )
                    if current.y1 < height:
                        candidates.append(
                            BoundingBox(
                                current.y0,
                                min(height, current.y1 + step),
                                current.x0,
                                current.x1,
                            )
                        )
                    if current.x0 > 0:
                        candidates.append(
                            BoundingBox(
                                current.y0,
                                current.y1,
                                max(0, current.x0 - step),
                                current.x1,
                            )
                        )
                    if current.x1 < width:
                        candidates.append(
                            BoundingBox(
                                current.y0,
                                current.y1,
                                current.x0,
                                min(width, current.x1 + step),
                            )
                        )
                else:
                    if current.height > step:
                        candidates.append(
                            BoundingBox(
                                current.y0 + step,
                                current.y1,
                                current.x0,
                                current.x1,
                            )
                        )
                        candidates.append(
                            BoundingBox(
                                current.y0,
                                current.y1 - step,
                                current.x0,
                                current.x1,
                            )
                        )
                    if current.width > step:
                        candidates.append(
                            BoundingBox(
                                current.y0,
                                current.y1,
                                current.x0 + step,
                                current.x1,
                            )
                        )
                        candidates.append(
                            BoundingBox(
                                current.y0,
                                current.y1,
                                current.x0,
                                current.x1 - step,
                            )
                        )

                if not candidates:
                    break

                best_cand = None
                best_cand_ratio = current_ratio
                best_diff = abs(current_ratio - target)

                for cand in candidates:
                    cand_ratio = integral.query(cand) / total_pixels
                    diff = abs(cand_ratio - target)
                    if diff < best_diff:
                        best_diff = diff
                        best_cand = cand
                        best_cand_ratio = cand_ratio

                if best_cand is None:
                    break
                current = best_cand
                current_ratio = best_cand_ratio

        return current, current_ratio
