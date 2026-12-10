from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned 2D bounding box in half-open image coordinates [y0, y1) x [x0, x1)."""

    y0: int
    y1: int
    x0: int
    x1: int

    def __post_init__(self) -> None:
        if self.y1 < self.y0 or self.x1 < self.x0:
            raise ValueError(
                f"Invalid BoundingBox coordinates: y=[{self.y0}, {self.y1}), "
                f"x=[{self.x0}, {self.x1})"
            )

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def area(self) -> int:
        return self.height * self.width

    @property
    def is_empty(self) -> bool:
        return self.height <= 0 or self.width <= 0

    def clip(self, image_height: int, image_width: int) -> BoundingBox:
        """Clamp coordinates to [0, image_height) x [0, image_width)."""
        y0 = max(0, min(self.y0, image_height))
        y1 = max(y0, min(self.y1, image_height))
        x0 = max(0, min(self.x0, image_width))
        x1 = max(x0, min(self.x1, image_width))
        return BoundingBox(y0=y0, y1=y1, x0=x0, x1=x1)

    def overlaps(self, other: BoundingBox) -> bool:
        """Return True if two half-open bounding boxes share at least one pixel."""
        if self.is_empty or other.is_empty:
            return False
        return (
            self.y0 < other.y1
            and other.y0 < self.y1
            and self.x0 < other.x1
            and other.x0 < self.x1
        )

    def overlaps_y_band(self, band_y0: int, band_y1: int) -> bool:
        """Return True if this box intersects the horizontal band [band_y0, band_y1)."""
        return not self.is_empty and self.y0 < band_y1 and band_y0 < self.y1

    def split_around_y_band(self, band_y0: int, band_y1: int) -> list[BoundingBox]:
        """
        Split this box around an excluded horizontal band [band_y0, band_y1).

        Returns 0, 1, or 2 non-empty BoundingBox regions strictly outside the band.
        """
        if self.is_empty:
            return []
        if not self.overlaps_y_band(band_y0, band_y1):
            return [self]

        regions: list[BoundingBox] = []
        if self.y0 < band_y0:
            regions.append(
                BoundingBox(y0=self.y0, y1=band_y0, x0=self.x0, x1=self.x1)
            )
        if self.y1 > band_y1:
            regions.append(
                BoundingBox(y0=band_y1, y1=self.y1, x0=self.x0, x1=self.x1)
            )
        return regions

    def to_dict(self) -> dict[str, int]:
        return {"y0": self.y0, "y1": self.y1, "x0": self.x0, "x1": self.x1}


@dataclass(frozen=True)
class SpatialSplitConfig:
    """Configuration for morphological spatial train/validation partitioning."""

    validation_min_ratio: float = 0.15
    validation_max_ratio: float = 0.20
    validation_target_ratio: float = 0.175
    dilation_kernel_size: tuple[int, int] = (9, 15)  # (height, width)
    dilation_iterations: int = 2
    line_y_offset_ratio: float = 0.15
    x_extension_px: int = 0
    min_region_width_px: int = 360
    foreground_threshold: int = 10

    def __post_init__(self) -> None:
        if not (0.0 < self.validation_min_ratio < self.validation_max_ratio < 1.0):
            raise ValueError(
                "Expected 0 < validation_min_ratio < validation_max_ratio < 1."
            )
        if not (
            self.validation_min_ratio
            <= self.validation_target_ratio
            <= self.validation_max_ratio
        ):
            raise ValueError(
                "validation_target_ratio must lie within "
                "[validation_min_ratio, validation_max_ratio]."
            )
        kh, kw = self.dilation_kernel_size
        if kh <= 0 or kw <= 0:
            raise ValueError("dilation_kernel_size dimensions must be positive.")
        if self.dilation_iterations < 0:
            raise ValueError("dilation_iterations must be non-negative.")
        if self.x_extension_px < 0:
            raise ValueError("x_extension_px must be non-negative.")
        if self.min_region_width_px <= 0:
            raise ValueError("min_region_width_px must be positive.")

    def to_dict(self) -> dict[str, object]:
        return {
            "validation_min_ratio": self.validation_min_ratio,
            "validation_max_ratio": self.validation_max_ratio,
            "validation_target_ratio": self.validation_target_ratio,
            "dilation_kernel_size": list(self.dilation_kernel_size),
            "dilation_iterations": self.dilation_iterations,
            "line_y_offset_ratio": self.line_y_offset_ratio,
            "x_extension_px": self.x_extension_px,
            "min_region_width_px": self.min_region_width_px,
            "foreground_threshold": self.foreground_threshold,
        }
