from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import BoundingBox


@dataclass(frozen=True)
class AuthorSplitDiagnostics:
    """Per-author diagnostics for spatial train/val/test partitioning."""

    author_id: str
    total_foreground_pixels: int
    centroid: tuple[float, float] | None  # (cy, cx)
    target_validation_ratio: float
    foreground_bounds: BoundingBox | None
    aligned_bounds: list[BoundingBox]
    extraction_bounds: list[BoundingBox]
    initial_validation_foreground_ratio: float
    final_validation_foreground_ratio: float
    num_train_patches: int = 0
    num_val_patches: int = 0
    num_test_patches: int = 0
    effective_validation_patch_ratio: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def with_patch_counts(
        self,
        num_train_patches: int,
        num_val_patches: int,
        num_test_patches: int,
        extra_warnings: list[str] | None = None,
    ) -> AuthorSplitDiagnostics:
        """Return a copy populated with extracted patch counts and effective ratio."""
        non_test_total = num_train_patches + num_val_patches
        effective_ratio = (
            num_val_patches / non_test_total if non_test_total > 0 else 0.0
        )
        combined_warnings = list(self.warnings)
        if extra_warnings:
            combined_warnings.extend(extra_warnings)

        return AuthorSplitDiagnostics(
            author_id=self.author_id,
            total_foreground_pixels=self.total_foreground_pixels,
            centroid=self.centroid,
            target_validation_ratio=self.target_validation_ratio,
            foreground_bounds=self.foreground_bounds,
            aligned_bounds=self.aligned_bounds,
            extraction_bounds=self.extraction_bounds,
            initial_validation_foreground_ratio=self.initial_validation_foreground_ratio,
            final_validation_foreground_ratio=self.final_validation_foreground_ratio,
            num_train_patches=num_train_patches,
            num_val_patches=num_val_patches,
            num_test_patches=num_test_patches,
            effective_validation_patch_ratio=effective_ratio,
            warnings=combined_warnings,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "author_id": self.author_id,
            "total_foreground_pixels": self.total_foreground_pixels,
            "centroid": list(self.centroid) if self.centroid is not None else None,
            "target_validation_ratio": self.target_validation_ratio,
            "foreground_bounds": (
                self.foreground_bounds.to_dict()
                if self.foreground_bounds is not None
                else None
            ),
            "aligned_bounds": [b.to_dict() for b in self.aligned_bounds],
            "extraction_bounds": [b.to_dict() for b in self.extraction_bounds],
            "initial_validation_foreground_ratio": self.initial_validation_foreground_ratio,
            "final_validation_foreground_ratio": self.final_validation_foreground_ratio,
            "num_train_patches": self.num_train_patches,
            "num_val_patches": self.num_val_patches,
            "num_test_patches": self.num_test_patches,
            "effective_validation_patch_ratio": self.effective_validation_patch_ratio,
            "warnings": list(self.warnings),
        }


def _array_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "std": None,
            "percentiles": {},
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
        "percentiles": {
            "p05": float(np.percentile(arr, 5)),
            "p25": float(np.percentile(arr, 25)),
            "p50": float(np.percentile(arr, 50)),
            "p75": float(np.percentile(arr, 75)),
            "p95": float(np.percentile(arr, 95)),
        },
    }


def summarize_diagnostics(
    diagnostics: list[AuthorSplitDiagnostics],
    min_ratio: float = 0.15,
    max_ratio: float = 0.20,
    min_train_patches: int = 1,
    min_val_patches: int = 1,
    min_test_patches: int = 1,
) -> dict[str, Any]:
    """Compute aggregate statistics across a collection of author diagnostics."""
    initial_fg = [d.initial_validation_foreground_ratio for d in diagnostics]
    final_fg = [d.final_validation_foreground_ratio for d in diagnostics]
    patch_ratios = [d.effective_validation_patch_ratio for d in diagnostics]
    train_counts = [float(d.num_train_patches) for d in diagnostics]
    val_counts = [float(d.num_val_patches) for d in diagnostics]
    test_counts = [float(d.num_test_patches) for d in diagnostics]

    outside_fg_range = [
        d.author_id
        for d in diagnostics
        if not (min_ratio <= d.final_validation_foreground_ratio <= max_ratio)
    ]
    outside_patch_range = [
        d.author_id
        for d in diagnostics
        if not (min_ratio <= d.effective_validation_patch_ratio <= max_ratio)
    ]
    insufficient_patches = [
        {
            "author_id": d.author_id,
            "train": d.num_train_patches,
            "val": d.num_val_patches,
            "test": d.num_test_patches,
            "warnings": list(d.warnings),
        }
        for d in diagnostics
        if (
            d.num_train_patches < min_train_patches
            or d.num_val_patches < min_val_patches
            or d.num_test_patches < min_test_patches
        )
    ]

    return {
        "num_authors": len(diagnostics),
        "initial_validation_foreground_ratio": _array_stats(initial_fg),
        "final_validation_foreground_ratio": _array_stats(final_fg),
        "effective_validation_patch_ratio": _array_stats(patch_ratios),
        "train_patches": _array_stats(train_counts),
        "val_patches": _array_stats(val_counts),
        "test_patches": _array_stats(test_counts),
        "authors_outside_fg_target_range": outside_fg_range,
        "authors_outside_patch_target_range": outside_patch_range,
        "authors_with_insufficient_patches": insufficient_patches,
    }
