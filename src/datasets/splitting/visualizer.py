from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from .config import BoundingBox
from .spatial_splitter import SpatialSplitPlan

# Consistent diagnostic color palette
COLOR_TEST = "#E53935"  # Red
COLOR_VALIDATION = "#43A047"  # Green
COLOR_TRAINING = "#1E88E5"  # Blue
COLOR_INITIAL_BBOX = "#FDD835"  # Yellow
COLOR_ALIGNED_BBOX = "#FB8C00"  # Orange


class SpatialSplitVisualizer:
    """
    Visual diagnostic tool for inspecting all 12 stages of the morphological
    spatial train/validation/test partitioning algorithm.
    """

    @staticmethod
    def _draw_boxes(
        ax: plt.Axes,
        boxes: Iterable[BoundingBox],
        color: str,
        linewidth: float = 1.8,
        fill_alpha: float = 0.22,
        linestyle: str = "-",
    ) -> None:
        for box in boxes:
            if box.is_empty:
                continue
            rect = mpatches.Rectangle(
                (box.x0, box.y0),
                box.width,
                box.height,
                linewidth=linewidth,
                edgecolor=color,
                facecolor=color,
                alpha=fill_alpha,
                linestyle=linestyle,
            )
            ax.add_patch(rect)
            border = mpatches.Rectangle(
                (box.x0, box.y0),
                box.width,
                box.height,
                linewidth=linewidth,
                edgecolor=color,
                facecolor="none",
                linestyle=linestyle,
            )
            ax.add_patch(border)

    def plot_all_stages(
        self,
        preprocessed_image: np.ndarray,
        plan: SpatialSplitPlan,
        save_path: str | Path | None = None,
        figsize: tuple[int, int] = (20, 18),
    ) -> plt.Figure:
        """
        Render a 4x3 grid showing all 12 diagnostic stages for a single author.

        Stages:
            1. Original preprocessed image
            2. Test region (Red)
            3. Image after test exclusion
            4. Binary foreground mask
            5. Dilated foreground mask
            6. Foreground centroid
            7. Initial foreground bounding box (Yellow)
            8. Line-aligned bounding box (Orange)
            9. Final extraction bounds (Green)
            10. Validation regions (Green)
            11. Remaining training regions (Blue)
            12. Final spatial distribution (Red=Test, Green=Val, Blue=Train, Yellow=Init)
        """
        fig, axes = plt.subplots(4, 3, figsize=figsize)
        axes_flat = axes.flatten()
        diag = plan.diagnostics

        image_after_test = preprocessed_image.copy()
        image_after_test[plan.test_excluded_mask] = 0

        # 1. Original preprocessed image
        axes_flat[0].imshow(preprocessed_image, cmap="gray")
        axes_flat[0].set_title("1. Original preprocessed image")

        # 2. Test region
        axes_flat[1].imshow(preprocessed_image, cmap="gray")
        self._draw_boxes(axes_flat[1], [plan.test_region], COLOR_TEST)
        axes_flat[1].set_title("2. Test region (Red)")

        # 3. Image after test exclusion
        axes_flat[2].imshow(image_after_test, cmap="gray")
        axes_flat[2].set_title("3. Image after test exclusion")

        # 4. Binary foreground mask
        axes_flat[3].imshow(plan.binary_mask, cmap="gray")
        axes_flat[3].set_title(
            f"4. Binary mask (raw fg={int(plan.binary_mask.sum()):,})"
        )

        # 5. Dilated foreground mask
        axes_flat[4].imshow(plan.dilated_mask, cmap="gray")
        axes_flat[4].set_title(
            f"5. Dilated mask (fg={diag.total_foreground_pixels:,})"
        )

        # 6. Foreground centroid
        axes_flat[5].imshow(plan.dilated_mask, cmap="gray")
        if diag.centroid is not None:
            cy, cx = diag.centroid
            axes_flat[5].scatter([cx], [cy], c=COLOR_INITIAL_BBOX, s=90, marker="x", linewidths=2.5)
        axes_flat[5].set_title("6. Foreground centroid")

        # 7. Initial foreground bounding box
        axes_flat[6].imshow(plan.dilated_mask, cmap="gray")
        if diag.foreground_bounds is not None:
            self._draw_boxes(axes_flat[6], [diag.foreground_bounds], COLOR_INITIAL_BBOX)
        axes_flat[6].set_title(
            f"7. Initial foreground bbox (ratio={diag.initial_validation_foreground_ratio:.3f})"
        )

        # 8. Line-aligned bounding box
        axes_flat[7].imshow(image_after_test, cmap="gray")
        self._draw_boxes(axes_flat[7], diag.aligned_bounds, COLOR_ALIGNED_BBOX)
        axes_flat[7].set_title("8. Line-aligned bounds")

        # 9. Final extraction bounds
        axes_flat[8].imshow(image_after_test, cmap="gray")
        self._draw_boxes(axes_flat[8], diag.extraction_bounds, COLOR_VALIDATION)
        axes_flat[8].set_title(
            f"9. Final extraction bounds (ratio={diag.final_validation_foreground_ratio:.3f})"
        )

        # 10. Validation regions
        axes_flat[9].imshow(preprocessed_image, cmap="gray")
        self._draw_boxes(axes_flat[9], plan.validation_regions, COLOR_VALIDATION)
        axes_flat[9].set_title(
            f"10. Validation regions ({len(plan.validation_regions)} boxes)"
        )

        # 11. Remaining training regions
        axes_flat[10].imshow(preprocessed_image, cmap="gray")
        self._draw_boxes(axes_flat[10], plan.training_regions, COLOR_TRAINING)
        axes_flat[10].set_title(
            f"11. Training regions ({len(plan.training_regions)} boxes)"
        )

        # 12. Final spatial distribution
        axes_flat[11].imshow(preprocessed_image, cmap="gray")
        self._draw_boxes(axes_flat[11], [plan.test_region], COLOR_TEST)
        self._draw_boxes(axes_flat[11], plan.training_regions, COLOR_TRAINING)
        self._draw_boxes(axes_flat[11], plan.validation_regions, COLOR_VALIDATION)
        if diag.foreground_bounds is not None:
            self._draw_boxes(
                axes_flat[11],
                [diag.foreground_bounds],
                COLOR_INITIAL_BBOX,
                fill_alpha=0.0,
                linestyle="--",
            )
        legend_handles = [
            mpatches.Patch(color=COLOR_TEST, label="Test"),
            mpatches.Patch(color=COLOR_VALIDATION, label="Validation"),
            mpatches.Patch(color=COLOR_TRAINING, label="Training"),
            mpatches.Patch(color=COLOR_INITIAL_BBOX, label="Initial BBox"),
        ]
        axes_flat[11].legend(handles=legend_handles, loc="lower right", fontsize=8)
        axes_flat[11].set_title("12. Final spatial distribution")

        for ax in axes_flat:
            ax.set_xticks([])
            ax.set_yticks([])

        warn_str = ", ".join(diag.warnings) if diag.warnings else "none"
        fig.suptitle(
            f"Author: {plan.author_id} | Lines: {len(plan.valid_lines)} | "
            f"Val fg ratio: {diag.final_validation_foreground_ratio:.3f} | "
            f"Patches (Tr/Val/Te): {diag.num_train_patches}/{diag.num_val_patches}/{diag.num_test_patches} | "
            f"Warnings: {warn_str}",
            fontsize=11,
        )
        plt.tight_layout(rect=(0, 0, 1, 0.96))

        if save_path is not None:
            out = Path(save_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=150, bbox_inches="tight")

        return fig
