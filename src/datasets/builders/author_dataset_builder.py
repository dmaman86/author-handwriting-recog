from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ...io import ImageTransformer, PatchExtractor
from ..loaders import AuthorInfo
from ..splitting import (
    AuthorSplitDiagnostics,
    BoundingBox,
    SpatialDocumentSplitter,
    SpatialSplitConfig,
    SpatialSplitPlan,
)


@dataclass(frozen=True)
class PatchDataset:
    images: np.ndarray  # shape: (N, H, W)
    labels: np.ndarray  # shape: (N,)


@dataclass(frozen=True)
class AuthorDataset:
    train: PatchDataset
    val: PatchDataset
    test: PatchDataset
    diagnostics: AuthorSplitDiagnostics | None = None


class AuthorDatasetBuilder:

    def __init__(
        self,
        images_dir: str | Path,
        transformer: ImageTransformer,
        patch_extractor: PatchExtractor,
        load_fn: Callable[[Path], np.ndarray],
        spatial_splitter: SpatialDocumentSplitter | None = None,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.transformer = transformer
        self.patch_extractor = patch_extractor
        self.load_fn = load_fn
        self.spatial_splitter = spatial_splitter or SpatialDocumentSplitter(
            SpatialSplitConfig(min_region_width_px=patch_extractor.output_patch_width)
        )

    def _load_author_image(self, author_id: str) -> np.ndarray:
        image_path = self.images_dir / f"{author_id}.jpg"
        raw_image = self.load_fn(image_path)

        return self.transformer.binarize_and_invert(raw_image.copy())

    def _build_test_data(self, image: np.ndarray, info: AuthorInfo) -> list[np.ndarray]:
        """Phase 1: Immutable test region extraction (identical to baseline)."""
        test_top = info.test_area_top
        test_bottom = info.test_area_bottom
        segment = image[test_top:test_bottom, :]
        return self.patch_extractor.get_filtered_patches(segment)

    def _extract_patches_from_regions(
        self,
        image: np.ndarray,
        regions: list[BoundingBox],
    ) -> list[np.ndarray]:
        """
        Extract patches from each contiguous bounding box independently.

        Separated regions are never concatenated, preserving strict spatial boundaries.
        """
        patches: list[np.ndarray] = []
        min_width = self.patch_extractor.output_patch_width

        for box in regions:
            if box.is_empty or box.width < min_width:
                continue
            segment = image[box.y0 : box.y1, box.x0 : box.x1]
            patches.extend(self.patch_extractor.get_filtered_patches(segment))

        return patches

    def _to_dataset(self, patches: list[np.ndarray], label_id: int) -> PatchDataset:
        if not patches:
            h = self.patch_extractor.output_patch_height
            w = self.patch_extractor.output_patch_width
            return PatchDataset(
                images=np.empty((0, h, w), dtype=np.uint8),
                labels=np.empty((0,), dtype=np.int32),
            )

        images = np.stack(patches, axis=0).astype(np.uint8)
        labels = np.full((images.shape[0],), label_id, dtype=np.int32)
        return PatchDataset(images=images, labels=labels)

    def build_with_plan(
        self,
        info: AuthorInfo,
        label_id: int,
    ) -> tuple[AuthorDataset, SpatialSplitPlan, np.ndarray]:
        """
        Run Phases 1-6 and return the AuthorDataset alongside the full SpatialSplitPlan
        and preprocessed image for diagnostic inspection and visualization.
        """
        image = self._load_author_image(info.author_id)

        # Phase 1: Test region extraction (immutable).
        test_patches = self._build_test_data(image, info)

        # Phases 2-4 + Phase 6 region planning (on un-modified preprocessed image copy).
        plan = self.spatial_splitter.plan(preprocessed_image=image, info=info)

        # Phase 5: Validation patch extraction strictly from extraction_bounds.
        val_patches = self._extract_patches_from_regions(
            image=image,
            regions=plan.validation_regions,
        )

        # Phase 6: Training patch extraction strictly from remaining disjoint regions.
        train_patches = self._extract_patches_from_regions(
            image=image,
            regions=plan.training_regions,
        )

        extra_warnings: list[str] = []
        if not test_patches:
            extra_warnings.append("empty_test_patches")
        if not val_patches:
            extra_warnings.append("empty_val_patches")
        if not train_patches:
            extra_warnings.append("empty_train_patches")

        diagnostics = plan.diagnostics.with_patch_counts(
            num_train_patches=len(train_patches),
            num_val_patches=len(val_patches),
            num_test_patches=len(test_patches),
            extra_warnings=extra_warnings,
        )

        updated_plan = SpatialSplitPlan(
            author_id=plan.author_id,
            test_region=plan.test_region,
            binary_mask=plan.binary_mask,
            dilated_mask=plan.dilated_mask,
            test_excluded_mask=plan.test_excluded_mask,
            validation_mask=plan.validation_mask,
            training_regions=plan.training_regions,
            validation_regions=plan.validation_regions,
            valid_lines=plan.valid_lines,
            diagnostics=diagnostics,
        )

        author_dataset = AuthorDataset(
            train=self._to_dataset(train_patches, label_id),
            val=self._to_dataset(val_patches, label_id),
            test=self._to_dataset(test_patches, label_id),
            diagnostics=diagnostics,
        )

        return author_dataset, updated_plan, image

    def build(self, info: AuthorInfo, label_id: int) -> AuthorDataset:
        author_dataset, _, _ = self.build_with_plan(info=info, label_id=label_id)
        return author_dataset
