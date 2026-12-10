from __future__ import annotations

import numpy as np
import pytest

from src.datasets.loaders.author_metadata_loader import AuthorInfo
from src.datasets.splitting import (
    BoundingBox,
    IntegralBBoxSelector,
    IntegralImage,
    LineBoundsAligner,
    MorphologicalAnalyzer,
    SpatialDocumentSplitter,
    SpatialSplitConfig,
    summarize_diagnostics,
)


def _make_synthetic_document(
    num_non_test_lines: int,
    image_width: int = 2000,
    line_height: int = 180,
    test_position: str = "middle",
    incomplete_line_indices: set[int] | None = None,
) -> tuple[np.ndarray, AuthorInfo]:
    """
    Create a deterministic synthetic inverted binary document (white ink = 255 on black = 0)
    with explicit line bands and an immutable test band.
    """
    incomplete_line_indices = incomplete_line_indices or set()
    total_bands = num_non_test_lines + 1  # +1 for test band
    gap = 20
    margin_top = 40
    margin_bottom = 40
    band_step = line_height + gap
    image_height = margin_top + total_bands * band_step + margin_bottom

    image = np.zeros((image_height, image_width), dtype=np.uint8)

    if test_position == "top":
        test_idx = 0
    elif test_position == "bottom":
        test_idx = total_bands - 1
    else:
        test_idx = total_bands // 2

    lines: list[tuple[int, int]] = []
    test_top = 0
    test_bottom = 0

    for band_idx in range(total_bands):
        y0 = margin_top + band_idx * band_step
        y1 = y0 + line_height
        lines.append((y0, y1))

        if band_idx == test_idx:
            test_top, test_bottom = y0, y1
            # Draw dense handwriting strokes in test region
            image[y0 + 40 : y1 - 40, 100 : image_width - 100 : 12] = 255
            image[y0 + 70 : y0 + 110, 100 : image_width - 100] = 255
        else:
            x_end = (
                image_width // 2
                if band_idx in incomplete_line_indices
                else image_width - 100
            )
            # Draw simulated Hebrew-like character blocks along the line
            for x in range(100, x_end - 20, 28):
                image[y0 + 35 : y1 - 35, x : x + 16] = 255

    info = AuthorInfo(
        author_id=f"synth_{num_non_test_lines}lines_{test_position}",
        lines=lines,
        test_area_top=test_top,
        test_area_bottom=test_bottom,
        scale_factor=1.0,
        line_height=line_height,
    )
    return image, info


def _build_region_mask(shape: tuple[int, int], boxes: list[BoundingBox]) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    for b in boxes:
        if not b.is_empty:
            mask[b.y0 : b.y1, b.x0 : b.x1] = True
    return mask


def _assert_zero_spatial_overlap(image_shape: tuple[int, int], plan) -> None:
    """Verify strict spatial disjointness using coordinate masks, not pixel values."""
    mask_test = _build_region_mask(image_shape, [plan.test_region])
    mask_val = _build_region_mask(image_shape, plan.validation_regions)
    mask_train = _build_region_mask(image_shape, plan.training_regions)

    assert int((mask_train & mask_val).sum()) == 0, "Train and Validation overlap spatially!"
    assert int((mask_train & mask_test).sum()) == 0, "Train and Test overlap spatially!"
    assert int((mask_val & mask_test).sum()) == 0, "Validation and Test overlap spatially!"


def test_integral_image_matches_brute_force() -> None:
    rng = np.random.default_rng(42)
    mask = rng.integers(0, 2, size=(120, 200), dtype=np.uint8)
    ii = IntegralImage(mask)

    for _ in range(50):
        y0, y1 = sorted(rng.integers(0, 121, size=2).tolist())
        x0, x1 = sorted(rng.integers(0, 201, size=2).tolist())
        box = BoundingBox(y0=y0, y1=y1, x0=x0, x1=x1)
        expected = int(mask[y0:y1, x0:x1].sum())
        assert ii.query(box) == expected


def test_morphological_analyzer_counts_centroid_and_test_exclusion() -> None:
    img = np.zeros((200, 300), dtype=np.uint8)
    # Place white block inside test region [80, 120) and outside [20, 40)
    img[85:115, 50:250] = 255
    img[20:40, 100:200] = 255

    excluded = np.zeros_like(img, dtype=bool)
    excluded[80:120, :] = True

    cfg = SpatialSplitConfig(dilation_kernel_size=(5, 5), dilation_iterations=1)
    analyzer = MorphologicalAnalyzer(cfg)
    result = analyzer.analyze(img, excluded)

    assert result.raw_foreground_pixels == 20 * 100
    assert int(result.binary_mask[80:120, :].sum()) == 0
    # Test exclusion must remain enforced even after dilation.
    assert int(result.dilated_mask[80:120, :].sum()) == 0
    assert result.centroid is not None
    cy, cx = result.centroid
    assert 20.0 <= cy <= 40.0
    assert 145.0 <= cx <= 155.0


def test_bbox_selection_target_range_and_reproducibility() -> None:
    image, info = _make_synthetic_document(num_non_test_lines=8, test_position="top")
    splitter = SpatialDocumentSplitter(SpatialSplitConfig(min_region_width_px=360))

    plan_a = splitter.plan(image, info)
    plan_b = splitter.plan(image, info)

    assert plan_a.diagnostics.foreground_bounds == plan_b.diagnostics.foreground_bounds
    assert plan_a.diagnostics.aligned_bounds == plan_b.diagnostics.aligned_bounds
    assert plan_a.diagnostics.extraction_bounds == plan_b.diagnostics.extraction_bounds
    assert plan_a.training_regions == plan_b.training_regions
    assert 0.15 <= plan_a.diagnostics.initial_validation_foreground_ratio <= 0.20
    _assert_zero_spatial_overlap(image.shape, plan_a)


def test_centroid_inside_test_region_is_relocated_deterministically() -> None:
    # Symmetric lines above and below a central test band place the centroid inside Test.
    image, info = _make_synthetic_document(num_non_test_lines=4, test_position="middle")
    splitter = SpatialDocumentSplitter(SpatialSplitConfig(min_region_width_px=360))

    plan = splitter.plan(image, info)
    assert "centroid_inside_excluded_region_relocated" in plan.diagnostics.warnings
    assert plan.diagnostics.foreground_bounds is not None
    _assert_zero_spatial_overlap(image.shape, plan)


def test_bbox_crossing_test_band_splits_into_valid_regions() -> None:
    box = BoundingBox(y0=100, y1=500, x0=200, x1=800)
    pieces = box.split_around_y_band(250, 350)

    assert len(pieces) == 2
    assert pieces[0] == BoundingBox(y0=100, y1=250, x0=200, x1=800)
    assert pieces[1] == BoundingBox(y0=350, y1=500, x0=200, x1=800)
    assert all(not p.overlaps_y_band(250, 350) for p in pieces)


@pytest.mark.parametrize("num_lines", [1, 2, 3, 5, 10])
def test_synthetic_documents_with_varying_line_counts(num_lines: int) -> None:
    image, info = _make_synthetic_document(
        num_non_test_lines=num_lines,
        image_width=2000,
        test_position="top",
        incomplete_line_indices={1} if num_lines >= 3 else set(),
    )
    cfg = SpatialSplitConfig(min_region_width_px=360)
    splitter = SpatialDocumentSplitter(cfg)
    plan = splitter.plan(image, info)

    _assert_zero_spatial_overlap(image.shape, plan)
    assert len(plan.validation_regions) >= 1
    assert len(plan.training_regions) >= 1
    # Every training and validation region must meet minimum patch width without concatenation.
    assert all(r.width >= 360 for r in plan.validation_regions)
    assert all(r.width >= 360 for r in plan.training_regions)


def test_empty_and_insufficient_regions_emit_explicit_warnings() -> None:
    empty_img = np.zeros((400, 800), dtype=np.uint8)
    info = AuthorInfo(
        author_id="empty_doc",
        lines=[(20, 180), (200, 360)],
        test_area_top=20,
        test_area_bottom=180,
        scale_factor=1.0,
        line_height=160,
    )
    splitter = SpatialDocumentSplitter(SpatialSplitConfig(min_region_width_px=360))
    plan = splitter.plan(empty_img, info)

    assert plan.diagnostics.total_foreground_pixels == 0
    assert "empty_foreground_mask" in plan.diagnostics.warnings
    assert plan.validation_regions == []
    _assert_zero_spatial_overlap(empty_img.shape, plan)


def test_narrow_document_single_line_cannot_split_without_overlap() -> None:
    # Document width 400 px: validation takes 360 px, leaving only 40 px (< 360 px) for train.
    image, info = _make_synthetic_document(
        num_non_test_lines=1,
        image_width=400,
        test_position="top",
    )
    splitter = SpatialDocumentSplitter(SpatialSplitConfig(min_region_width_px=360))
    plan = splitter.plan(image, info)

    _assert_zero_spatial_overlap(image.shape, plan)
    assert len(plan.validation_regions) == 1
    assert plan.training_regions == []
    assert "no_training_regions_available" in plan.diagnostics.warnings


def test_line_y_extension_clamps_to_image_bounds_and_avoids_test() -> None:
    # Line starts near y=0 where raw_center + 15% - half would go negative without clamping.
    info = AuthorInfo(
        author_id="edge_clamp",
        lines=[(0, 100), (150, 330), (350, 530)],
        test_area_top=150,
        test_area_bottom=330,
        scale_factor=1.0,
        line_height=180,
    )
    aligner = LineBoundsAligner(SpatialSplitConfig())
    valid_lines = aligner.compute_valid_lines(info, image_height=540)

    assert len(valid_lines) == 2
    for band in valid_lines:
        assert 0 <= band.ext_y0 < band.ext_y1 <= 540
        assert not (band.ext_y0 < 330 and 150 < band.ext_y1)


def test_summarize_diagnostics_statistics() -> None:
    image1, info1 = _make_synthetic_document(num_non_test_lines=5, test_position="top")
    image2, info2 = _make_synthetic_document(num_non_test_lines=2, test_position="top")
    splitter = SpatialDocumentSplitter(SpatialSplitConfig(min_region_width_px=360))

    d1 = splitter.plan(image1, info1).diagnostics.with_patch_counts(100, 20, 15)
    d2 = splitter.plan(image2, info2).diagnostics.with_patch_counts(40, 10, 12)

    summary = summarize_diagnostics([d1, d2])
    assert summary["num_authors"] == 2
    assert summary["effective_validation_patch_ratio"]["min"] == pytest.approx(20 / 120)
    assert summary["effective_validation_patch_ratio"]["max"] == pytest.approx(10 / 50)
    assert summary["authors_with_insufficient_patches"] == []
