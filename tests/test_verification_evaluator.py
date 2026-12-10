from __future__ import annotations

from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.evaluator.verification_evaluator import (
    VerificationEvaluator,
    extract_verification_data,
)


def _make_mock_triplet_report(
    sim_ap: list[float] | np.ndarray,
    sim_an: list[float] | np.ndarray,
    n_authors: int = 5,
) -> SimpleNamespace:
    sim_ap_arr = np.asarray(sim_ap, dtype=np.float64)
    sim_an_arr = np.asarray(sim_an, dtype=np.float64)
    n = len(sim_ap_arr)
    anchors = np.arange(n) % max(n_authors, 1)
    negatives = (anchors + 1) % max(n_authors, 2)
    df = pd.DataFrame(
        {
            "anchor_label": anchors,
            "positive_label": anchors,
            "negative_label": negatives,
            "sim_ap": sim_ap_arr,
            "sim_an": sim_an_arr,
        }
    )
    return SimpleNamespace(df_triplets=df, n_triplets=n)


def test_extract_verification_data_assigns_labels_and_similarities() -> None:
    report = _make_mock_triplet_report(
        sim_ap=[0.8, 0.7, 0.9],
        sim_an=[-0.1, 0.1, -0.2],
        n_authors=3,
    )
    data = extract_verification_data(report)

    assert data.n_triplets == 3
    assert data.n_positive_pairs == 3
    assert data.n_negative_pairs == 3
    assert data.n_authors == 3
    np.testing.assert_array_equal(data.labels, np.array([1, 1, 1, 0, 0, 0], dtype=np.int32))
    np.testing.assert_allclose(data.similarities, [0.8, 0.7, 0.9, -0.1, 0.1, -0.2])


def test_calibration_perfectly_separable_and_finite_threshold() -> None:
    evaluator = VerificationEvaluator()
    report = _make_mock_triplet_report(
        sim_ap=[0.7, 0.8, 0.9, 0.95],
        sim_an=[-0.3, -0.1, 0.0, 0.1],
    )

    cal = evaluator.calibrate(report, calibration_source="Seen Validation")
    assert np.isfinite(cal.threshold)
    assert cal.roc_auc == pytest.approx(1.0)
    assert cal.youden_j == pytest.approx(1.0)
    assert cal.tpr == pytest.approx(1.0)
    assert cal.fpr == pytest.approx(0.0)
    assert 0.1 < cal.threshold <= 0.7

    eval_report = evaluator.evaluate(report, threshold=cal.threshold, split_name="Seen Validation")
    m = eval_report.metrics
    assert m.accuracy == pytest.approx(1.0)
    assert m.balanced_accuracy == pytest.approx(1.0)
    assert m.precision == pytest.approx(1.0)
    assert m.recall == pytest.approx(1.0)
    assert m.f1_score == pytest.approx(1.0)
    assert m.tpr == pytest.approx(1.0)
    assert m.fpr == pytest.approx(0.0)
    assert m.tnr == pytest.approx(1.0)
    assert m.fnr == pytest.approx(0.0)
    assert (m.tn, m.fp, m.fn, m.tp) == (4, 0, 0, 4)


def test_calibration_deterministic_tie_breaking_and_reproducibility() -> None:
    evaluator = VerificationEvaluator()
    # Two distinct thresholds yield identical Youden's J = 0.5:
    # threshold=0.6 -> TP=1, FP=0 (TPR=0.5, FPR=0.0, J=0.5)
    # threshold=0.4 -> TP=2, FP=1 (TPR=1.0, FPR=0.5, J=0.5)
    # Policy prefers highest TPR -> threshold=0.4
    labels = np.array([1, 1, 0, 0], dtype=np.int32)
    sims = np.array([0.6, 0.4, 0.5, 0.2], dtype=np.float64)

    cal_a = evaluator.calibrate_from_arrays(labels, sims)
    cal_b = evaluator.calibrate_from_arrays(labels, sims)

    assert cal_a == cal_b
    assert cal_a.youden_j == pytest.approx(0.5)
    assert cal_a.tpr == pytest.approx(1.0)
    assert cal_a.threshold == pytest.approx(0.4)


def test_overlapping_distributions_and_confusion_matrix_metrics() -> None:
    evaluator = VerificationEvaluator()
    labels = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int32)
    sims = np.array([0.8, 0.6, 0.4, 0.2, 0.5, 0.3, 0.1, -0.2], dtype=np.float64)

    report = evaluator.evaluate_from_arrays(
        labels=labels,
        similarities=sims,
        threshold=0.45,
        split_name="Seen Test",
    )
    # Predictions >= 0.45: pos -> [1, 1, 0, 0] (TP=2, FN=2); neg -> [1, 0, 0, 0] (FP=1, TN=3)
    m = report.metrics
    assert (m.tn, m.fp, m.fn, m.tp) == (3, 1, 2, 2)
    np.testing.assert_array_equal(m.confusion_matrix, np.array([[3, 1], [2, 2]]))
    assert m.n_positive_pairs == 4
    assert m.n_negative_pairs == 4
    assert m.n_pairs == 8
    assert m.accuracy == pytest.approx(5 / 8)
    assert m.tpr == pytest.approx(2 / 4)
    assert m.fpr == pytest.approx(1 / 4)
    assert m.tnr == pytest.approx(3 / 4)
    assert m.fnr == pytest.approx(2 / 4)
    assert m.balanced_accuracy == pytest.approx(0.5 * (0.5 + 0.75))
    assert m.precision == pytest.approx(2 / 3)
    assert m.recall == pytest.approx(2 / 4)
    assert m.f1_score == pytest.approx(2 * (2 / 3) * 0.5 / ((2 / 3) + 0.5))


def test_constant_similarity_scores_degenerate_distribution() -> None:
    evaluator = VerificationEvaluator()
    labels = np.array([1, 1, 0, 0], dtype=np.int32)
    sims = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)

    cal = evaluator.calibrate_from_arrays(labels, sims)
    assert np.isfinite(cal.threshold)
    assert cal.threshold == pytest.approx(0.5)
    assert cal.roc_auc == pytest.approx(0.5)
    assert cal.youden_j == pytest.approx(0.0)

    report = evaluator.evaluate_from_arrays(labels, sims, threshold=cal.threshold)
    assert report.metrics.tpr == pytest.approx(1.0)
    assert report.metrics.fpr == pytest.approx(1.0)
    assert report.metrics.balanced_accuracy == pytest.approx(0.5)


def test_frozen_threshold_identical_across_distinct_test_distributions() -> None:
    evaluator = VerificationEvaluator()

    val_report = _make_mock_triplet_report(
        sim_ap=[0.60, 0.65, 0.70, 0.75],
        sim_an=[0.10, 0.15, 0.20, 0.25],
    )
    seen_test_report = _make_mock_triplet_report(
        sim_ap=[0.80, 0.85, 0.90, 0.92],
        sim_an=[-0.20, -0.10, 0.05, 0.15],
    )
    unseen_test_report = _make_mock_triplet_report(
        sim_ap=[0.40, 0.55, 0.62, 0.70],
        sim_an=[0.20, 0.35, 0.50, 0.65],
    )

    cal = evaluator.calibrate(val_report, calibration_source="Seen Validation")

    val_ver = evaluator.evaluate(val_report, threshold=cal.threshold, split_name="Seen Validation")
    seen_ver = evaluator.evaluate(seen_test_report, threshold=cal.threshold, split_name="Seen Test")
    unseen_ver = evaluator.evaluate(unseen_test_report, threshold=cal.threshold, split_name="Unseen Test")

    assert val_ver.threshold == cal.threshold
    assert seen_ver.threshold == cal.threshold
    assert unseen_ver.threshold == cal.threshold

    table = VerificationEvaluator.build_comparison_table([val_ver, seen_ver, unseen_ver])
    assert list(table.columns) == ["Seen Validation", "Seen Test", "Unseen Test"]
    assert table.loc["Threshold", "Seen Validation"] == cal.threshold
    assert table.loc["Threshold", "Seen Test"] == cal.threshold
    assert table.loc["Threshold", "Unseen Test"] == cal.threshold


def test_modifying_test_data_does_not_affect_validation_calibration() -> None:
    evaluator = VerificationEvaluator()
    val_report = _make_mock_triplet_report(
        sim_ap=[0.62, 0.68, 0.74, 0.80],
        sim_an=[0.05, 0.12, 0.18, 0.24],
    )
    test_v1 = _make_mock_triplet_report(
        sim_ap=[0.90, 0.95, 0.88, 0.91],
        sim_an=[-0.40, -0.30, -0.20, -0.10],
    )
    test_v2 = _make_mock_triplet_report(
        sim_ap=[0.10, 0.15, 0.20, 0.25],
        sim_an=[0.70, 0.75, 0.80, 0.85],
    )

    cal_before = evaluator.calibrate(val_report)
    _ = evaluator.evaluate(test_v1, threshold=cal_before.threshold, split_name="Test V1")
    cal_after = evaluator.calibrate(val_report)
    _ = evaluator.evaluate(test_v2, threshold=cal_after.threshold, split_name="Test V2")

    assert cal_before == cal_after


def test_threshold_and_report_immutability() -> None:
    evaluator = VerificationEvaluator()
    report = _make_mock_triplet_report([0.8, 0.9], [0.1, 0.2])
    cal = evaluator.calibrate(report)
    ver = evaluator.evaluate(report, threshold=cal.threshold)

    with pytest.raises(FrozenInstanceError):
        cal.threshold = 0.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        ver.threshold = 0.0  # type: ignore[misc]


def test_invalid_inputs_raise_explicit_value_errors() -> None:
    evaluator = VerificationEvaluator()

    # Empty DataFrame
    with pytest.raises(ValueError, match="empty"):
        extract_verification_data(SimpleNamespace(df_triplets=pd.DataFrame()))

    # Empty arrays
    with pytest.raises(ValueError, match="empty"):
        evaluator.calibrate_from_arrays(np.array([]), np.array([]))

    # Inconsistent lengths
    with pytest.raises(ValueError, match="Inconsistent array lengths"):
        evaluator.calibrate_from_arrays(np.array([1, 0]), np.array([0.5]))

    # Missing negative class
    with pytest.raises(ValueError, match="Both positive"):
        evaluator.calibrate_from_arrays(np.array([1, 1]), np.array([0.5, 0.6]))

    # Missing positive class
    with pytest.raises(ValueError, match="Both positive"):
        evaluator.calibrate_from_arrays(np.array([0, 0]), np.array([0.1, 0.2]))

    # Invalid label values
    with pytest.raises(ValueError, match="Invalid binary labels"):
        evaluator.calibrate_from_arrays(np.array([0, 1, 2]), np.array([0.1, 0.5, 0.9]))

    # NaN similarity
    with pytest.raises(ValueError, match="NaN or Infinity"):
        evaluator.calibrate_from_arrays(np.array([1, 0]), np.array([np.nan, 0.2]))

    # Infinite similarity
    with pytest.raises(ValueError, match="NaN or Infinity"):
        evaluator.calibrate_from_arrays(np.array([1, 0]), np.array([0.8, np.inf]))

    # Non-finite operating threshold
    with pytest.raises(ValueError, match="finite"):
        evaluator.evaluate_from_arrays(np.array([1, 0]), np.array([0.8, 0.2]), threshold=np.inf)
