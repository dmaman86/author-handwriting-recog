from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

if TYPE_CHECKING:
    from ..io import LoggerFactory
    from .triplet_evaluator import TripletReport


@dataclass(frozen=True)
class VerificationData:
    """Binary author-verification pairs extracted from a TripletReport."""

    labels: np.ndarray  # int32: 1 for Anchor-Positive, 0 for Anchor-Negative
    similarities: np.ndarray  # float64: continuous similarity scores
    n_triplets: int
    n_positive_pairs: int
    n_negative_pairs: int
    n_authors: int | None = None


@dataclass(frozen=True)
class ThresholdCalibration:
    """Frozen operating threshold calibrated exclusively on validation data."""

    threshold: float
    youden_j: float
    tpr: float
    fpr: float
    roc_auc: float
    calibration_source: str = "Seen Validation"
    calibration_method: str = "Youden's J statistic"
    tie_breaking_policy: str = (
        "highest_tpr_then_lowest_fpr_then_highest_threshold"
    )
    n_positive_pairs: int = 0
    n_negative_pairs: int = 0


@dataclass(frozen=True)
class VerificationCurveData:
    """Threshold-independent verification curves and ROC-AUC."""

    fpr: np.ndarray
    tpr: np.ndarray
    roc_thresholds: np.ndarray
    precision: np.ndarray
    recall: np.ndarray
    pr_thresholds: np.ndarray
    roc_auc: float


@dataclass(frozen=True)
class VerificationMetrics:
    """Threshold-dependent and threshold-independent verification metrics."""

    threshold: float
    roc_auc: float
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    f1_score: float
    tpr: float
    fpr: float
    tnr: float
    fnr: float
    tp: int
    tn: int
    fp: int
    fn: int
    confusion_matrix: np.ndarray  # shape (2, 2): [[tn, fp], [fn, tp]]
    n_positive_pairs: int
    n_negative_pairs: int

    @property
    def n_pairs(self) -> int:
        return self.n_positive_pairs + self.n_negative_pairs


@dataclass(frozen=True)
class VerificationReport:
    """Immutable report for binary Author Verification on a single split."""

    split_name: str
    threshold: float
    calibration_source: str
    calibration_method: str
    threshold_policy: str
    similarity_metric: str
    n_authors: int | None
    n_triplets: int
    metrics: VerificationMetrics
    curves: VerificationCurveData
    labels: np.ndarray
    similarities: np.ndarray
    predictions: np.ndarray


def _validate_labels_and_similarities(
    labels: np.ndarray,
    similarities: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate binary labels and continuous similarity arrays."""
    labels_arr = np.asarray(labels)
    sims_arr = np.asarray(similarities, dtype=np.float64)

    if labels_arr.ndim != 1 or sims_arr.ndim != 1:
        raise ValueError(
            "labels and similarities must be 1D arrays; "
            f"got shapes {labels_arr.shape} and {sims_arr.shape}."
        )
    if labels_arr.size == 0 or sims_arr.size == 0:
        raise ValueError("labels and similarities cannot be empty.")
    if labels_arr.size != sims_arr.size:
        raise ValueError(
            f"Inconsistent array lengths: labels={labels_arr.size}, "
            f"similarities={sims_arr.size}."
        )
    if not np.all(np.isfinite(sims_arr)):
        raise ValueError("similarities contain NaN or Infinity values.")

    unique_labels = set(np.unique(labels_arr).tolist())
    if not unique_labels.issubset({0, 1}):
        raise ValueError(
            f"Invalid binary labels: expected subset of {{0, 1}}, got {sorted(unique_labels)}."
        )
    if unique_labels != {0, 1}:
        raise ValueError(
            f"Both positive (1) and negative (0) classes are required; got {sorted(unique_labels)}."
        )

    return labels_arr.astype(np.int32), sims_arr


def extract_verification_data(report: TripletReport) -> VerificationData:
    """
    Extract binary verification labels and continuous similarity scores
    from a TripletReport.

    Each row in report.df_triplets represents one individual triplet and yields
    two verification pairs:
    - Anchor-Positive (sim_ap) -> label 1
    - Anchor-Negative (sim_an) -> label 0
    """
    df = report.df_triplets
    if df is None or df.empty:
        raise ValueError("TripletReport.df_triplets is empty.")

    required_cols = {"sim_ap", "sim_an"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"TripletReport.df_triplets is missing required columns: {sorted(missing)}."
        )

    positive = df["sim_ap"].to_numpy(dtype=np.float64)
    negative = df["sim_an"].to_numpy(dtype=np.float64)

    labels = np.concatenate(
        [
            np.ones(len(positive), dtype=np.int32),
            np.zeros(len(negative), dtype=np.int32),
        ]
    )
    similarities = np.concatenate([positive, negative])

    labels, similarities = _validate_labels_and_similarities(labels, similarities)

    n_authors: int | None = None
    author_cols = [c for c in ("anchor_label", "positive_label", "negative_label") if c in df.columns]
    if author_cols:
        author_values = np.concatenate([df[c].to_numpy() for c in author_cols])
        n_authors = int(np.unique(author_values).size)

    return VerificationData(
        labels=labels,
        similarities=similarities,
        n_triplets=len(df),
        n_positive_pairs=len(positive),
        n_negative_pairs=len(negative),
        n_authors=n_authors,
    )


class VerificationEvaluator:
    """
    Calibrates a frozen similarity decision threshold on Seen Validation and
    evaluates binary Author Verification across Seen Validation, Seen Test,
    and Unseen Test without recalibrating on test splits.
    """

    TIE_BREAKING_POLICY = "highest_tpr_then_lowest_fpr_then_highest_threshold"
    CALIBRATION_METHOD = "Youden's J statistic"
    THRESHOLD_POLICY = "Fixed across evaluation splits"

    def __init__(
        self,
        logger: LoggerFactory | None = None,
        similarity_metric: str = "cosine_similarity",
    ) -> None:
        self.logger = logger
        self.similarity_metric = similarity_metric

    def _log(self, message: str) -> None:
        if self.logger is not None:
            self.logger.info(message)

    def extract_data(self, report: TripletReport) -> VerificationData:
        return extract_verification_data(report)

    def calibrate_from_arrays(
        self,
        labels: np.ndarray,
        similarities: np.ndarray,
        calibration_source: str = "Seen Validation",
    ) -> ThresholdCalibration:
        """
        Calibrate an operating similarity threshold using Youden's J statistic
        (J = TPR - FPR) over finite ROC thresholds.

        Deterministic tie-breaking among equally optimal thresholds:
        1. Highest TPR
        2. Lowest FPR
        3. Highest threshold
        """
        labels_arr, sims_arr = _validate_labels_and_similarities(labels, similarities)

        fpr, tpr, thresholds = roc_curve(labels_arr, sims_arr)
        roc_auc = float(roc_auc_score(labels_arr, sims_arr))

        valid_indices = np.flatnonzero(np.isfinite(thresholds))
        if valid_indices.size == 0:
            raise ValueError(
                "No finite ROC thresholds available for calibration."
            )

        youden_values = tpr[valid_indices] - fpr[valid_indices]
        max_j = float(np.max(youden_values))
        tied_mask = np.isclose(youden_values, max_j, rtol=0.0, atol=1e-12)
        tied_indices = valid_indices[tied_mask]

        # Deterministic tie-breaking: highest TPR, then lowest FPR, then highest threshold.
        best_idx = max(
            tied_indices.tolist(),
            key=lambda idx: (
                float(tpr[idx]),
                -float(fpr[idx]),
                float(thresholds[idx]),
            ),
        )

        calibration = ThresholdCalibration(
            threshold=float(thresholds[best_idx]),
            youden_j=float(tpr[best_idx] - fpr[best_idx]),
            tpr=float(tpr[best_idx]),
            fpr=float(fpr[best_idx]),
            roc_auc=roc_auc,
            calibration_source=calibration_source,
            calibration_method=self.CALIBRATION_METHOD,
            tie_breaking_policy=self.TIE_BREAKING_POLICY,
            n_positive_pairs=int(np.sum(labels_arr == 1)),
            n_negative_pairs=int(np.sum(labels_arr == 0)),
        )

        self._log(
            f"[VerificationEvaluator] Calibrated threshold={calibration.threshold:.4f} "
            f"(J={calibration.youden_j:.4f}, TPR={calibration.tpr:.4f}, "
            f"FPR={calibration.fpr:.4f}, AUC={calibration.roc_auc:.4f}) "
            f"from {calibration_source}"
        )
        return calibration

    def calibrate(
        self,
        report: TripletReport,
        calibration_source: str = "Seen Validation",
    ) -> ThresholdCalibration:
        """Calibrate threshold exclusively from a validation TripletReport."""
        data = self.extract_data(report)
        return self.calibrate_from_arrays(
            labels=data.labels,
            similarities=data.similarities,
            calibration_source=calibration_source,
        )

    def evaluate_from_arrays(
        self,
        labels: np.ndarray,
        similarities: np.ndarray,
        threshold: float,
        split_name: str = "Evaluation",
        calibration_source: str = "Seen Validation",
        n_authors: int | None = None,
        n_triplets: int | None = None,
    ) -> VerificationReport:
        """
        Evaluate binary author verification using a frozen, pre-calibrated threshold.

        The threshold is never modified or recalibrated during evaluation.
        """
        if not np.isfinite(threshold):
            raise ValueError(f"Operating threshold must be finite; got {threshold}.")

        frozen_threshold = float(threshold)
        labels_arr, sims_arr = _validate_labels_and_similarities(labels, similarities)

        # Threshold-independent metrics (for analysis only; never used to alter threshold).
        fpr_curve, tpr_curve, roc_thresholds = roc_curve(labels_arr, sims_arr)
        precision_curve, recall_curve, pr_thresholds = precision_recall_curve(
            labels_arr, sims_arr
        )
        roc_auc = float(roc_auc_score(labels_arr, sims_arr))

        curves = VerificationCurveData(
            fpr=fpr_curve,
            tpr=tpr_curve,
            roc_thresholds=roc_thresholds,
            precision=precision_curve,
            recall=recall_curve,
            pr_thresholds=pr_thresholds,
            roc_auc=roc_auc,
        )

        # Threshold-dependent binary predictions and metrics.
        predictions = (sims_arr >= frozen_threshold).astype(np.int32)
        cm = confusion_matrix(labels_arr, predictions, labels=[0, 1])
        tn, fp, fn, tp = (int(x) for x in cm.ravel())

        n_pos = tp + fn
        n_neg = tn + fp
        tpr_val = tp / n_pos if n_pos > 0 else 0.0
        fpr_val = fp / n_neg if n_neg > 0 else 0.0
        tnr_val = tn / n_neg if n_neg > 0 else 0.0
        fnr_val = fn / n_pos if n_pos > 0 else 0.0

        metrics = VerificationMetrics(
            threshold=frozen_threshold,
            roc_auc=roc_auc,
            accuracy=float(accuracy_score(labels_arr, predictions)),
            balanced_accuracy=float(balanced_accuracy_score(labels_arr, predictions)),
            precision=float(precision_score(labels_arr, predictions, zero_division=0)),
            recall=float(recall_score(labels_arr, predictions, zero_division=0)),
            f1_score=float(f1_score(labels_arr, predictions, zero_division=0)),
            tpr=float(tpr_val),
            fpr=float(fpr_val),
            tnr=float(tnr_val),
            fnr=float(fnr_val),
            tp=tp,
            tn=tn,
            fp=fp,
            fn=fn,
            confusion_matrix=cm,
            n_positive_pairs=n_pos,
            n_negative_pairs=n_neg,
        )

        effective_triplets = n_triplets if n_triplets is not None else min(n_pos, n_neg)

        self._log(
            f"[VerificationEvaluator] {split_name} | threshold={frozen_threshold:.4f} | "
            f"acc={metrics.accuracy:.4f} | bal_acc={metrics.balanced_accuracy:.4f} | "
            f"f1={metrics.f1_score:.4f} | auc={metrics.roc_auc:.4f} | "
            f"TPR={metrics.tpr:.4f} | FPR={metrics.fpr:.4f}"
        )

        return VerificationReport(
            split_name=split_name,
            threshold=frozen_threshold,
            calibration_source=calibration_source,
            calibration_method=self.CALIBRATION_METHOD,
            threshold_policy=self.THRESHOLD_POLICY,
            similarity_metric=self.similarity_metric,
            n_authors=n_authors,
            n_triplets=effective_triplets,
            metrics=metrics,
            curves=curves,
            labels=labels_arr,
            similarities=sims_arr,
            predictions=predictions,
        )

    def evaluate(
        self,
        report: TripletReport,
        threshold: float,
        split_name: str = "Evaluation",
        calibration_source: str = "Seen Validation",
    ) -> VerificationReport:
        """Evaluate binary verification from a TripletReport using a frozen threshold."""
        data = self.extract_data(report)
        return self.evaluate_from_arrays(
            labels=data.labels,
            similarities=data.similarities,
            threshold=threshold,
            split_name=split_name,
            calibration_source=calibration_source,
            n_authors=data.n_authors,
            n_triplets=data.n_triplets,
        )

    @staticmethod
    def build_comparison_table(reports: list[VerificationReport]) -> pd.DataFrame:
        """
        Build a comparative pandas DataFrame across Seen Validation, Seen Test,
        and Unseen Test verification reports.
        """
        if not reports:
            raise ValueError("reports list cannot be empty.")

        rows = [
            "Threshold",
            "Number of authors",
            "Number of triplets",
            "Number of positive pairs",
            "Number of negative pairs",
            "Number of pairs",
            "Accuracy",
            "Balanced accuracy",
            "Precision",
            "Recall",
            "F1-score",
            "ROC-AUC",
            "TPR",
            "FPR",
            "TNR",
            "FNR",
            "TP",
            "TN",
            "FP",
            "FN",
        ]

        data: dict[str, list[float | int | None]] = {}
        for report in reports:
            m = report.metrics
            data[report.split_name] = [
                m.threshold,
                report.n_authors,
                report.n_triplets,
                m.n_positive_pairs,
                m.n_negative_pairs,
                m.n_pairs,
                m.accuracy,
                m.balanced_accuracy,
                m.precision,
                m.recall,
                m.f1_score,
                m.roc_auc,
                m.tpr,
                m.fpr,
                m.tnr,
                m.fnr,
                m.tp,
                m.tn,
                m.fp,
                m.fn,
            ]

        df = pd.DataFrame(data, index=rows)
        df.index.name = "Metric"
        return df
