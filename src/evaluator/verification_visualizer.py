from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from .verification_evaluator import VerificationReport


class VerificationVisualizer:
    """Visualizations for Author Verification ROC calibration and evaluation."""

    @staticmethod
    def plot_roc_comparison(
        reports: list[VerificationReport],
        figsize: tuple[int, int] = (9, 6),
    ) -> plt.Figure:
        """
        Plot ROC curves for Seen Validation, Seen Test, and Unseen Test on the
        same axes, marking each split's operating point at the frozen threshold.
        """
        fig, ax = plt.subplots(figsize=figsize)

        for report in reports:
            line = ax.plot(
                report.curves.fpr,
                report.curves.tpr,
                lw=2,
                label=(
                    f"{report.split_name} (AUC={report.metrics.roc_auc:.3f}, "
                    f"TPR={report.metrics.tpr:.3f}, FPR={report.metrics.fpr:.3f})"
                ),
            )[0]
            ax.scatter(
                [report.metrics.fpr],
                [report.metrics.tpr],
                color=line.get_color(),
                s=70,
                zorder=5,
                edgecolors="black",
                linewidths=0.8,
            )

        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random baseline")
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])
        ax.set_xlabel("False Positive Rate (FPR)")
        ax.set_ylabel("True Positive Rate (TPR)")
        threshold_val = reports[0].threshold if reports else float("nan")
        ax.set_title(
            f"Author Verification ROC Comparison "
            f"(Frozen threshold={threshold_val:.3f} calibrated on {reports[0].calibration_source})"
        )
        ax.legend(loc="lower right")
        ax.grid(alpha=0.25)
        plt.tight_layout()
        return fig

    @staticmethod
    def plot_similarity_distributions(
        reports: list[VerificationReport],
        bins: int = 40,
        figsize: tuple[int, int] | None = None,
    ) -> plt.Figure:
        """
        Plot normalized Anchor-Positive vs Anchor-Negative similarity histograms
        for each split using a shared horizontal axis and the frozen threshold.
        """
        n_reports = len(reports)
        fig_size = figsize or (6 * n_reports, 4.5)
        fig, axes = plt.subplots(1, n_reports, figsize=fig_size, sharex=True, sharey=True)
        if n_reports == 1:
            axes = [axes]

        all_sims = np.concatenate([r.similarities for r in reports])
        x_min = min(float(np.min(all_sims)), -1.0)
        x_max = max(float(np.max(all_sims)), 1.0)
        bin_edges = np.linspace(x_min, x_max, bins + 1)

        for ax, report in zip(axes, reports):
            pos_sims = report.similarities[report.labels == 1]
            neg_sims = report.similarities[report.labels == 0]

            ax.hist(
                pos_sims,
                bins=bin_edges,
                alpha=0.55,
                density=True,
                label="Anchor-Positive (Same author)",
            )
            ax.hist(
                neg_sims,
                bins=bin_edges,
                alpha=0.55,
                density=True,
                label="Anchor-Negative (Different authors)",
            )
            ax.axvline(
                report.threshold,
                color="black",
                linestyle="--",
                lw=1.8,
                label=f"Frozen threshold={report.threshold:.3f}",
            )
            ax.set_title(
                f"{report.split_name}\n"
                f"(AUC={report.metrics.roc_auc:.3f}, Acc={report.metrics.accuracy:.3f})"
            )
            ax.set_xlabel("Cosine similarity")
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)

        axes[0].set_ylabel("Density (normalized)")
        fig.suptitle(
            "Author Verification Similarity Distributions (Normalized)",
            fontsize=12,
        )
        plt.tight_layout()
        return fig

    @staticmethod
    def plot_binary_confusion_matrices(
        reports: list[VerificationReport],
        figsize: tuple[int, int] | None = None,
    ) -> plt.Figure:
        """
        Plot binary Author Verification confusion matrices (Different authors vs
        Same author) for each split.
        """
        n_reports = len(reports)
        fig_size = figsize or (5.5 * n_reports, 4.5)
        fig, axes = plt.subplots(1, n_reports, figsize=fig_size)
        if n_reports == 1:
            axes = [axes]

        class_labels = ["Different authors", "Same author"]

        for ax, report in zip(axes, reports):
            cm = report.metrics.confusion_matrix
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=class_labels,
                yticklabels=class_labels,
                ax=ax,
                cbar=False,
            )
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            ax.set_title(
                f"{report.split_name} (Binary Verification)\n"
                f"Acc={report.metrics.accuracy:.3f} | BalAcc={report.metrics.balanced_accuracy:.3f}"
            )

        fig.suptitle(
            f"Author Verification Binary Confusion Matrices "
            f"(Frozen threshold={reports[0].threshold:.3f})",
            fontsize=12,
        )
        plt.tight_layout()
        return fig
