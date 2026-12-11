"""Standalone model evaluation module for CBSE Class 12 AI Practical Viva.

Generates/loads a local benchmark dataset of 1,000 eye-state feature vectors
(Open = 0 vs. Closed = 1), evaluates the EAR threshold classifier, computes
Confusion Matrix, Accuracy, Precision, Recall, F1-Score, and ROC-AUC, and
exports high-resolution (300 DPI) PNG plots for the CBSE Project File.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from sklearn.metrics import (
        accuracy_score as sk_accuracy_score,
        auc as sk_auc,
        confusion_matrix as sk_confusion_matrix,
        f1_score as sk_f1_score,
        precision_score as sk_precision_score,
        recall_score as sk_recall_score,
        roc_curve as sk_roc_curve,
    )
    SKLEARN_AVAILABLE = True
    SKLEARN_LOAD_ERROR = ""
except (ImportError, OSError) as exc:
    SKLEARN_AVAILABLE = False
    SKLEARN_LOAD_ERROR = str(exc)


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "eye_state_benchmark.csv"
DEFAULT_EXPORTS_DIR = PROJECT_ROOT / "exports"


@dataclass
class EvaluationResults:
    """Container for evaluation metrics, ROC curve arrays, and backend metadata."""

    dataset: pd.DataFrame
    ear_threshold: float
    mar_threshold: float
    use_combined_mar: bool
    confusion_matrix: np.ndarray  # [[TN, FP], [FN, TP]]
    tn: int
    fp: int
    fn: int
    tp: int
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    fpr: np.ndarray
    tpr: np.ndarray
    roc_auc: float
    operating_fpr: float
    operating_tpr: float
    metrics_backend: str


def generate_benchmark_dataset(
    output_path: Path | str = DEFAULT_DATASET_PATH,
    n_samples: int = 1000,
    seed: int = 42,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Generate or load a reproducible local benchmark dataset of eye-state vectors."""
    target = Path(output_path)
    if target.exists() and not overwrite:
        return pd.read_csv(target)

    target.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    n_open = n_samples // 2
    n_closed = n_samples - n_open

    # Class 0: Alert / Open Eyes
    open_left_ear = np.clip(rng.normal(0.302, 0.036, n_open), 0.16, 0.45)
    open_right_ear = np.clip(open_left_ear + rng.normal(0.0, 0.010, n_open), 0.15, 0.46)
    open_mean_ear = (open_left_ear + open_right_ear) / 2.0
    open_mar = np.clip(rng.normal(0.21, 0.08, n_open), 0.04, 0.64)

    # Class 1: Drowsy / Closed Eyes
    closed_left_ear = np.clip(rng.normal(0.162, 0.034, n_closed), 0.05, 0.29)
    closed_right_ear = np.clip(closed_left_ear + rng.normal(0.0, 0.010, n_closed), 0.05, 0.30)
    closed_mean_ear = (closed_left_ear + closed_right_ear) / 2.0
    closed_mar = np.clip(rng.normal(0.42, 0.17, n_closed), 0.06, 0.88)

    df = pd.DataFrame(
        {
            "left_ear": np.concatenate([open_left_ear, closed_left_ear]),
            "right_ear": np.concatenate([open_right_ear, closed_right_ear]),
            "mean_ear": np.concatenate([open_mean_ear, closed_mean_ear]),
            "mar": np.concatenate([open_mar, closed_mar]),
            "label": np.concatenate(
                [np.zeros(n_open, dtype=int), np.ones(n_closed, dtype=int)]
            ),
        }
    )
    df["eye_state"] = np.where(df["label"] == 1, "Closed (Drowsy)", "Open (Alert)")
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.to_csv(target, index=False)
    return df


def _compute_metrics_numpy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> Tuple[np.ndarray, float, float, float, float, np.ndarray, np.ndarray, float]:
    """Pure-NumPy fallback matching scikit-learn metric definitions."""
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    cm = np.array([[tn, fp], [fn, tp]], dtype=int)

    total = max(1, len(y_true))
    acc = (tp + tn) / total
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2.0 * prec * rec) / max(1e-12, prec + rec) if (prec + rec) > 0 else 0.0

    order = np.argsort(-y_score, kind="mergesort")
    y_true_sorted = y_true[order]
    y_score_sorted = y_score[order]

    distinct_indices = np.where(np.diff(y_score_sorted))[0]
    threshold_idxs = np.r_[distinct_indices, y_true_sorted.size - 1]
    tps = np.cumsum(y_true_sorted)[threshold_idxs]
    fps = (1 + threshold_idxs) - tps

    tps = np.r_[0, tps]
    fps = np.r_[0, fps]
    fpr = fps / max(1, fps[-1])
    tpr = tps / max(1, tps[-1])
    roc_auc = float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))
    return cm, acc, prec, rec, f1, fpr, tpr, roc_auc


def evaluate_classifier(
    ear_threshold: float = 0.23,
    mar_threshold: float = 0.60,
    use_combined_mar: bool = False,
    dataset_path: Path | str = DEFAULT_DATASET_PATH,
) -> EvaluationResults:
    """Evaluate the EAR (and optional MAR) threshold classifier on the benchmark."""
    df = generate_benchmark_dataset(output_path=dataset_path)
    y_true = df["label"].to_numpy(dtype=int)
    mean_ear = df["mean_ear"].to_numpy(dtype=float)
    mar = df["mar"].to_numpy(dtype=float)

    if use_combined_mar:
        y_pred = ((mean_ear < ear_threshold) | (mar > mar_threshold)).astype(int)
        # Combined continuous drowsiness score
        y_score = np.maximum(1.0 - mean_ear, (mar - mar_threshold) + (1.0 - ear_threshold))
    else:
        y_pred = (mean_ear < ear_threshold).astype(int)
        # Lower EAR => higher probability of Closed/Drowsy class
        y_score = 1.0 - mean_ear

    if SKLEARN_AVAILABLE:
        cm = sk_confusion_matrix(y_true, y_pred, labels=[0, 1])
        acc = float(sk_accuracy_score(y_true, y_pred))
        prec = float(sk_precision_score(y_true, y_pred, zero_division=0))
        rec = float(sk_recall_score(y_true, y_pred, zero_division=0))
        f1 = float(sk_f1_score(y_true, y_pred, zero_division=0))
        fpr, tpr, _ = sk_roc_curve(y_true, y_score)
        roc_auc = float(sk_auc(fpr, tpr))
        backend = "scikit-learn"
    else:
        cm, acc, prec, rec, f1, fpr, tpr, roc_auc = _compute_metrics_numpy(
            y_true, y_pred, y_score
        )
        backend = "numpy-fallback"

    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    operating_fpr = fp / max(1, fp + tn)
    operating_tpr = tp / max(1, tp + fn)

    return EvaluationResults(
        dataset=df,
        ear_threshold=ear_threshold,
        mar_threshold=mar_threshold,
        use_combined_mar=use_combined_mar,
        confusion_matrix=cm,
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        accuracy=acc,
        precision=prec,
        recall=rec,
        f1_score=f1,
        fpr=fpr,
        tpr=tpr,
        roc_auc=roc_auc,
        operating_fpr=operating_fpr,
        operating_tpr=operating_tpr,
        metrics_backend=backend,
    )


def plot_confusion_matrix_figure(results: EvaluationResults) -> plt.Figure:
    """Create a publication-ready Confusion Matrix heatmap Figure."""
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=150)
    cm = results.confusion_matrix
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    classes = ["Open / Alert (0)", "Closed / Drowsy (1)"]
    quadrant_labels = [["TN", "FP"], ["FN", "TP"]]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=classes,
        yticklabels=classes,
        ylabel="Actual Eye State",
        xlabel="Predicted Eye State",
        title=f"Confusion Matrix (EAR Threshold = {results.ear_threshold:.2f})",
    )
    plt.setp(ax.get_xticklabels(), rotation=12, ha="center")

    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > thresh else "#0f172a"
            ax.text(
                j,
                i,
                f"{quadrant_labels[i][j]}\n{cm[i, j]}",
                ha="center",
                va="center",
                color=color,
                fontsize=13,
                fontweight="bold",
            )

    fig.tight_layout()
    return fig


def plot_roc_curve_figure(results: EvaluationResults) -> plt.Figure:
    """Create a publication-ready ROC Curve Figure with AUC and operating point."""
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=150)
    ax.plot(
        results.fpr,
        results.tpr,
        color="#2563eb",
        lw=2.5,
        label=f"EAR Classifier (AUC = {results.roc_auc:.4f})",
    )
    ax.plot([0, 1], [0, 1], color="#94a3b8", lw=1.5, linestyle="--", label="Random Baseline (AUC = 0.50)")
    ax.scatter(
        [results.operating_fpr],
        [results.operating_tpr],
        color="#dc2626",
        s=75,
        zorder=5,
        label=f"Threshold {results.ear_threshold:.2f} (TPR={results.operating_tpr:.2f}, FPR={results.operating_fpr:.2f})",
    )
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Recall / Sensitivity)")
    ax.set_title("Receiver Operating Characteristic (ROC) Curve")
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    return fig


def figure_to_png_bytes(fig: plt.Figure, dpi: int = 300) -> bytes:
    """Render a Matplotlib Figure to high-resolution PNG bytes."""
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


def export_evaluation_plots(
    results: EvaluationResults,
    output_dir: Path | str = DEFAULT_EXPORTS_DIR,
    dpi: int = 300,
) -> Dict[str, Path]:
    """Save high-resolution Confusion Matrix and ROC Curve PNGs to disk."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    cm_fig = plot_confusion_matrix_figure(results)
    roc_fig = plot_roc_curve_figure(results)

    cm_path = target_dir / "confusion_matrix.png"
    roc_path = target_dir / "roc_curve.png"

    cm_fig.savefig(cm_path, format="png", dpi=dpi, bbox_inches="tight")
    roc_fig.savefig(roc_path, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(cm_fig)
    plt.close(roc_fig)

    return {"confusion_matrix": cm_path, "roc_curve": roc_path}


if __name__ == "__main__":
    res = evaluate_classifier(ear_threshold=0.23, mar_threshold=0.60)
    exported = export_evaluation_plots(res)
    print(f"Metrics Backend : {res.metrics_backend}")
    if not SKLEARN_AVAILABLE:
        print(f"scikit-learn note: {SKLEARN_LOAD_ERROR}")
    print(f"Dataset Samples : {len(res.dataset)}")
    print(f"Confusion Matrix: TN={res.tn}, FP={res.fp}, FN={res.fn}, TP={res.tp}")
    print(f"Accuracy        : {res.accuracy:.4f}")
    print(f"Precision       : {res.precision:.4f}")
    print(f"Recall          : {res.recall:.4f}")
    print(f"F1-Score        : {res.f1_score:.4f}")
    print(f"ROC-AUC         : {res.roc_auc:.4f}")
    print(f"Exported PNGs   : {exported['confusion_matrix']}, {exported['roc_curve']}")
