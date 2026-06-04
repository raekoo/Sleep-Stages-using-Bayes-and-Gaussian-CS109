"""
train_classifier.py
--------------------
Trains a Gaussian Naive Bayes sleep-stage classifier on features extracted
from the Sleep-EDF Cassette dataset and produces:
  - results/metrics.txt       — classification report + CV accuracy
  - figures/confusion_matrix.png
  - figures/f1_scores.png
  - figures/feature_distributions.png
  - figures/decision_regions.png (2-D delta vs EMG slice)

Usage:
    python train_classifier.py --features features.csv

If --features is not provided, the script will look for 'features.csv' in the
current directory. Run extract_features.py first to generate it.
"""

import argparse
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

STAGE_ORDER  = ["Wake", "N1", "N2", "N3", "REM"]
STAGE_COLORS = {
    "Wake": "#E74C3C",
    "N1":   "#3498DB",
    "N2":   "#9B59B6",
    "N3":   "#27AE60",
    "REM":  "#E67E22",
}
FEATURE_NAMES = ["delta", "theta", "alpha", "beta", "emg_rms", "eog_var"]
FEATURE_LABELS = {
    "delta":   "Log δ power (0.5–4 Hz)",
    "theta":   "Log θ power (4–8 Hz)",
    "alpha":   "Log α power (8–13 Hz)",
    "beta":    "Log β power (13–30 Hz)",
    "emg_rms": "EMG RMS (µV)",
    "eog_var": "EOG variance (µV²)",
}

Path("figures").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)


# ─── Helpers ────────────────────────────────────────────────────────────────

def load_data(csv_path: str):
    df = pd.read_csv(csv_path)
    # Keep only known stages
    df = df[df["stage"].isin(STAGE_ORDER)].reset_index(drop=True)
    X = df[FEATURE_NAMES].values
    y = df["stage"].values
    return X, y, df


def plot_feature_distributions(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for ax, feat in zip(axes, FEATURE_NAMES):
        for stage in STAGE_ORDER:
            sub = df[df["stage"] == stage][feat]
            ax.hist(sub, bins=40, alpha=0.55, label=stage,
                    color=STAGE_COLORS[stage], density=True)
        ax.set_title(FEATURE_LABELS[feat], fontsize=11)
        ax.set_xlabel("Value")
        ax.set_ylabel("Density")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Feature Distributions by Sleep Stage\n(Subject SC4001, Sleep-EDF Cassette)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig("figures/feature_distributions.png", dpi=150)
    plt.close()
    print("Saved figures/feature_distributions.png")


def plot_confusion_matrix(y_true, y_pred):
    stages_present = [s for s in STAGE_ORDER if s in y_true]
    cm = confusion_matrix(y_true, y_pred, labels=stages_present, normalize="true")
    fig, ax = plt.subplots(figsize=(7, 5.5))
    disp = ConfusionMatrixDisplay(cm, display_labels=stages_present)
    disp.plot(ax=ax, colorbar=True, cmap="Blues", values_format=".2f")
    ax.set_title("Confusion Matrix (row-normalised)\nGaussian Naive Bayes — Sleep-EDF SC4001",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig("figures/confusion_matrix.png", dpi=150)
    plt.close()
    print("Saved figures/confusion_matrix.png")


def plot_f1_scores(report_dict: dict, overall_acc: float):
    stages = [s for s in STAGE_ORDER if s in report_dict and s != "accuracy"]
    f1s = [report_dict[s]["f1-score"] for s in stages]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(stages, f1s, color=[STAGE_COLORS[s] for s in stages], width=0.55, zorder=3)
    for bar, val in zip(bars, f1s):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10)
    ax.axhline(overall_acc, linestyle="--", color="black", linewidth=1.2,
               label=f"Overall acc = {overall_acc:.3f}")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("F1 Score")
    ax.set_title("Per-class F1 Scores — Naive Bayes Classifier\n(Sleep-EDF Cassette, Subject SC4001)",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3, zorder=0)
    fig.tight_layout()
    fig.savefig("figures/f1_scores.png", dpi=150)
    plt.close()
    print("Saved figures/f1_scores.png")


def plot_decision_regions(gnb: GaussianNB, df: pd.DataFrame):
    """2-D MAP decision map: delta power vs EMG RMS (most discriminative pair)."""
    d_min, d_max = df["delta"].min() - 0.5, df["delta"].max() + 0.5
    e_min, e_max = df["emg_rms"].min() - 0.5, df["emg_rms"].max() + 0.5

    dd, ee = np.meshgrid(np.linspace(d_min, d_max, 300),
                         np.linspace(e_min, e_max, 300))

    # Build a feature matrix: fix other features at their global mean
    means = df[FEATURE_NAMES].mean()
    grid_feats = np.tile(means.values, (dd.size, 1))
    grid_feats[:, FEATURE_NAMES.index("delta")]   = dd.ravel()
    grid_feats[:, FEATURE_NAMES.index("emg_rms")] = ee.ravel()

    preds = gnb.predict(grid_feats)
    # Map predictions to int for plotting
    label_to_int = {s: i for i, s in enumerate(STAGE_ORDER)}
    z = np.array([label_to_int.get(p, -1) for p in preds]).reshape(dd.shape)

    fig, ax = plt.subplots(figsize=(8, 6))
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap([STAGE_COLORS[s] for s in STAGE_ORDER])
    ax.contourf(dd, ee, z, levels=np.arange(-0.5, len(STAGE_ORDER)),
                cmap=cmap, alpha=0.35)

    # Overlay stage centroids
    for stage in STAGE_ORDER:
        sub = df[df["stage"] == stage]
        if sub.empty:
            continue
        ax.scatter(sub["delta"].mean(), sub["emg_rms"].mean(),
                   color=STAGE_COLORS[stage], edgecolors="black",
                   s=120, zorder=5, label=stage, marker="o")
        ax.annotate(stage,
                    (sub["delta"].mean(), sub["emg_rms"].mean()),
                    textcoords="offset points", xytext=(6, 4), fontsize=9, fontweight="bold")

    ax.set_xlabel("Log δ power (EEG 0.5–4 Hz)", fontsize=11)
    ax.set_ylabel("EMG RMS (µV)", fontsize=11)
    ax.set_title("MAP Decision Regions (δ power vs EMG, other features fixed at mean)\n"
                 "Dots = stage centroids", fontsize=11, fontweight="bold")
    # Legend patches
    from matplotlib.patches import Patch
    legend_elems = [Patch(facecolor=STAGE_COLORS[s], label=s) for s in STAGE_ORDER]
    ax.legend(handles=legend_elems, loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig("figures/decision_regions.png", dpi=150)
    plt.close()
    print("Saved figures/decision_regions.png")


# ─── Main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="features.csv", help="CSV from extract_features.py")
    args = parser.parse_args()

    print(f"\n=== Loading features from {args.features} ===")
    X, y, df = load_data(args.features)
    from collections import Counter
    print("Stage counts:", dict(Counter(y)))

    # ── Cross-validation ─────────────────────────────────────────────────────
    print("\n=== 5-fold Stratified Cross-Validation ===")
    gnb = GaussianNB()
    cv  = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(gnb, X, y, cv=cv, scoring="accuracy")
    print(f"CV Accuracy: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    # CV predictions for unbiased confusion matrix
    y_cv_pred = cross_val_predict(gnb, X, y, cv=cv)

    # ── Fit on all data ───────────────────────────────────────────────────────
    gnb.fit(X, y)
    y_pred = gnb.predict(X)

    # ── Metrics ──────────────────────────────────────────────────────────────
    stages_present = [s for s in STAGE_ORDER if s in set(y)]
    report_str  = classification_report(y, y_pred, labels=stages_present, zero_division=0)
    report_dict = classification_report(y, y_pred, labels=stages_present,
                                        zero_division=0, output_dict=True)
    overall_acc = report_dict["accuracy"]

    print("\nClassification Report (train-set):")
    print(report_str)

    # Save metrics
    with open("results/metrics.txt", "w") as f:
        f.write(f"Dataset: Sleep-EDF Cassette (Subject SC4001)\n")
        f.write(f"Features: {FEATURE_NAMES}\n")
        f.write(f"Epochs: {len(y)}\n\n")
        f.write(f"5-fold CV Accuracy: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}\n\n")
        f.write("Classification Report:\n")
        f.write(report_str)

        f.write("\n\nLearned Gaussian Parameters:\n")
        for i, cls in enumerate(gnb.classes_):
            f.write(f"  {cls}: mean={gnb.theta_[i].round(3)}, var={gnb.var_[i].round(3)}\n")
    print("Saved results/metrics.txt")

    # ── Plots ─────────────────────────────────────────────────────────────────
    print("\n=== Generating figures ===")
    plot_feature_distributions(df)
    plot_confusion_matrix(y, y_cv_pred)      # use CV predictions
    plot_f1_scores(report_dict, overall_acc)
    plot_decision_regions(gnb, df)

    print("\nDone.")


if __name__ == "__main__":
    main()
