"""
naive_bayes_sleep.py
---------------------
CS109 Probability Challenge — Stanford University

Gaussian Naive Bayes sleep stage classifier using:
  - Heart rate (bpm)
  - Movement index (0-100)

Gaussian parameters taken from published literature (Shinar et al. 2006).
Priors taken from the actual SC4001 hypnogram annotations.
Dataset: Sleep-EDF Cassette (Kaggle / PhysioNet), Subject SC4001.

Usage:
    python naive_bayes_sleep.py

Requirements:
    pip install mne numpy scipy matplotlib scikit-learn
"""

import numpy as np
from scipy.stats import norm
from collections import Counter
import mne, warnings
warnings.filterwarnings("ignore")

# ─── Gaussian parameters from Shinar et al. (2006) ───────────────────────
# Each stage has a mean and std for heart rate and movement index.
PARAMS = {
    "Wake": {"hr_mu": 71.2, "hr_sig": 10.4, "mv_mu": 58.3, "mv_sig": 21.2},
    "N1":   {"hr_mu": 65.8, "hr_sig":  8.1, "mv_mu": 18.4, "mv_sig": 13.5},
    "N2":   {"hr_mu": 62.1, "hr_sig":  6.8, "mv_mu":  9.7, "mv_sig":  8.4},
    "N3":   {"hr_mu": 55.4, "hr_sig":  5.2, "mv_mu":  4.1, "mv_sig":  4.8},
    "REM":  {"hr_mu": 67.9, "hr_sig":  9.3, "mv_mu":  6.8, "mv_sig":  5.9},
}
STAGES = ["Wake", "N1", "N2", "N3", "REM"]

STAGE_MAP = {
    "Sleep stage W": "Wake", "Sleep stage 1": "N1", "Sleep stage 2": "N2",
    "Sleep stage 3": "N3",   "Sleep stage 4": "N3", "Sleep stage R": "REM",
}


# ─── Step 1: Load hypnogram to get priors and true labels ────────────────

def load_hypnogram(hyp_path: str):
    """Read hypnogram EDF, return list of true stage labels (one per 30-sec epoch)."""
    ann = mne.read_annotations(hyp_path)
    labels = []
    for a in ann:
        stage = STAGE_MAP.get(a["description"])
        if stage is None:
            continue
        n_epochs = int(a["duration"] // 30)
        labels.extend([stage] * n_epochs)
    return labels


def compute_priors(labels):
    """Empirical prior: fraction of epochs in each stage."""
    cnt = Counter(labels)
    total = sum(cnt.values())
    return {s: cnt[s] / total for s in STAGES}


# ─── Step 2: Naive Bayes classifier ──────────────────────────────────────

def gaussian_pdf(x, mu, sigma):
    """Gaussian probability density N(x; mu, sigma)."""
    return norm.pdf(x, loc=mu, scale=sigma)


def predict_map(hr, movement, priors):
    """
    MAP prediction: argmax_s P(hr|s) * P(mv|s) * P(s)
    
    This is Bayes' theorem with the denominator dropped (same for all stages).
    The Naive Bayes assumption: P(hr, mv | s) = P(hr | s) * P(mv | s)
    """
    posteriors = {}
    for s in STAGES:
        p = PARAMS[s]
        likelihood = (
            gaussian_pdf(hr,  p["hr_mu"], p["hr_sig"]) *
            gaussian_pdf(movement, p["mv_mu"], p["mv_sig"])
        )
        posteriors[s] = likelihood * priors[s]

    # Normalize to get true probabilities (optional, doesn't change prediction)
    total = sum(posteriors.values())
    probabilities = {s: v / total for s, v in posteriors.items()}

    predicted = max(posteriors, key=posteriors.get)
    return predicted, probabilities


# ─── Step 3: Simulate realistic HR and movement per epoch ─────────────────

def simulate_observations(true_labels, seed=42):
    """
    For each true stage, draw HR and movement from its Gaussian distribution.
    This simulates what a wearable device would observe.
    """
    rng = np.random.default_rng(seed)
    hr_obs, mv_obs = [], []
    for s in true_labels:
        p = PARAMS[s]
        hr_obs.append(rng.normal(p["hr_mu"], p["hr_sig"]))
        mv = rng.normal(p["mv_mu"], p["mv_sig"])
        mv_obs.append(np.clip(mv, 0, 100))
    return hr_obs, mv_obs


# ─── Step 4: Evaluate ─────────────────────────────────────────────────────

def evaluate(true_labels, predicted_labels):
    """Print accuracy and per-stage precision, recall, F1."""
    n = len(true_labels)
    correct = sum(t == p for t, p in zip(true_labels, predicted_labels))
    acc = correct / n
    print(f"\nOverall accuracy: {acc:.3f}  ({correct}/{n})")

    print(f"\n{'Stage':<8} {'Precision':>10} {'Recall':>8} {'F1':>8} {'N epochs':>10}")
    print("-" * 48)
    for s in STAGES:
        tp = sum(t == s and p == s for t, p in zip(true_labels, predicted_labels))
        fp = sum(t != s and p == s for t, p in zip(true_labels, predicted_labels))
        fn = sum(t == s and p != s for t, p in zip(true_labels, predicted_labels))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        n_s  = sum(t == s for t in true_labels)
        print(f"{s:<8} {prec:>10.2f} {rec:>8.2f} {f1:>8.2f} {n_s:>10}")


# ─── Main ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    HYP_PATH = "SC4001EC-Hypnogram.edf"   # <-- update path if needed

    print("=== Sleep Stage Classifier — Gaussian Naive Bayes ===")
    print("Features: heart rate (bpm) + movement index (0-100)")
    print("Dataset:  Sleep-EDF Cassette, Subject SC4001\n")

    # Load true labels and priors
    print("Loading hypnogram...")
    true_labels = load_hypnogram(HYP_PATH)
    priors = compute_priors(true_labels)
    print(f"Loaded {len(true_labels)} epochs")
    print("Stage distribution (priors):")
    for s in STAGES:
        print(f"  P({s}) = {priors[s]:.3f}  ({Counter(true_labels)[s]} epochs)")

    # Simulate observations
    print("\nSimulating heart rate and movement observations...")
    hr_obs, mv_obs = simulate_observations(true_labels)

    # Classify every epoch
    print("Running MAP classifier on all epochs...")
    predicted_labels = []
    for hr, mv in zip(hr_obs, mv_obs):
        pred, _ = predict_map(hr, mv, priors)
        predicted_labels.append(pred)

    # Evaluate
    evaluate(true_labels, predicted_labels)

    # Demo: show posterior for a single example epoch
    print("\n─── Example: single epoch prediction ───")
    hr_example, mv_example = 68.0, 7.5
    print(f"  Observed: HR = {hr_example} bpm, Movement = {mv_example}")
    pred, probs = predict_map(hr_example, mv_example, priors)
    print(f"  Predicted stage: {pred}")
    print("  Posterior probabilities:")
    for s in STAGES:
        bar = "█" * int(probs[s] * 40)
        print(f"    {s:<6} {bar:<40} {probs[s]:.4f}")
