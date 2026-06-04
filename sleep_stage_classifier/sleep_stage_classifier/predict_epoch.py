"""
predict_epoch.py
----------------
Interactive demo: given a heart rate and EMG value (and optionally all 6
features), predict the sleep stage using a trained Gaussian Naive Bayes model.

The model parameters are fitted from the SC4001 subject features. You can also
pass a custom features CSV to refit the model on your own data.

Usage:
    # Quick demo with default subject data:
    python predict_epoch.py

    # Custom features and interactive mode:
    python predict_epoch.py --features features.csv --interactive

    # Single epoch prediction:
    python predict_epoch.py --delta 3.5 --theta 1.8 --alpha 0.2 \
                            --beta -1.5 --emg 2.0 --eog 400
"""

import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB

warnings.filterwarnings("ignore")

STAGE_ORDER   = ["Wake", "N1", "N2", "N3", "REM"]
FEATURE_NAMES = ["delta", "theta", "alpha", "beta", "emg_rms", "eog_var"]

STAGE_DESCRIPTIONS = {
    "Wake":  "Awake — high muscle activity, active eye movements, broad-band EEG",
    "N1":    "Light Sleep N1 — transition stage, low-voltage mixed EEG, slow eye rolls",
    "N2":    "Light Sleep N2 — sleep spindles & K-complexes, reduced EMG",
    "N3":    "Deep Sleep N3 — high delta power, very low EMG and EOG",
    "REM":   "REM Sleep — high EOG (rapid eye movements), low EMG (atonia), theta EEG",
}


def fit_model(features_csv: str = "features.csv") -> GaussianNB:
    df = pd.read_csv(features_csv)
    df = df[df["stage"].isin(STAGE_ORDER)]
    X  = df[FEATURE_NAMES].values
    y  = df["stage"].values
    gnb = GaussianNB()
    gnb.fit(X, y)
    return gnb


def predict(gnb: GaussianNB, feat_vec: np.ndarray) -> dict:
    """
    Given a (6,) feature vector return the predicted stage and
    the posterior probability for each stage.
    """
    proba  = gnb.predict_proba(feat_vec.reshape(1, -1))[0]
    result = {cls: float(p) for cls, p in zip(gnb.classes_, proba)}
    predicted = max(result, key=result.get)
    return predicted, result


def pretty_print(predicted: str, posteriors: dict):
    print("\n" + "─" * 50)
    print(f"  Predicted stage: {predicted}")
    print(f"  {STAGE_DESCRIPTIONS[predicted]}")
    print("─" * 50)
    print("  Posterior probabilities:")
    for stage in STAGE_ORDER:
        p = posteriors.get(stage, 0.0)
        bar = "█" * int(p * 40)
        print(f"    {stage:6s}  {bar:<40s}  {p:.3f}")
    print("─" * 50)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features",    default="features.csv")
    parser.add_argument("--interactive", action="store_true",
                        help="Prompt for features interactively")
    parser.add_argument("--delta",  type=float, help="Log delta power")
    parser.add_argument("--theta",  type=float, help="Log theta power")
    parser.add_argument("--alpha",  type=float, help="Log alpha power")
    parser.add_argument("--beta",   type=float, help="Log beta power")
    parser.add_argument("--emg",    type=float, help="EMG RMS (µV)")
    parser.add_argument("--eog",    type=float, help="EOG variance (µV²)")
    args = parser.parse_args()

    print("Fitting model from:", args.features)
    gnb = fit_model(args.features)
    print(f"Model ready. Classes: {list(gnb.classes_)}")

    if args.interactive:
        print("\nEnter feature values (press Ctrl-C to quit):")
        while True:
            try:
                vals = []
                for name, label in [
                    ("delta",   "Log δ power (0.5-4 Hz)"),
                    ("theta",   "Log θ power (4-8 Hz)"),
                    ("alpha",   "Log α power (8-13 Hz)"),
                    ("beta",    "Log β power (13-30 Hz)"),
                    ("emg_rms", "EMG RMS (µV)"),
                    ("eog_var", "EOG variance (µV²)"),
                ]:
                    v = float(input(f"  {label}: "))
                    vals.append(v)
                predicted, posteriors = predict(gnb, np.array(vals))
                pretty_print(predicted, posteriors)
            except (KeyboardInterrupt, EOFError):
                print("\nGoodnight! 💤")
                break
    elif all(v is not None for v in [args.delta, args.theta, args.alpha,
                                     args.beta, args.emg, args.eog]):
        feat_vec = np.array([args.delta, args.theta, args.alpha,
                             args.beta, args.emg, args.eog])
        predicted, posteriors = predict(gnb, feat_vec)
        pretty_print(predicted, posteriors)
    else:
        # Demo: run on a few hard-coded examples
        examples = {
            "Typical Wake":     [4.5,  2.2,  0.5, -0.2, 3.4, 7000],
            "Typical N2":       [3.9,  1.8,  0.3, -1.5, 2.0,  300],
            "Typical N3":       [5.3,  2.3,  0.7, -1.8, 1.9,  450],
            "Typical REM":      [2.6,  1.4, -0.1, -1.9, 0.4, 1500],
            "Ambiguous N1":     [3.0,  1.6,  0.1, -1.5, 2.1,  850],
        }
        print("\n=== Demo predictions ===")
        for name, vals in examples.items():
            print(f"\n[{name}]")
            print(f"  Features: delta={vals[0]}, theta={vals[1]}, alpha={vals[2]}, "
                  f"beta={vals[3]}, emg={vals[4]}, eog={vals[5]}")
            predicted, posteriors = predict(gnb, np.array(vals))
            pretty_print(predicted, posteriors)


if __name__ == "__main__":
    main()
