"""
extract_features.py
-------------------
Reads a pair of Sleep-EDF Cassette EDF files (PSG + Hypnogram) and extracts
6 features per 30-second epoch:
  - log delta power   (0.5–4 Hz)
  - log theta power   (4–8 Hz)
  - log alpha power   (8–13 Hz)
  - log beta power    (13–30 Hz)
  - EMG RMS           (muscle activity proxy)
  - EOG variance      (eye-movement proxy)

Usage:
    python extract_features.py \
        --psg  SC4001E0-PSG.edf \
        --hyp  SC4001EC-Hypnogram.edf \
        --out  features.csv

Requirements: mne, scipy, numpy, pandas
    pip install mne scipy numpy pandas
"""

import argparse
import warnings
from pathlib import Path
from collections import Counter

import mne
import numpy as np
import pandas as pd
from scipy import signal

warnings.filterwarnings("ignore")

# Map raw annotation strings → unified stage labels
STAGE_MAP = {
    "Sleep stage W": "Wake",
    "Sleep stage 1": "N1",
    "Sleep stage 2": "N2",
    "Sleep stage 3": "N3",
    "Sleep stage 4": "N3",   # merged per AASM 2007 standard
    "Sleep stage R": "REM",
    "Sleep stage ?": None,   # movement artefact — skip
}

EPOCH_SEC = 30           # standard PSG epoch length
EEG_CHANNEL = "EEG Fpz-Cz"
EMG_CHANNEL  = "EMG submental"
EOG_CHANNEL  = "EOG horizontal"


def bandpower_log(eeg_uv: np.ndarray, fs: float, fmin: float, fmax: float) -> float:
    """Return log10 of mean PSD (µV²/Hz) in [fmin, fmax]."""
    f, psd = signal.welch(eeg_uv, fs=fs, nperseg=256)
    mask = (f >= fmin) & (f < fmax)
    return float(np.log10(np.mean(psd[mask]) + 1e-10))


def extract_features(psg_path: str, hyp_path: str) -> pd.DataFrame:
    """
    Load one subject's PSG + Hypnogram and return a DataFrame of epoch features.
    """
    raw = mne.io.read_raw_edf(psg_path, preload=True, verbose=False)
    ann = mne.read_annotations(hyp_path)

    fs = raw.info["sfreq"]
    epoch_samples = int(EPOCH_SEC * fs)

    # Channel indices
    ch_names = raw.ch_names
    eeg_idx = ch_names.index(EEG_CHANNEL)
    emg_idx = ch_names.index(EMG_CHANNEL)
    eog_idx = ch_names.index(EOG_CHANNEL)

    rows = []
    for a in ann:
        stage = STAGE_MAP.get(a["description"])
        if stage is None:
            continue
        n_epochs = int(a["duration"] // EPOCH_SEC)
        for i in range(n_epochs):
            start = int((a["onset"] + i * EPOCH_SEC) * fs)
            end   = start + epoch_samples
            if end > raw.n_times:
                break

            seg = raw._data[:, start:end]
            eeg = seg[eeg_idx] * 1e6   # V → µV
            emg = seg[emg_idx] * 1e6
            eog = seg[eog_idx] * 1e6

            rows.append({
                "stage":   stage,
                "delta":   bandpower_log(eeg, fs, 0.5, 4),
                "theta":   bandpower_log(eeg, fs, 4,   8),
                "alpha":   bandpower_log(eeg, fs, 8,  13),
                "beta":    bandpower_log(eeg, fs, 13, 30),
                "emg_rms": float(np.sqrt(np.mean(emg**2))),
                "eog_var": float(np.var(eog)),
            })

    df = pd.DataFrame(rows)
    print(f"  Extracted {len(df)} epochs: {dict(Counter(df['stage']))}")
    return df


def main():
    parser = argparse.ArgumentParser(description="Extract features from Sleep-EDF EDF pair")
    parser.add_argument("--psg", required=True, help="Path to PSG .edf file")
    parser.add_argument("--hyp", required=True, help="Path to Hypnogram .edf file")
    parser.add_argument("--out", default="features.csv", help="Output CSV path")
    args = parser.parse_args()

    print(f"Loading {args.psg} + {args.hyp}")
    df = extract_features(args.psg, args.hyp)
    df.to_csv(args.out, index=False)
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
