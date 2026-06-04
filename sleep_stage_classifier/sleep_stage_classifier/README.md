# Sleep Stage Classifier — Gaussian Naive Bayes

**CS109 Probability Challenge · Stanford University · June 2026**

A from-scratch Gaussian Naive Bayes classifier that predicts sleep stages from
EEG spectral features, EMG, and EOG signals. Tested on a real overnight
recording from the Sleep-EDF Cassette dataset (Subject SC4001).

---

## Project structure

```
sleep_stage_classifier/
├── extract_features.py   # Step 1: EDF → feature CSV
├── train_classifier.py   # Step 2: Train, evaluate, plot
├── predict_epoch.py      # Step 3: Predict on new epochs
├── requirements.txt
└── README.md
```

---

## Dataset

**Sleep-EDF Cassette** — available on Kaggle and PhysioNet:

| Source | Link |
|--------|------|
| Kaggle (Om M Patel) | [physiobank_database_sleep-edfx--cassette](https://www.kaggle.com/datasets/ompatel77/physiobank-database-sleep-edfx-cassette) |
| PhysioNet (official) | https://www.physionet.org/content/sleep-edfx/1.0.0/sleep-cassette/ |

Each subject contributes two files:
- `SC4001E0-PSG.edf` — polysomnography (EEG, EMG, EOG, respiration, temp)
- `SC4001EC-Hypnogram.edf` — expert sleep-stage annotations

> **License:** ODC Attribution License (ODC-By)

---

## Quick start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the data

Download any subject pair from the Kaggle dataset above. Example:
```
SC4001E0-PSG.edf
SC4001EC-Hypnogram.edf
```

### 3. Extract features

```bash
python extract_features.py \
    --psg SC4001E0-PSG.edf \
    --hyp SC4001EC-Hypnogram.edf \
    --out features.csv
```

### 4. Train and evaluate

```bash
python train_classifier.py --features features.csv
```

Outputs:
- `results/metrics.txt` — classification report and CV accuracy
- `figures/confusion_matrix.png`
- `figures/f1_scores.png`
- `figures/feature_distributions.png`
- `figures/decision_regions.png`

### 5. Predict on new epochs

```bash
# Demo mode (built-in examples)
python predict_epoch.py

# Single epoch
python predict_epoch.py \
    --delta 5.3 --theta 2.3 --alpha 0.7 \
    --beta -1.8 --emg 1.9 --eog 450

# Interactive mode
python predict_epoch.py --interactive
```

---

## Features

| Feature | Description | EEG band |
|---------|-------------|----------|
| `delta` | Log₁₀ delta power | 0.5–4 Hz |
| `theta` | Log₁₀ theta power | 4–8 Hz |
| `alpha` | Log₁₀ alpha power | 8–13 Hz |
| `beta`  | Log₁₀ beta power  | 13–30 Hz |
| `emg_rms` | Submental EMG RMS (µV) | — |
| `eog_var` | Horizontal EOG variance (µV²) | — |

---

## Results (Subject SC4001)

| Stage | Precision | Recall | F1 |
|-------|-----------|--------|----|
| Wake  | 0.99 | 0.96 | **0.97** |
| N1    | 0.31 | 0.48 | 0.38 |
| N2    | 0.79 | 0.85 | **0.82** |
| N3    | 0.90 | 0.90 | **0.90** |
| REM   | 0.87 | 0.94 | **0.90** |

**5-fold CV Accuracy: 93.1% ± 1.7%**

> Note: Subject SC4001 has a heavy Wake imbalance (75% of epochs). Results
> reflect single-subject performance; training on all 153 cassette subjects
> would yield more balanced evaluation.

---

## How it works — Bayes' theorem

For each 30-second epoch, the classifier computes:

```
P(stage | features) ∝ P(features | stage) × P(stage)
```

where:
- `P(stage)` = prior from empirical stage frequencies
- `P(features | stage)` = product of per-feature Gaussians (Naive Bayes)

The predicted stage is the one with the highest posterior (MAP estimate).

---

## References

1. Kemp et al. (2000). IEEE Trans. Biomed. Eng., 47(9), 1185–1194.
2. Goldberger et al. (2000). PhysioBank, PhysioToolkit, PhysioNet. Circulation 101(23).
3. Berry et al. (2012). AASM Manual for Scoring Sleep. AASM.
4. Om M Patel (2024). Sleep-EDF Cassette Dataset on Kaggle.

---

## Citation

If you use this code, please cite the PhysioNet Sleep-EDF database:

```
Goldberger AL et al. PhysioBank, PhysioToolkit, and PhysioNet:
Components of a New Research Resource for Complex Physiologic Signals.
Circulation 101(23):e215-e220, 2000.
```
