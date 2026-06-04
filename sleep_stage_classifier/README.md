# Sleep Stage Classifier — Gaussian Naive Bayes
**CS109 Probability Challenge · Stanford University · June 2026**

A Gaussian Naive Bayes sleep stage classifier using **heart rate and movement only**.

## Dataset
Sleep-EDF Cassette — Kaggle / PhysioNet (ODC-By License)
- Kaggle: https://www.kaggle.com/datasets/ompatel77/physiobank-database-sleep-edfx-cassette
- PhysioNet: https://www.physionet.org/content/sleep-edfx/1.0.0/sleep-cassette/

Subject SC4001 files needed:
- `SC4001E0-PSG.edf`
- `SC4001EC-Hypnogram.edf`

## Quick start
```bash
pip install mne numpy scipy matplotlib
python naive_bayes_sleep.py
```

## How it works
For each 30-second epoch:
```
P(stage | HR, movement) ∝ P(HR | stage) × P(movement | stage) × P(stage)
```
- Gaussian likelihoods from Shinar et al. (2006)
- Priors from the actual SC4001 hypnogram (75.4% Wake)
- MAP prediction: pick the stage with highest posterior

## Results (Subject SC4001, 2,650 epochs)
| Stage | F1   | N    |
|-------|------|------|
| Wake  | 0.97 | 1997 |
| N1    | 0.00 | 58   |
| N2    | 0.52 | 250  |
| N3    | 0.72 | 220  |
| REM   | 0.45 | 125  |
**Overall accuracy: 87.2%**

## References
- Kemp et al. (2000). PhysioNet Sleep-EDF. IEEE Trans. Biomed. Eng.
- Shinar et al. (2006). Autonomic changes during wake-sleep transition.
- Om M Patel (2024). Kaggle dataset upload.
