# EEG Re-analysis: Neural Signatures of Python Code Anomalies

Independent re-analysis of OpenNeuro ds004771 (Kuo & Prat, 2024), testing
whether Python code violations produce brain responses that pattern like
natural-language syntax/semantics (N400/P600) or like domain-general
executive processing (frontal LAN-like response).

## Dataset

OpenNeuro ds004771: https://openneuro.org/datasets/ds004771

61 participants, 34-channel EEG (BioSemi, 256 Hz), reading 160 lines of
Python code per participant across four conditions (well-formed,
semantically implausible, syntactically invalid, doubly anomalous).
54 participants retained after trigger-integrity quality control (see
`01_data_audit.py`).

## Setup

```bash
conda env create -f environment.yml

```

Key dependencies: Python 3.10, MNE-Python 1.10.2, scikit-learn, PyTorch
(EEGNet only), NumPy, pandas, SciPy. See `environment.yml` for exact
pinned versions.

## Pipeline Order

```bash
# Stage 1 — data forensics
python src/data_processing/data_audit.py
python src/data_processing/triplet_builder.py
python src/data_processing/visual_and_label.py
python src/data_processing/run_pipeline_batch.py

# Stage 2 — ERP analysis
python src/erp_analysis/averaged_erp_analysis.py
python src/erp_analysis/expertise_analysis.py
python src/erp_analysis/pz_suppression_test.py
python src/erp_analysis/reference_audit_and_fix.py

# Stage 3 — topography (stricter artifact exclusion, n=44)
python src/erp_analysis/plot_topo.py
python src/erp_analysis/temporal_dynamics.py
python src/erp_analysis/cluster_permutation.py

# Stage 4 — classification
python src/classification/feature_extraction.py   # 10 ERP interval features, 6,454 trials
python src/classification/classify_loso.py                 # 3-class LOSO logistic regression
python src/classification/binary_classification.py         # binary LOSO (well-formed vs syntactic)
python src/classification/feature_comp.py     # top-5/7/10 feature comparison
python src/classification/classifier_comparison.py         # 5 classifiers, binary problem
python src/classification/eegnet.py               # EEGNet, raw 34-channel signal
python src/classification/eegnet_tunning.py      # EEGNet hyperparameter search (optional, expensive)
```



## Main Findings

**ERP analysis (n=54):**
- Syntactic violations produced a Left Anterior Negativity at frontal
  sites (300–500 ms; Δ=−1.76 µV, t(53)=−4.05, p=0.000166, d=−0.55)
- Semantic N400 absent (Δ=−0.05 µV, p=0.912)
- LAN is expertise-dependent: significant in experts (n=31, p=0.001,
  d=−0.65), borderline in novices (n=23, p=0.061, d=−0.41); cluster
  permutation test found no significant expert-vs-novice cluster
  (likely underpowered at current n, not evidence of no effect)
- Reversed P600: syntactic violations less positive than well-formed
  code (p=0.015); five explanations audited and ruled out
  (re-referencing, baseline contamination, epoching, units conversion,
  electrode dilution) — only the mastoid reference (absent from
  deposited data) remains unresolved
- Topography (n=44, stricter artifact exclusion) shows a
  centroparietal-to-frontal distribution rather than clean
  left-lateralization, more consistent with domain-general executive
  engagement than a classic left-lateralized LAN

**Single-trial classification (n=54, LOSO cross-validation):**

| Method | Accuracy | Above chance | p-value |
|---|---|---|---|
| 3-class LogReg (10 features) | 36.14% | +2.80pp (chance=33.33%) | ≤0.001 (1,000-shuffle permutation) |
| Binary LogReg (10 features) | 53.42% | +3.42pp (chance=50%) | ≤0.001 (1,000-shuffle permutation) |
| Binary Linear SVM | 53.66% | +3.66pp | not tested |
| Binary RBF SVM | 54.70% | +4.70pp | not tested |
| Binary Random Forest | 51.82% | +1.82pp | not tested |
| Binary Gradient Boosting | 53.40% | +3.40pp | not tested |
| EEGNet, tuned (raw 34-channel signal, n=44) | 53.62% | +3.62pp | p=6.49×10⁻⁵ (one-sided binomial) |

Classifiers converge within ~3pp of one another regardless of decision
boundary (linear vs. non-linear), suggesting the accuracy ceiling
reflects signal strength rather than classifier choice. EEGNet trained
on the raw signal did not outperform logistic regression on the 10
predefined interval features. EEGNet's hyperparameters were selected
via search on a held-out set of 10 subjects; the reported 53.62%
excludes those 10 subjects from the final evaluation to avoid
optimism bias. Including them raises accuracy to 54.34% (n=54,
p=1.80×10⁻⁷) — see `eegnet_tuning.py`.

## Known Limitations

- **Mastoid reference unresolved:** the original study's linked-mastoid
  (M1+M2) referencing scheme could not be reproduced, as those channels
  are absent from the deposited `.set` files. This is the primary
  unresolved explanation for the reversed P600 direction.
- **Sample composition differs from the original study:** 54 participants
  retained here via trigger-integrity QC, vs. 45 retained in the original
  report via amplitude-based artifact rejection. Effect sizes should not
  be compared directly across the two samples without this caveat.
- **No multiple-comparison correction** across the two predefined ERP
  time windows (LAN, P600) — both were predefined based on the original
  study, minimizing but not eliminating this concern.
- **EEGNet significance testing uses a different, weaker method**
  (one-sided binomial test on pooled predictions) than the linear
  classifiers (1,000-shuffle permutation test), because full permutation
  retraining of a deep network was not computationally feasible. Do not
  compare EEGNet's p-value directly in strength to the linear models' p-values.
- **EEGNet's `EXPERTISE_MAP`** is loaded at runtime from `participants.tsv`
  (see `13_eegnet_advanced.py`) — verify the printed Expert/Novice counts
  match 31/23 (or the appropriate subset) before trusting any
  expertise-stratified output from that script.


