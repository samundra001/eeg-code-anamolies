# EEG Re-analysis: Neural Signatures of Python Code Anomalies

Independent re-analysis of OpenNeuro ds004771 (Kuo & Prat, 2024).

## Dataset
OpenNeuro ds004771: https://openneuro.org/datasets/ds004771

## Main Findings
- Syntactic violations produced a LAN at frontal sites (300-500ms, p=0.0004, d=0.52)
- Semantic N400 absent in both expert and novice groups (p=0.50)
- LAN expertise-dependent: experts p=0.001 d=0.645, novices p=0.061
- Binary classification: 54.85% (chance=50%, p=0.001)
- Per-subject LAN amplitude predicts classification accuracy (r=−0.544)

## Setup
```bash
conda env create -f environment.yml
conda activate mne_stable
```

## Pipeline Order
```bash
python src/01_data_audit.py
python src/02_triplet_builder.py
python src/03_visual_and_label.py
python src/04_run_pipeline_batch.py
python src/09_averaged_erp_analysis.py
python src/13_binary_classification.py
python src/15_eegnet_advanced.py
```

## Citation
[your paper citation here]

## License
MIT