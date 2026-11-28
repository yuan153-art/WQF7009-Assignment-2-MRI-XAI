# WQF7009 Assignment 2 — XAI on MRI Data

Source code and experiment outputs for the accompanying report: explainability of a
four-class brain MRI classifier (VGG16, transfer learning) with LRP and Grad-CAM.
The classifier reaches 77.2 percent accuracy on the 394-image test set; the report
measures how far the two explanation methods can be trusted, using cross-method
agreement against a shift baseline and a deletion test against random-pixel controls.

## Environment

- Python 3.9.6, macOS arm64 (MPS backend)
- torch==2.8.0, torchvision==0.23.0, captum==0.8.0 (pinned in requirements.txt)
- numpy, pandas, scipy, scikit-learn, matplotlib, pillow

## Dataset (not committed)

The dataset is third-party data and is git-ignored. Download it and place it as:

```
data/brain_mri/training/{glioma_tumor, meningioma_tumor, no_tumor, pituitary_tumor}/   2870 images
data/brain_mri/testing/{glioma_tumor, meningioma_tumor, no_tumor, pituitary_tumor}/     394 images
```

Source: [SartajBhuvaji/Brain-Tumor-Classification-DataSet](https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet),
commit `3ea9f4e`. `duplicate_audit.py` verifies the folder layout and counts by MD5.

## Model checkpoint

`outputs/vgg16_brainmri_best.pth` is git-ignored (about 512 MB). Either train it
yourself or place a checkpoint at that path before running the analysis steps:

```
bash run_all.sh --train          # trains from scratch, then runs the full pipeline
```

Training is 6 epochs with the 13 convolutional layers frozen; it is not fully
reproducible on MPS, so the committed metrics may differ in the last decimal.

## Reproduce

```
bash run_all.sh                        # full pipeline: audit, explain, agree, delete, verify
bash run_all.sh --fast                 # skips the two long full-set runs
PY=/path/to/.venv/bin/python bash run_all.sh   # explicit interpreter
```

The script picks a python with torch/torchvision/captum, checks `data/brain_mri/`
and the checkpoint first, then runs the steps in order and finishes with
`verify_outputs.py`. `bash run_all.sh --help` prints the header.

## Scripts

| Script | Purpose | Report section |
|---|---|---|
| `env_check.py` | environment snapshot (env.json) | 4.1 |
| `check_loader.py` | dataset loads through the report's transforms | 2.2 |
| `duplicate_audit.py` | byte-level duplicate audit: 166 groups, 88 cross-split images | 3.3 |
| `brightness_audit.py` | train/test acquisition mismatch (grey levels, resolution) | 3.3 |
| `train_brainmri.py` | VGG16 transfer learning, 6 epochs, frozen convolutions | 4.1 |
| `lrp_rules_check.py` | LRP rule attachment and conservation check | 4.2 |
| `explain_brainmri.py` | LRP (γ = 0.25, alpha-1-beta-0 head) and Grad-CAM (features[29]) over all test images | 4.2–4.3 |
| `render_case_figs.py` | three-panel case figures (Figure 4, Figure 5) | 4.5 |
| `agreement_testset.py` | Jaccard/Pearson agreement vs shift baseline, full test set | 4.4, 6.2 |
| `case_metrics.py` | per-case percentiles and coordinates for the two case sheets | 4.5 |
| `cam_target_check.py` | Grad-CAM channel selection check | 4.3 |
| `perturbation_testset.py` | deletion test: blurred/grey fill vs random-pixel control | 6.2 |
| `eval_clean_test.py` | accuracy on the deduplicated test set | 3.3 |
| `render_fig1/2/3/6.py` | report figures | 2.1, 2.2, 4.4 |
| `verify_outputs.py` | consistency checks over outputs/ | Appendix A |

## Outputs

`outputs/` holds every file cited in the report (Appendix A): `metrics.json`,
`explain_metrics.json`, `agreement_testset.json`, `case_metrics.json`,
`perturbation_testset.json`, `leakage_analysis.json`, `duplicate_audit.json`,
`brightness_audit.json`, `cam_target_check.json`, `env.json`, `lrp_rules.json`,
`case_A.png`, `case_B.png`, `fig1_download.png`, `fig2_structure.png`,
`fig3_confusion.png`, `fig6_iou_ecdf.png`, and the signed attribution arrays
`attr_case_A.npz`, `attr_case_B.npz`.

`agreement_testset_eps.json`, `case_A_eps.png` and `case_B_eps.png` are a full-set
agreement run with the plain ε-rule (mean overlap 0.064, the same near-baseline
picture as the γ rule), cited in report Section 6.1.
