# Compound Dominance Readability

Reproducibility code and features for the paper:

> **Is Emotional Dominance Written on the Face? The Dominant/Complementary Ordering of Compound Expressions Does Not Transfer Across Identities**
> Hamit Soyel. Submitted to *IEEE Transactions on Affective Computing*.

## Summary

A compound facial expression carries an ordering: one emotion dominates and a
second complements it, so that *happily surprised* and *surprisedly happy* are
distinct classes in the [iCV-MEFED](https://doi.org/10.1109/ACCESS.2018.2831927)
dataset. We ask whether that ordering can be read from the face across people
never seen in training.

Casting dominance reading as a two-way task (one emotion pair at a time, the two
classes containing the *same* emotions and differing only in which one
dominates), we find:

- Across **ten representations** (action units, 3D geometry, GoogLeNet, an
  expression-pretrained ViT, and the DINOv2 foundation model; linear and RBF),
  mean **subject-independent accuracy is 50.3%** — chance.
- The **sample-mixed** protocol (subjects shared between train and test) reports
  up to **82.6%** on the identical task; the gap grows with model capacity
  (Spearman ρ = +0.94 between mixed accuracy and the leakage gap).
- A label-permutation test bounds the genuine cross-subject signal at **~1
  accuracy point**.
- Dominance is legible **within** a person (the group-average action-unit
  profile shifts correctly toward the dominant emotion, mean cosine +0.60) but
  this trace is too small to decode in **unseen** subjects.

**Conclusion:** most reported dominance readability on this dataset is
subject-identity leakage, not expression content.

## Contents

| File | Purpose |
|------|---------|
| `dominance_analysis.py` | Master script: 10-representation battery (subject-independent + sample-mixed), 21-pair breakdown, group-level action-unit signature, permutation null. Writes `results.json`. |
| `dominance_extra.py` | t-SNE embeddings, learning curve vs. #subjects, capacity-vs-leakage, 10×21 heatmap, bootstrap CIs. Writes `extra_results.json`. |
| `generate_figures.py` | Figures 2–4 and the per-pair/AU-signature panels. |
| `build_fig1.py` | Builds the real-image Figure 1 from iCV-MEFED originals (requires the dataset). |
| `results.json`, `extra_results.json` | Cached numeric outputs; every value in the paper traces to these. |
| `features/` | Pre-extracted features and metadata (see below). |

## Features

All features are computed once on the same aligned crops.

| File | Shape | Description |
|------|-------|-------------|
| `features/fer_combined_X.npy` | (22943, 803) | FER-ViT (768) ⊕ action units (35) |
| `features/aligned_combined_X.npy` | (22943, 1035) | GoogLeNet (1000) ⊕ action units (35) |
| `features/dino_X.npy` | (22943, 768) | DINOv2-base CLS embedding |
| `features/landmarks3d.npy` | (22943, 204) | 68 × 3 OpenFace landmarks |
| `features/*_fnames.npy`, `*_y.npy`, `*_subj.npy` | — | filenames, class labels, subject IDs |
| `features/training.csv`, `validation.csv` | — | OpenFace AU intensities (for the group-level signature) |

Labels are derived from filenames: image index → class `ceil(index/5)` (1–50).
Subjects `≤ 73` are the Training partition, `> 73` the Validation partition; the
subject-independent split trains on the 64 Training subjects and tests on the 28
Validation subjects.

## Reproduce

```bash
pip install -r requirements.txt
python dominance_analysis.py     # -> results.json  (battery, per-pair, AU signature, permutation)
python dominance_extra.py        # -> extra_results.json + t-SNE / learning-curve / heatmap figures
python generate_figures.py       # -> figures 2-4
```

`build_fig1.py` additionally needs the raw iCV-MEFED images and is only required
to regenerate Figure 1.

## Data

The iCV-MEFED dataset is the property of its creators (Guo et al., *IEEE Access*
2018) and must be obtained from them. This repository redistributes only
derived feature vectors, not the original images.

## Citation

```bibtex
@article{soyel2026dominance,
  title   = {Is Emotional Dominance Written on the Face? The Dominant/Complementary
             Ordering of Compound Expressions Does Not Transfer Across Identities},
  author  = {Soyel, Hamit},
  journal = {IEEE Transactions on Affective Computing (submitted)},
  year    = {2026}
}
```

## License

Code released under the MIT License (see `LICENSE`). Features are derived from
iCV-MEFED and are provided for research reproducibility only.
