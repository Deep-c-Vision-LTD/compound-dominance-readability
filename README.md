# Compound Dominance Readability

Reproducibility code and features for the paper:

> **Emotional Dominance Is Personal, Not Universal: One Labelled Example Lifts Reading from Chance to 90%**
> Hamit Soyel. Submitted to *IEEE Transactions on Biometrics, Behavior, and Identity Science*.

## Summary

A compound facial expression carries an ordering: one emotion dominates and a
second complements it, so that *happily surprised* and *surprisedly happy* are
distinct classes in the [iCV-MEFED](https://doi.org/10.1109/ACCESS.2018.2831927)
dataset built from the **same two emotions**. We cast dominance reading as a
*same-emotion two-way test* (one emotion pair at a time; the two classes differ
only in which emotion dominates, so above-chance accuracy under a
subject-independent split isolates the ordering from both content and identity).

- **The ordering does not transfer across strangers.** Across ten
  representations, the strongest reads dominance at **52.8%** across unseen
  subjects (95% CI [52.1, 53.6] over 92 subjects and twenty random
  subject-disjoint partitions), while the **sample-mixed** protocol reports up to
  **82.6%** on the identical task. Identity leakage inflates apparent readability
  **more than tenfold** (Spearman rho = +0.94 between mixed accuracy and the
  leakage gap).
- **But the ordering is personal, not absent.** A single labelled example per
  class from the target subject lifts accuracy from chance to **about 90%** (94%
  with action units), across every representation family and with a trained
  classifier as well as nearest-prototype matching. Personalizing from the
  subject's neutral face alone (0-shot) does **not** help (50.4%).

**Conclusion:** emotional dominance is legible but person-specific, and cheaply
recovered by one-shot calibration. Most cross-subject dominance readability
previously reported on this dataset is subject-identity leakage.

## Contents

| File | Purpose |
|------|---------|
| `dominance_analysis.py` | Diagnosis: 10-representation battery (subject-independent + sample-mixed), 21-pair breakdown, group-level action-unit signature, permutation null. Writes `results.json`. |
| `dominance_extra.py` | t-SNE embeddings, learning curve vs. #subjects, capacity-vs-leakage, 10x21 heatmap, bootstrap CIs. Writes `extra_results.json`. |
| `repeated_splits.py` | Subject-level statistics over twenty random subject-disjoint partitions. Writes `repeated_splits.json`. |
| `personalization.py` | **Per-subject calibration**: the one-shot calibration curve across the five representation families (nearest-prototype, k=0..3), the trained-classifier corroboration, and the 0-shot neutral-referencing control. Writes `calibration_results.json` and `figures/fig_calibration.png`. |
| `generate_figures.py` | Diagnosis figures (crossover, heatmap, t-SNE). |
| `build_fig1.py` | Builds the real-image Figure 1 from iCV-MEFED originals (requires the dataset). |
| `features/` | Pre-extracted features and metadata (see below). |

## Features

All features are computed once on the same aligned crops.

| File | Shape | Description |
|------|-------|-------------|
| `features/fer_combined_X.npy` | (22943, 803) | FER-ViT (768) + action units (35) |
| `features/aligned_combined_X.npy` | (22943, 1035) | GoogLeNet (1000) + action units (35) |
| `features/dino_X.npy` | (22943, 768) | DINOv2-base CLS embedding |
| `features/landmarks3d.npy` | (22943, 204) | 68 x 3 OpenFace landmarks |
| `features/*_fnames.npy`, `*_y.npy`, `*_subj.npy` | - | filenames, class labels, subject IDs |
| `features/training.csv`, `validation.csv` | - | OpenFace AU intensities (for the group-level signature) |

Labels are derived from filenames: image index -> class `ceil(index/5)` (1-50).
Subjects `<= 73` are the Training partition, `> 73` the Validation partition; the
subject-independent split trains on the 64 Training subjects and tests on the 28
Validation subjects.

## Reproduce

```bash
pip install -r requirements.txt
python dominance_analysis.py     # -> results.json  (battery, per-pair, AU signature, permutation)
python dominance_extra.py        # -> extra_results.json + diagnosis figures
python repeated_splits.py        # -> repeated_splits.json (subject-level, 20 partitions)
python personalization.py        # -> calibration_results.json + figures/fig_calibration.png
python generate_figures.py       # -> remaining diagnosis figures
```

`build_fig1.py` additionally needs the raw iCV-MEFED images and is only required
to regenerate Figure 1.

## Data

The iCV-MEFED dataset is the property of its creators (Guo et al., *IEEE Access*
2018) and must be obtained from them. This repository redistributes only derived
feature vectors, not the original images.

## Citation

```bibtex
@article{soyel2026dominance,
  title   = {Emotional Dominance Is Personal, Not Universal: One Labelled Example
             Lifts Reading from Chance to 90\%},
  author  = {Soyel, Hamit},
  journal = {IEEE Transactions on Biometrics, Behavior, and Identity Science (submitted)},
  year    = {2026}
}
```

## License

Code released under the MIT License (see `LICENSE`). Features are derived from
iCV-MEFED and are provided for research reproducibility only.
