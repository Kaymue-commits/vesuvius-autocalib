# Vesuvius Per-Scroll Auto-Calibration Toolkit

**Per-scroll depth & direction auto-calibration + label-free text-line structure scoring
for the Vesuvius Challenge ink-detection pipeline.**

Progress Prize submission — December 2026 cycle.
License: MIT. All data: official public Vesuvius Challenge open-data scans.

---

## What this is

Two tools + one methodology, validated on real open-data scrolls:

### 1. `line_structure_scorer.py` — label-free text-line structure scoring
Scores an ink-probability map (PNG/npz) by detecting **evenly-spaced horizontal
text-line bands** via row-profile peak analysis, then measuring band contrast and
organization. Requires **no ground-truth labels** — works on unread scrolls.

Use it to compare any two inference configurations (depth, direction, model,
thresholds) on a target scroll without knowing whether text exists.

### 2. `depth_calibration.py` — per-scroll depth auto-calibration
Sweeps the 17-slice depth window across a surface volume, scores each offset with
the line-structure scorer, and **automatically selects the optimal depth** per scroll.

Validated finding (this is the point): **the optimal depth differs per scroll**, and
using a wrong depth can reduce the text-line signal by **up to 3.5x**:

| Scroll | Optimal depth | Score at optimal | Score at worst tested | Ratio |
|---|---|---|---|---|
| PHercParis4 w00 (training scroll) | d11 | 469.5 | 365.2 (d0) | 1.29x |
| PHerc0800 seg3 (untrained) | d0 | 216.1 | 63.7 (d8) | **3.39x** |
| PHerc0800 seg4 (untrained) | d5 | 159.2 | 100.5 (d0) | 1.58x |

Also calibrates **fwd/rev direction**: the better direction differs per scroll
(fwd for the 9.362µm Paris4/0800 renders tested here; rev for the 0841
crop-internal route), so both directions should always be scored.

### 3. Iterative pseudo-label self-training protocol (r1→r3)
Fine-tuning the official reader-v3 on a target scroll's own high-confidence
predictions, iterating with fresh predictions each round:

| Segment | base | r1 | r3 (iter) | gain |
|---|---|---|---|---|
| PHerc0800 s1 | 146.7 | 197.1 | **274.2** | **+87%** |
| PHerc0800 s2 | 99.5 | 142.5 | **145.1** | +46% |
| PHerc0800 s3 | 180.3 | 218.6 | **248.3** | +38% |
| PHerc0800 s5 | 44.0 | 47.5 | **57.2** | +30% |
| PHerc0800 s6 | 68.3 | 100.4 | **154.4** | **+126%** |
| PHerc0800 s4 | 159.2 | 145.9 | 97.1 | −39% (see negative results) |

**s4 is the honest exception**: self-training degraded it. Per-segment model
selection (keep base where self-training hurts) is part of the protocol.

Full data: `data/model_comparison.csv` (all 30 measurements).

---

## Negative results (documented so others don't repeat them)

1. **Single-round tight-threshold training from base weights (r2 style) does not
   work**: worse than iterative self-training on 5/6 segments.
2. **Multi-checkpoint ensemble (v3+v4) adds nothing** over the single best reader
   on these segments.
3. **Local-normal input variants** (exp-d) degraded scores by 2x.
4. **Depth response curves are non-monotonic and scroll-specific** — a fixed
   depth for all scrolls leaves 1.6–3.4x signal on the table.
5. **A local ollama build without qwen2.5-vl architecture support cannot be used
   for letter triage** — verify VLM architecture support before planning triage.

---

## Reproducing the headline numbers

Requirements: Python 3.12, PyTorch (CUDA/ROCm), zarr, numcodecs, Pillow, numpy.
Official checkpoint: `scrollprize/reader-v3` (Hugging Face).

```bash
# 1. render a surface volume (VC3D multitool)
./VC3D.AppImage vc_render_tifxyz \
  --volume s3://vesuvius-challenge-open-data/PHerc0800/volumes/<volume>.zarr/ \
  --segmentation <tifxyz-dir> --zarr-output sv.zarr \
  --scale 1 --group-idx 0 --num-slices 28 --voxel-size 8.64 --voxel-unit micrometer

# 2. calibrate depth + direction for this scroll
python tools/depth_calibration.py --sv sv.zarr --out calib/ \
  --checkpoint reader-v3.pth --depths 0,2,3,4,5,6,8,11

# 3. score any prediction
python tools/line_structure_scorer.py --pred calib/d5/w035_preds.npz
```

Full inference script (sliding windows, D4 TTA, Hann blending, fwd/rev/max):
`tools/infer_surface.py` (used unchanged for every number in `data/`).

---

## Data files

| File | Contents |
|---|---|
| `data/depth_curve_w035.csv` | 6-point depth curve, training-scroll control |
| `data/depth_curve_0800.csv` | 7+6-point depth curves, two untrained-scroll segments |
| `data/model_comparison.csv` | 30 measurements: 6 segments × 5 model variants |

---

## Provenance & scope

- All scans: official Vesuvius Challenge open-data bucket (anonymous S3).
- Reader: official `reader-v3` checkpoint, used unmodified except where stated.
- The self-training round uses model-generated pseudo-labels: outputs are
  **structure-improvement measurements**, not readable-text claims. No letter
  discovery is claimed in this submission.
- No reserved-region data was used for any training in this repository.
