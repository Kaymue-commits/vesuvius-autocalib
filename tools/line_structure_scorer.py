#!/usr/bin/env python3
"""Label-free text-line structure scorer for ink-probability maps.

Scores how well an ink-probability map organizes into evenly-spaced horizontal
text-line bands — a proxy for readable text that requires NO ground truth.

Usage:
  python line_structure_scorer.py --pred preds.npz            # npz with fwd/rev/mx
  python line_structure_scorer.py --pred map.png              # grayscale image
Output: JSON with per-direction band count, band list, structure score.

Method: row-mean profile -> moving-average smoothing -> adaptive peak threshold
-> band extraction (min height 30px) -> contrast-strength integral.
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def line_bands(profile: np.ndarray, min_h: int = 30):
    k = 15
    s = np.convolve(profile, np.ones(k) / k, mode='same')
    thr = np.percentile(s, 75) * 0.8 + s.max() * 0.2
    bands, in_b = [], False
    for y, v in enumerate(s):
        if v > thr and not in_b:
            y0 = y; in_b = True
        elif v <= thr and in_b:
            if y - y0 > min_h:
                bands.append((y0, y))
            in_b = False
    if in_b and len(s) - y0 > min_h:
        bands.append((y0, len(s)))
    return bands


def band_strength(pred: np.ndarray, bands) -> float:
    med = float(np.median(pred))
    return sum((float(pred[y0:y1].mean()) + float(pred[y0:y1].max()) * 0.5 - med) * (y1 - y0)
               for y0, y1 in bands)


def load_pred(path: str) -> dict[str, np.ndarray]:
    if path.endswith('.npz'):
        z = np.load(path)
        return {t: z[t].astype(np.float32) for t in z.files}
    from PIL import Image
    a = np.asarray(Image.open(path).convert('L')).astype(np.float32) / 255.0
    return {'img': a}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', required=True, help='prediction npz or grayscale image')
    ap.add_argument('--tag', default=None, help='only score this array/tag (npz)')
    args = ap.parse_args()

    preds = load_pred(args.pred)
    out = {}
    for tag, pred in preds.items():
        if args.tag and tag != args.tag:
            continue
        bands = line_bands(pred.mean(axis=1))
        sc = band_strength(pred, bands)
        out[tag] = {'n_bands': len(bands), 'bands': bands, 'score': round(sc, 1)}
        print(f'{tag}: bands={len(bands)} score={sc:.1f} bands_list={bands}')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
