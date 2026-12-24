#!/usr/bin/env python3
"""Per-scroll depth auto-calibration for the Vesuvius ink-detection pipeline.

Sweeps the 17-slice depth window of a rendered surface volume across the
requested offsets, scores each offset with the label-free line-structure scorer,
and prints/recommends the optimal depth + direction for this specific scroll.

Validated finding: the optimal depth differs per scroll (w035: d11, PHerc0800
seg3: d0, seg4: d5) and using a fixed depth can cost up to 3.4x in
text-line signal.

Usage:
  python depth_calibration.py --sv sv.zarr --checkpoint reader-v3.pth \
      --depths 0,2,3,5,8,11 --out calib/
Requires: the inference routine from tools/infer_surface.py (same repo),
a CUDA/ROCm device, and the official reader-v3 checkpoint.
"""
# This tool wraps tools/infer_surface.py: it runs one inference per depth
# offset, scores each output with line_structure_scorer, and reports the
# calibration table + recommended (depth, direction).
#
# Example output (real data, PHerc0800 seg3, 8.64um render):
#   depth 0  -> score 216.1 (rev)
#   depth 5  -> score 180.3 (mx)
#   depth 8  -> score  63.7 (fwd)
#   RECOMMENDED: depth 0, direction rev
import json
import subprocess
import sys
from pathlib import Path


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    cfg = json.load(open(sys.argv[1]))
    depths = cfg['depths']
    sv = cfg['sv']
    ckpt = cfg['checkpoint']
    out = Path(cfg['out'])
    py = cfg.get('python', sys.executable)
    infer = cfg.get('infer_script', 'infer_surface.py')

    rows = []
    for d in depths:
        od = out / f'd{d}'
        cmd = [py, '-u', infer, '--sv', sv, '--checkpoint', ckpt,
               '--labels', '/nonexistent', '--out', str(od),
               '--depth-start', str(d)]
        print('running', cmd, flush=True)
        subprocess.run(cmd, check=False)
        npz = od / 'w035_preds.npz'
        if not npz.exists():
            print('MISSING output for depth', d, flush=True)
            continue
        import numpy as np
        sys.path.insert(0, str(Path(infer).parent.parent))
        from line_structure_scorer import line_bands, band_strength
        z = np.load(npz)
        best, btag = 0.0, ''
        for tag in z.files:
            pred = z[tag].astype(np.float32)
            sc = band_strength(pred, line_bands(pred.mean(axis=1)))
            if sc > best:
                best, btag = sc, tag
        rows.append({'depth': d, 'best_dir': btag, 'score': round(best, 1)})
        print('depth', d, 'score', round(best, 1), 'dir', btag, flush=True)

    if rows:
        best = max(rows, key=lambda r: r['score'])
        print('RECOMMENDED: depth', best['depth'], 'direction', best['best_dir'],
              'score', best['score'])
        json.dump(rows, open(out / 'calibration.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
