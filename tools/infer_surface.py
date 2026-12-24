#!/usr/bin/env python3
"""w035 positive control: run official reader-v3 (fwd/rev, D4 TTA) on the published
PHerc0139 w035 9.362um surface volume, render readable PNGs, compute label metrics.
Purpose: verify the reader can produce visually readable letters on real data
(canonical segment with official human ink labels)."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import zarr
from koine_machines.inference.infer import build_repo_training_model_bundle, load_checkpoint_payload

ROOT = Path('/disk/ssd1/scrollprize-bot/runs/w035_control')
SV_PATH = ROOT / 'sv'
LB_DIR = ROOT / 'labels'
OUT = ROOT / 'out'

TTA_MODES: dict[str, list[tuple[int, bool]]] = {
    'd4': [
        (0, False), (1, False), (2, False), (3, False),
        (0, True), (1, True), (2, True), (3, True),
    ],
}


def tta_forward(x: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    if flip:
        x = torch.flip(x, dims=(-1,))
    if k % 4 != 0:
        x = torch.rot90(x, k, dims=(-2, -1))
    return x


def tta_inverse(y: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    if k % 4 != 0:
        y = torch.rot90(y, -k, dims=(-2, -1))
    if flip:
        y = torch.flip(y, dims=(-1,))
    return y


def normalize_robust_gpu(slabs: torch.Tensor) -> torch.Tensor:
    B = slabs.shape[0]
    flat = slabs.reshape(B, -1)
    sub = flat[:, ::16]
    lo = torch.quantile(sub, 0.01, dim=1, keepdim=True)
    hi = torch.quantile(sub, 0.99, dim=1, keepdim=True)
    clipped = torch.clamp(flat, lo, hi)
    sub_c = clipped[:, ::16]
    med = torch.median(sub_c, dim=1, keepdim=True).values
    mad = torch.median((sub_c - med).abs(), dim=1, keepdim=True).values
    scale = 1.4826 * mad
    std_pre = sub.std(dim=1, keepdim=True).clamp(min=1e-6)
    scale = torch.where(scale < 1e-6, std_pre, scale)
    out = (clipped - med) / scale
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).reshape_as(slabs)


def load_labels(lb_dir: Path):
    """Try zarr v3 labels; fall back to manual gzip-chunk read."""
    cand = list(Path(lb_dir).rglob('inklabels.zarr')) if Path(lb_dir).exists() else []
    if not cand:
        return None
    z = cand[0]
    try:
        g = zarr.open(str(z), mode='r')
        arr = g['0'] if hasattr(g, 'groups') or '0' in g else g
        a = np.asarray(arr)
        if a.ndim == 3 and a.shape[0] == 1:
            a = a[0]
        print('labels via zarr.open:', a.shape, a.dtype)
        return a.astype(np.uint8)
    except Exception as e:
        print('zarr.open failed on labels:', str(e)[:100])
    # manual v3 read
    try:
        meta = json.load(open(z / 'zarr.json'))
        codecs = [c['name'] for c in meta.get('codecs', [])]
        print('label codecs:', codecs)
        chunk_files = sorted(str(p) for p in (z / '0' / 'c').rglob('*') if p.is_file())
        if not chunk_files:
            return None
        import gzip, zlib
        data = None
        for cf in chunk_files:
            raw = open(cf, 'rb').read()
            out = None
            try:
                out = gzip.decompress(raw)
            except Exception:
                try:
                    out = zlib.decompress(raw)
                except Exception:
                    out = raw  # maybe blosc; give up cleanly
            if out is None:
                print('cannot decode label chunk', cf)
                return None
            data = out
        shape = meta['shape']
        dtype = '<u1' if 'uint8' in str(meta.get('data_type', 'uint8')) else '<u1'
        a = np.frombuffer(data, dtype=dtype).reshape(shape[-2], shape[-1])
        print('labels via manual v3 read:', a.shape)
        return a.astype(np.uint8)
    except Exception as e:
        print('manual label read failed:', str(e)[:120])
        return None


def auc_rank(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUC via ranks, subsampled negatives."""
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind='mergesort')
    ranks = np.empty(len(allv), dtype=np.float64)
    ranks[order] = np.arange(1, len(allv) + 1)
    # average ties
    sv = allv[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    r_pos = ranks[: len(pos)]
    return float((r_pos.sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, default=Path('/disk/ssd1/scrollprize-bot/models/reader-v3/reader-v3.pth'))
    p.add_argument('--side', type=int, default=256)
    p.add_argument('--step', type=int, default=160)
    p.add_argument('--depth-start', type=int, default=5, help='start slice of the 17-slice window in the 28-slice surface volume')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--sv', type=Path, default=SV_PATH)
    p.add_argument('--labels', type=Path, default=LB_DIR)
    args = p.parse_args()

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:0')
    print('GPU:', torch.cuda.get_device_name(0), flush=True)

    payload = load_checkpoint_payload(args.checkpoint)
    cm = build_repo_training_model_bundle(payload, args.checkpoint)
    reader = cm.model.to(device).eval()

    g = zarr.open(str(args.sv), mode='r')
    arr = g['0'] if '0' in g else g
    D, H, W = arr.shape
    print('surface volume:', arr.shape, arr.dtype, flush=True)
    d0 = min(int(args.depth_start), max(0, D - 17))
    d1 = d0 + 17
    assert d1 <= D, f'depth window [{d0},{d1}) exceeds D={D}'
    print(f'depth window [{d0},{d1})', flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    from PIL import Image as _Img
    mid = np.asarray(arr[min(D // 2, D - 1)], dtype=np.float32)
    mlo, mhi = np.percentile(mid, 1), np.percentile(mid, 99)
    midu = np.clip((mid - mlo) / max(1e-6, mhi - mlo), 0, 1)
    _Img.fromarray((midu * 255).astype(np.uint8), 'L').resize((W // 2, H // 2), _Img.NEAREST).save(out_dir / 'input_middle_slice.png')
    print('input middle slice saved', flush=True)

    labels = load_labels(args.labels)
    lab = None
    if labels is not None and labels.shape == (H, W):
        lab = labels
        print('labels aligned:', lab.shape, 'ink px:', int((lab > 0).sum()), flush=True)
    elif labels is not None:
        print('label shape mismatch:', labels.shape, 'vs', (H, W), '- skipping metrics', flush=True)

    side, step = args.side, args.step
    ys = list(range(0, max(1, H - side + 1), step))
    if ys[-1] != H - side:
        ys.append(H - side)
    xs = list(range(0, max(1, W - side + 1), step))
    if xs[-1] != W - side:
        xs.append(W - side)
    win = [(y, x) for y in ys for x in xs]
    print(f'windows: {len(win)} (side={side} step={step} depth=[{d0},{d1}))', flush=True)

    w1 = np.hanning(side + 2)[1:-1].astype(np.float32)
    hann = np.outer(w1, w1)
    hann_t = torch.from_numpy(hann)[None].to(device)

    acc_f = np.zeros((H, W), dtype=np.float32)
    acc_r = np.zeros((H, W), dtype=np.float32)
    wsum = np.zeros((H, W), dtype=np.float32)

    tta_ops = TTA_MODES['d4']
    n_tta = float(len(tta_ops))
    t0 = time.time()
    for bi in range(0, len(win), args.batch_size):
        bwin = win[bi: bi + args.batch_size]
        slabs = np.stack([np.asarray(arr[d0:d1, y:y + side, x:x + side], dtype=np.float32) for y, x in bwin])
        t = torch.from_numpy(slabs).to(device, non_blocking=True)
        slabs_n = normalize_robust_gpu(t)
        slabs_rev = slabs_n.flip(dims=[1])
        logit_f = torch.zeros((len(bwin), side, side), dtype=torch.float32, device=device)
        logit_r = torch.zeros((len(bwin), side, side), dtype=torch.float32, device=device)
        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True):
            for k, flp in tta_ops:
                xf = tta_forward(slabs_n, k, flp)
                xr = tta_forward(slabs_rev, k, flp)
                yf = reader(xf[:, None]).float()[:, 0]
                yr = reader(xr[:, None]).float()[:, 0]
                logit_f += tta_inverse(yf, k, flp)
                logit_r += tta_inverse(yr, k, flp)
        pf = torch.sigmoid(logit_f / n_tta)
        pr = torch.sigmoid(logit_r / n_tta)
        for i, (y, x) in enumerate(bwin):
            acc_f[y:y + side, x:x + side] += pf[i].cpu().numpy() * hann
            acc_r[y:y + side, x:x + side] += pr[i].cpu().numpy() * hann
            wsum[y:y + side, x:x + side] += hann  # 每个窗口都要累加（修复：原来误在批循环外）
        el = time.time() - t0
        print(f'win {bi + len(bwin)}/{len(win)} elapsed={el:.0f}s rate={el / (bi + len(bwin)):.2f}s/win', flush=True)

    wsum = np.maximum(wsum, 1e-6)
    pred_f = acc_f / wsum
    pred_r = acc_r / wsum
    pred_m = np.maximum(pred_f, pred_r)
    print('inference done in %.0fs' % (time.time() - t0), flush=True)

    np.savez_compressed(out_dir / 'w035_preds.npz',
                        fwd=pred_f.astype(np.float16), rev=pred_r.astype(np.float16), mx=pred_m.astype(np.float16))

    # metrics vs labels (whole canvas; labels may be sparse human strokes)
    summary = {'depth_start': d0, 'windows': len(win), 'checkpoint': str(args.checkpoint)}
    if lab is not None:
        pos_m = lab > 0
        neg_m = ~pos_m
        rs = np.random.RandomState(0)
        neg_idx = rs.choice(np.flatnonzero(neg_m.ravel()), size=min(300000, int(neg_m.sum())), replace=False)
        for tag, pr in (('fwd', pred_f), ('rev', pred_r), ('max', pred_m)):
            v = pr.ravel()
            pos = v[pos_m.ravel()]
            neg = v[neg_idx]
            a = auc_rank(pos.astype(np.float64), neg.astype(np.float64))
            # best dice sweep on subsample grid
            best_dice, best_th = 0.0, 0.0
            pos_n = pos
            for th in np.linspace(0.05, 0.95, 19):
                tp = float((pos_n > th).sum())
                fp = float((neg > th).sum())
                if tp == 0:
                    continue
                dice = 2 * tp / (2 * tp + fp + len(pos_n))
                if dice > best_dice:
                    best_dice, best_th = dice, th
            summary[tag] = {'point_auc': round(a, 4), 'best_dice': round(best_dice, 4), 'dice_thresh': round(best_th, 3)}
            print(tag, summary[tag], flush=True)
    json.dump(summary, open(out_dir / 'summary.json', 'w'), indent=1)

    # render PNGs
    from PIL import Image

    def to_u8(a):
        lo, hi = np.percentile(a, 1), np.percentile(a, 99)
        u = np.clip((a - lo) / max(1e-6, hi - lo), 0, 1)
        return (u * 255).astype(np.uint8)

    Image.fromarray(to_u8(pred_r), 'L').save(out_dir / 'pred_rev_full.png')
    Image.fromarray(to_u8(pred_m), 'L').save(out_dir / 'pred_max_full.png')
    if lab is not None:
        base = to_u8(pred_r)
        ov = np.stack([np.maximum(base, (lab > 0).astype(np.uint8) * 255),
                       (base * 0.6).astype(np.uint8),
                       (base * 0.6).astype(np.uint8)], axis=2)
        Image.fromarray(ov, 'RGB').resize((W // 2, H // 2), Image.LANCZOS).save(out_dir / 'overlay_labels_red.png')
    # zoom crops: 4 quadrants of the canvas (full res, 2048)
    ch, cw = H // 2, W // 2
    zs = 2048
    quads = [('q_tl', 0, 0), ('q_tr', 0, W - zs), ('q_bl', H - zs, 0), ('q_br', H - zs, W - zs)]
    for name, y0, x0 in quads:
        y0c, x0c = max(0, min(y0, H - zs)), max(0, min(x0, W - zs))
        Image.fromarray(to_u8(pred_r[y0c:y0c + zs, x0c:x0c + zs]), 'L').save(out_dir / f'pred_rev_{name}.png')
    print('PNGs written to', out_dir, flush=True)


if __name__ == '__main__':
    main()
