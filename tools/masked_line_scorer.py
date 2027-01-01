"""Masked rescoring: only count pixels inside the surface (sv > 0).
Re-evaluate base/r4/r6/r9/mixed on s3/s4/s5 and 1545 seed_f. ASCII."""
import numpy as np
import zarr


def lb(p, mh=30):
    k = 15
    s = np.convolve(p, np.ones(k) / k, mode='same')
    thr = np.percentile(s, 75) * 0.8 + s.max() * 0.2
    b = []
    ib = False
    y0 = 0
    for y, v in enumerate(s):
        if v > thr and not ib:
            y0 = y
            ib = True
        elif v <= thr and ib:
            if y - y0 > mh:
                b.append((y0, y))
            ib = False
    if ib and len(s) - y0 > mh:
        b.append((y0, len(s)))
    return b


def bs(pr, b):
    m = float(np.median(pr))
    return sum((float(pr[a:c].mean()) + float(pr[a:c].max()) * 0.5 - m) * (c - a) for a, c in b)


SW = '/disk/ssd1/scrollprize-bot/runs/ph0800_sweep'
P15 = '/disk/ssd1/scrollprize-bot/runs/ph1545_seg'

SVS = {
    's1': SW + '/sv/20251028213516-auto_grown_20251028213516907',
    's2': SW + '/sv/20251028220042-auto_grown_20251028220042762',
    's3': SW + '/sv/20251028220955-auto_grown_20251028220955262',
    's4': SW + '/sv/20251028222030-auto_grown_20251028222030940',
    's5': SW + '/sv/20251028225813-auto_grown_20251028225813045',
    's6': SW + '/sv/20251029010146-auto_grown_20251029010146642',
}
SVS['seed_f1545'] = P15 + '/seed_f_sv.zarr'


def masked_score(npz, sv_path):
    g = zarr.open(sv_path, mode='r')
    arr = g['0'] if '0' in g else g
    D, H, W = arr.shape
    counts = [int(np.count_nonzero(np.asarray(arr[d])[::8, ::8])) for d in range(D)]
    mask = np.asarray(arr[int(np.argmax(counts))]) > 0
    z = np.load(npz)
    best, bt = 0.0, ''
    for t in z.files:
        pr = z[t].astype(np.float32)
        if pr.shape != (H, W):
            continue
        pm = np.where(mask, pr, np.nan)
        rowmean = np.nanmean(pm, axis=1)
        # row coverage: fraction of valid px; weight bands by coverage
        cov = np.nanmean(mask.astype(np.float32), axis=1)
        bands = lb(np.nan_to_num(rowmean))
        tot = 0.0
        for a, c in bands:
            seg = pm[a:c]
            cv = cov[a:c].mean()
            if cv < 0.05:
                continue
            vals = seg[~np.isnan(seg)]
            m = float(np.median(vals))
            sc = (float(vals.mean()) + float(vals.max()) * 0.5 - m) * (c - a) * cv
            tot += sc
        if tot > best:
            best, bt = tot, t
    return best, bt


print('=== MASKED rescoring (surface-only pixels) ===')
jobs = [
    ('s3', SW + '/ev_r6_s3/w035_preds.npz', SVS['s3']),
    ('s3', SW + '/ev_r9_s3/w035_preds.npz', SVS['s3']),
    ('s3', SW + '/mixev_s3/w035_preds.npz', SVS['s3']),
    ('s4', SW + '/ev_r9_s4/w035_preds.npz', SVS['s4']),
    ('s4', SW + '/mixev_s4/w035_preds.npz', SVS['s4']),
    ('s5', SW + '/ev_r4_s5/w035_preds.npz', SVS['s5']),
    ('s5', SW + '/mixev_s5/w035_preds.npz', SVS['s5']),
    ('seed_f1545', P15 + '/ft1545_seed_f/w035_preds.npz', SVS['seed_f1545']),
    ('seed_f1545', P15 + '/mix1545_seed_f/w035_preds.npz', SVS['seed_f1545']),
]
for seg, npz, sv in jobs:
    try:
        sc, d = masked_score(npz, sv)
        print(f'{seg:10s} {npz.split("/")[-2]:18s} => {sc:8.1f} {d}')
    except Exception as e:
        print(seg, npz.split('/')[-2], 'ERR', str(e)[:50])
