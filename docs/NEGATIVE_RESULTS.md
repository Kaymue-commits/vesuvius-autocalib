# Negative results & failed directions (documented on purpose)

Recorded so others don't spend GPU-hours repeating them. All measurements on
official open-data scans, PHerc0800 8.64µm renders, 6 segments, line-structure
scoring (see tools/).

## 1. Single-round tight-threshold fine-tune from base weights (r2 style)

Training reader-v3 from the original weights on top-0.2% pseudo-labels of the
same segments: score went DOWN on 4/6 segments (e.g. s4: 159 → 79). The
iterative variant (r3: fine-tune the r1 checkpoint on r1's own fresh
predictions) improved 5/6 segments instead. Tight first-round labels from a
weak base response are counterproductive.

## 2. Multi-checkpoint ensemble (reader-v3 + reader-v4, probability max)

Ensembling the two official readers: no gain over the single best reader on
5/6 segments (e.g. s3: v3 219 vs ensemble 201 at r1). One evaluation point
only, but the uniform lack of gain suggests the two readers are highly
correlated on these segments.

## 3. Local-normal input variants

Preprocessing slabs with per-window local normal estimation before the reader:
scores dropped ~2x on all segments (e.g. 159 → 55). The reader expects the
plain robust-normalized intensity stack.

## 4. Fixed depth across scrolls

The optimal 17-slice window offset differs per scroll: measured optima were
d11 (w035, training scroll), d0 (0800 s3), d5 (0800 s4). A single fixed
offset loses 1.6–3.4x of the text-line signal vs the per-scroll optimum.
Always calibrate per scroll (tools/depth_calibration.py).

## 5. Direction assumption

The better fwd/rev direction differs per scroll AND per route: fwd for the
published Paris4/0800 surface renders; rev for the crop-internal route on
0841. Note: a 17-of-28 window from a fully flipped 28-slice volume with
offset 6 equals the unflipped offset-5 window — verify window bookkeeping
before attributing differences to direction.

## 6. Local VLM letter triage (infrastructure note)

An on-prem ollama build without qwen2.5-vl architecture support cannot load
vision GGUFs — verify VLM architecture support before planning automated
letter triage. (gemma3 in the same build was also registered as
completion-only, i.e. no vision template.)
