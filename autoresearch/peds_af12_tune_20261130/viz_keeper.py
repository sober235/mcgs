#!/usr/bin/env python3
"""viz_keeper.py -- visual check of a tuning candidate (CPU, read-only): T1w zoom boxes of the pediatric figure's
planes through nodule A (transverse 46 / coronal 166 / sagittal 174, box centre RO 157 PE 171 SPE 46, 48 x 48 x 24
voxels) for the reference, the registered GS-single, the best GS-single run of the per-slice record, the MC-GS control
and the candidate; error |recon - GT| / max GT; last column = change of the error, candidate minus control (blue =
candidate closer to the reference). Panel numbers = slice PSNR in the figure gauge (head = GT > 0.05 P99.9).

  gpu.py run --cpu -- @python autoresearch/peds_af12_tune_20261130/viz_keeper.py --cand p6_w1_wavT1_0045
"""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

W = Path("/data0/congcong/code/GS/mcgs_peds_wt/results_arc")
T = Path("/data0/congcong/code/GS/Results_20260908/Peds_TSC_MTP_AF12_retro")
VOXEL = (0.7, 0.7, 1.35)
CEN, HB = (157, 171, 46), (24, 24, 12)
ap = argparse.ArgumentParser()
ap.add_argument("--cand", default="p6_w1_wavT1_0045")
ap.add_argument("--control", default="p6_c0_control")
ap.add_argument("--slices", type=int, nargs=3, default=[46, 166, 174], metavar=("TRA", "COR", "SAG"))
ap.add_argument("--err_vmax", type=float, default=0.08)
ap.add_argument("--dmax", type=float, default=0.01)
a = ap.parse_args()
art = Path(os.environ.get("MCGS_ARTIFACT_DIR", "viz_out"))
art.mkdir(parents=True, exist_ok=True)

gt = np.abs(np.load(T / "recon/gt_T1w_complex.npy")).astype(np.float32)
gmax = float(gt.max())
head = gt > 0.05 * float(np.quantile(gt, 0.999))
npz = lambda e: np.abs(np.load(W / f"{e}_volumes.npz")["recT1"]).astype(np.float32)
cols = [("Reference (GT)", gt),
        ("GS-single (registered)", np.abs(np.load(T / "recon/gs_single_p3f_T1w_mag.npy")).astype(np.float32)),
        ("GS-single run n96 i6000", npz("p5_single_T1w_n96_i6000")),
        ("MC-GS control", npz(a.control)),
        ("MC-GS candidate", npz(a.cand))]
for n, v in cols:
    assert v.shape == gt.shape, (n, v.shape)
lo = [c - h for c, h in zip(CEN, HB)]
planes = [(2, "Transverse", a.slices[0]), (0, "Coronal", a.slices[1]), (1, "Sagittal", a.slices[2])]


def cut(v, axis, idx, box=True):
    s = [slice(None)] * 3
    s[axis] = idx
    if box:
        for i in range(3):
            if i != axis:
                s[i] = slice(lo[i], lo[i] + 2 * HB[i])
    x = v[tuple(s)]
    return x if axis == 2 else x.T


def psnr(v, axis, idx):
    m = cut(head, axis, idx, box=False)
    d = cut(v, axis, idx, box=False)[m].astype(np.float64) - cut(gt, axis, idx, box=False)[m]
    return 20 * np.log10(gmax) - 10 * np.log10(float((d * d).mean()))


fig, axs = plt.subplots(6, 6, figsize=(18, 17.5), gridspec_kw=dict(hspace=0.25, wspace=0.04))
nums = {}
for r, (axis, pname, idx) in enumerate(planes):
    ra, ca = {0: (2, 1), 1: (2, 0), 2: (0, 1)}[axis]
    asp = VOXEL[ra] / VOXEL[ca]
    g = cut(gt, axis, idx)
    vmax = float(np.quantile(g, 0.995))
    e_ctrl = np.abs(cut(cols[3][1], axis, idx) - g) / gmax
    e_cand = np.abs(cut(cols[4][1], axis, idx) - g) / gmax
    for c, (name, v) in enumerate(cols):
        im = cut(v, axis, idx)
        top, bot = axs[2 * r, c], axs[2 * r + 1, c]
        top.imshow(im, cmap="gray", vmin=0, vmax=vmax, aspect=asp, interpolation="nearest")
        p = psnr(v, axis, idx) if c else None
        nums[f"{pname} {idx} | {name}"] = p
        top.set_title(f"{name}" + (f"\n{p:.3f} dB" if p is not None else f"\n{pname} {idx}"), fontsize=10)
        if c:
            bot.imshow(np.abs(im - g) / gmax, cmap="inferno", vmin=0, vmax=a.err_vmax, aspect=asp, interpolation="nearest")
        else:
            bot.axis("off")
    d = axs[2 * r, 5]
    hm = d.imshow(e_cand - e_ctrl, cmap="RdBu_r", vmin=-a.dmax, vmax=a.dmax, aspect=asp, interpolation="nearest")
    d.set_title(f"error change\ncandidate - control (blue = better)", fontsize=10)
    axs[2 * r + 1, 5].axis("off")
    fig.colorbar(hm, ax=axs[2 * r + 1, 5], fraction=0.6, location="top", label=f"[-{a.dmax:g}, {a.dmax:g}] of max GT")
for x in axs.flat:
    x.set_xticks([]); x.set_yticks([])
fig.suptitle(f"T1w zoom boxes, planes through nodule A; candidate {a.cand} vs control {a.control}; "
             f"error |recon - GT| / max GT, inferno [0, {a.err_vmax:g}]", fontsize=12)
fig.savefig(art / f"viz_{a.cand}.png", dpi=110, bbox_inches="tight")
(art / f"viz_{a.cand}.json").write_text(json.dumps(nums, indent=1))
print(json.dumps(nums, indent=1))
print("DONE")
