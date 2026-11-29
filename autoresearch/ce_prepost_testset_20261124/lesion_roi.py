#!/usr/bin/env python3
"""lesion_roi.py -- (CPU) the lesion region of each test subject, from the TRUTH volumes only (evaluation side).

There is no annotation or report for these exams. The lesions were found by eye on the montages of lesion_find.py
(2026-11-28); this script turns each of them into a reproducible region. It does not diagnose, and no region goes into
any reconstruction.
  enhancing  (9003136585: strongly enhancing mass at the posterior midline)
             region = the part of {D > dthr} that contains the seed, inside the search box, after a 3-voxel opening
  t1dark     (9002944080, 9000103445: T1-dark lesion in the frontal lobe without visible enhancement)
             region = the part of {lo < gaussian(pre / ref, 1) < thr} that contains the seed, inside the search box,
             after an opening of --open voxels (cuts the cortical ribbon and sulci from the blob)
D, pre / ref and ref are those of lesion_find.py (reference level = 75th percentile of the truth in the inner region).
--explore draws the candidate regions for several thresholds so that the threshold can be chosen by eye; without it
the region of LESIONS[subject] is written to <subject>/lesion/lesion_roi.npz (lesion, ring = 0..8 voxels around it,
seed, parameters) and drawn on three planes.
  gpu.py run --cpu -- @python autoresearch/ce_prepost_testset_20261124/lesion_roi.py --subjects A,B,C [--explore]
No clock value is read or written.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

OUT = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_ce_prepost_testset_20261124")
ART = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
# seeds (S-I, A-P, L-R) read off the montages by eye; thresholds chosen on the --explore pictures (2026-11-28):
#   enhancing mass: D > 1.0 follows its edge and stays inside the search box (0.3 / 0.5 add a rim of sinus);
#   T1-dark lesions: the largest threshold whose region stays the dark core and does not run into the cortex /
#   across the midline (0.42 and 0.48; the receive field is darker in front, so the levels differ per subject).
#   The two T1-dark regions are the dark CORE of the lesion, not its full extent (as "lesion core" of the record study).
LESIONS = {
    "9003136585": dict(kind="enhancing", seed=[174, 188, 79], half=[32, 32, 32], thr=1.0, open=3),
    "9002944080": dict(kind="t1dark", seed=[160, 71, 125], half=[36, 44, 44], thr=0.42, lo=0.30, open=3),
    "9000103445": dict(kind="t1dark", seed=[188, 93, 100], half=[30, 36, 36], thr=0.48, lo=0.30, open=3),
}
ap = argparse.ArgumentParser()
ap.add_argument("--subjects", required=True)
ap.add_argument("--explore", action="store_true")
ap.add_argument("--thrs", default="", help="explore: thresholds, comma separated (default by kind)")
ap.add_argument("--ring", type=int, default=8)
a = ap.parse_args()
COLS = ["#00E5FF", "#FFD400", "#FF4D4D", "#7CFF4D"]


def ball(r):
    g = np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1]
    return (g ** 2).sum(0) <= r * r


def region(field_ok, seed, half, shape, opening):
    """connected part of field_ok inside the box that contains the seed (or lies nearest to it), after an opening"""
    box = np.zeros(shape, bool)
    sl = tuple(slice(max(0, s - h), min(n, s + h + 1)) for s, h, n in zip(seed, half, shape))
    box[sl] = True
    m = field_ok & box
    if opening > 0:
        m = ndi.binary_opening(m, structure=ball(opening))
    lab, n = ndi.label(m)
    if n == 0:
        return m, sl
    k = lab[tuple(seed)]
    if k == 0:                                  # seed not inside: take the part nearest to the seed
        d = ndi.distance_transform_edt(lab == 0, return_indices=True)[1]
        k = lab[tuple(d[:, seed[0], seed[1], seed[2]])]
    return lab == k, sl


def show(x):
    return np.rot90(x.T, 1)


def panel(ax, img, lo, hi, title, sl2=None):
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, origin="lower", interpolation="nearest")
    ax.set_title(title, fontsize=7, pad=1)
    ax.axis("off")


rep = {}
for subj in a.subjects.split(","):
    L = LESIONS[subj]
    T = OUT / "subjects" / subj / "topic_af12"
    d = OUT / "subjects" / subj / "lesion"
    with np.load(T / "sim/gt.npz") as g:
        raw = {c: np.abs(np.asarray(g[c])).astype(np.float32) for c in ("pre", "post")}
    lf = json.load(open(d / "lesionfind.json"))
    ref = lf["ref_p75_inner"]
    pn, qn = raw["pre"] / ref["pre"], raw["post"] / ref["post"]
    D = np.load(d / "truth_D.npy")
    ps = ndi.gaussian_filter(pn, 1.0)
    seed, half, shape = L["seed"], L["half"], pn.shape
    thrs = [float(v) for v in a.thrs.split(",")] if a.thrs else ([0.3, 0.5, 1.0] if L["kind"] == "enhancing" else [0.6, 0.7, 0.8])
    if not a.explore:
        thrs = [L["thr"]]
    regs = {}
    for t in thrs:
        ok = (D > t) if L["kind"] == "enhancing" else ((ps < t) & (ps > L["lo"]))
        regs[t], sl = region(ok, seed, half, shape, L["open"])
    info = dict(kind=L["kind"], seed=seed, half=half, seed_pre=float(ps[tuple(seed)]), seed_D=float(D[tuple(seed)]),
                box_pre_percentiles={str(q): float(np.percentile(ps[sl], q)) for q in (5, 25, 50, 75, 95)}, regions={})
    for t, m in regs.items():
        idx = np.argwhere(m)
        info["regions"][str(t)] = dict(voxels=int(m.sum()),
                                       extent=[[int(idx[:, k].min()), int(idx[:, k].max())] for k in range(3)] if len(idx) else None,
                                       centre=[round(float(v), 1) for v in idx.mean(0)] if len(idx) else None,
                                       pre_mean=float(pn[m].mean()) if m.any() else None, post_mean=float(qn[m].mean()) if m.any() else None,
                                       D_mean=float(D[m].mean()) if m.any() else None,
                                       touches_box=bool(len(idx) and any(idx[:, k].min() == sl[k].start or idx[:, k].max() == sl[k].stop - 1 for k in range(3))))
    rep[subj] = info
    # three planes through the seed + two more transverse planes, cropped to the box with a margin
    mg = 14
    c0 = [slice(max(0, s.start - mg), min(n, s.stop + mg)) for s, n in zip(sl, shape)]
    zs = [seed[0] - half[0] // 2, seed[0], seed[0] + half[0] // 2]
    views = [(f"z={z}", (z, c0[1], c0[2]), show) for z in zs] + [(f"y={seed[1]}", (c0[0], seed[1], c0[2]), lambda x: x),
                                                              (f"x={seed[2]}", (c0[0], c0[1], seed[2]), lambda x: x)]
    fig, axs = plt.subplots(3, len(views), figsize=(len(views) * 3.0, 9.4), squeeze=False)
    for j, (name, s3, tr) in enumerate(views):
        for r, (vol, lo, hi, nm) in enumerate(((pn, 0, 1.5, "plain"), (qn, 0, 1.5, "enhanced"), (D, -0.25, 1.0, "D"))):
            panel(axs[r, j], tr(vol[s3]), lo, hi, f"{subj} {nm} {name}")
            for k, (t, m) in enumerate(regs.items()):
                mm = tr(m[s3]).astype(float)
                if mm.any():
                    axs[r, j].contour(mm, levels=[0.5], colors=COLS[k % 4], linewidths=0.7)
    fig.suptitle(f"{subj} {L['kind']}: " + ", ".join(f"{COLS[k % 4]} = thr {t:g} ({int(m.sum())} vox)" for k, (t, m) in enumerate(regs.items())), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(ART / f"lesionroi_{subj}{'_explore' if a.explore else ''}.png", dpi=120)
    plt.close(fig)
    if not a.explore:
        les = regs[L["thr"]]
        assert les.any(), f"{subj}: empty lesion region"
        ring = ndi.binary_dilation(les, structure=ball(a.ring)) & ~les
        np.savez_compressed(d / "lesion_roi.npz", lesion=les, ring=ring, seed=np.array(seed), kind=L["kind"],
                            params=json.dumps(dict(L, ring=a.ring, ref=ref)))
        info["ring_voxels"] = int(ring.sum())
        json.dump(info, open(d / "lesion_roi.json", "w"), indent=1)
json.dump(rep, open(ART / f"lesionroi{'_explore' if a.explore else ''}.json", "w"), indent=1)
print(json.dumps(rep, indent=1))
