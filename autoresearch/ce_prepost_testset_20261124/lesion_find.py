#!/usr/bin/env python3
"""lesion_find.py -- (CPU) is there an enhancing lesion in a test subject? Truth volumes only, for a decision by eye.

Per subject, from topic_af12/sim/gt.npz (the truth of the study; no reconstruction is read, nothing is scored):
  alignment   integer + sub-voxel shift of the enhanced scan against the plain scan (phase correlation inside the head)
  gauge       the two scans are brought to one intensity gauge by a reference level each: the 75th percentile of the
              truth inside the "inner region" (the scorer's head mask eroded by --erode voxels, largest part) -- a level
              of the bright brain tissue, which a contrast agent leaves almost unchanged. The ratio of the raw levels is
              printed, so one can see whether the scanner kept its gain between the two scans.
  D           enhancement map = gaussian(post / ref_post - pre / ref_pre, 1 voxel)
  montage     transverse planes every --step voxels: plain scan, enhanced, D (window -0.25 .. 1.0), inner region outlined
  candidates  connected parts of D > --dthr inside the inner region, ranked by size x mean D / sqrt(elongation); the
              list only says where to look (vessels, sinuses and the choroid plexus enhance too).
  gpu.py run --cpu -- @python autoresearch/ce_prepost_testset_20261124/lesion_find.py --subjects A,B,C
Writes lesionfind_<subject>_<k>.png and lesionfind.json to the artifact dir, D and the inner region to
<subject>/lesion/; --big adds a closer look at chosen planes. No clock value is read or written.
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
ap = argparse.ArgumentParser()
ap.add_argument("--subjects", required=True)
ap.add_argument("--erode", type=int, default=14)
ap.add_argument("--step", type=int, default=7)
ap.add_argument("--dthr", type=float, default=0.3)
ap.add_argument("--min_vox", type=int, default=150)
ap.add_argument("--big", default="", help="closer look: SUBJ:z1,z2,...;SUBJ:z1,... -> lesionbig_<subject>.png")
a = ap.parse_args()


def phase_corr_shift(u, v):
    """integer + parabolic sub-voxel shift s such that v(x) ~ u(x - s) (as ce_lesion_candidates.py of the record study)."""
    Fu, Fv = np.fft.fftn(u), np.fft.fftn(v)
    Rr = Fv * np.conj(Fu)
    Rr /= np.abs(Rr) + 1e-12
    c = np.abs(np.fft.ifftn(Rr))
    idx = np.unravel_index(np.argmax(c), c.shape)
    out = []
    for ax, i in enumerate(idx):
        n = c.shape[ax]
        im, ip = list(idx), list(idx)
        im[ax], ip[ax] = (i - 1) % n, (i + 1) % n
        y0, ym, yp = c[idx], c[tuple(im)], c[tuple(ip)]
        s = i + 0.5 * (ym - yp) / (ym - 2 * y0 + yp + 1e-12)
        out.append(float(s - n if s > n / 2 else s))
    return out


def show(x):                       # transverse plane (A-P, L-R) -> the house display (eyes up)
    return np.rot90(x.T, 1)


rep = {}
for subj in a.subjects.split(","):
    T = OUT / "subjects" / subj / "topic_af12"
    sys.path.insert(0, str(T / "scripts"))
    from diag_artefact.headonly import head_mask
    with np.load(T / "sim/gt.npz") as g:
        sc = {c: float(g[f"scale_{c}"]) for c in ("pre", "post")}
        raw = {c: np.abs(np.asarray(g[c])).astype(np.float32) for c in ("pre", "post")}
    head = head_mask(raw["pre"] / sc["pre"]).astype(bool)
    er = ndi.binary_erosion(head, iterations=a.erode)
    lab, n = ndi.label(er)
    inner = lab == (1 + int(np.argmax(ndi.sum(er, lab, range(1, n + 1))))) if n else er
    ref = {c: float(np.percentile(raw[c][inner], 75)) for c in raw}
    med = {c: float(np.median(raw[c][inner])) for c in raw}
    shift = phase_corr_shift(raw["pre"] * head, raw["post"] * head)
    pn, qn = raw["pre"] / ref["pre"], raw["post"] / ref["post"]
    D = ndi.gaussian_filter(qn - pn, 1.0)
    ncc = float((pn[inner] * qn[inner]).sum() / np.sqrt((pn[inner] ** 2).sum() * (qn[inner] ** 2).sum()))
    cand = inner & (D > a.dthr)
    cc, m = ndi.label(cand, structure=np.ones((3, 3, 3)))
    edge = ndi.distance_transform_edt(inner)
    rows = []
    for i, sl in enumerate(ndi.find_objects(cc), start=1):
        mk = cc[sl] == i
        nv = int(mk.sum())
        if nv < a.min_vox:
            continue
        pts = np.argwhere(mk) + np.array([s.start for s in sl])
        cen = pts.mean(0)
        ev = np.sort(np.linalg.eigvalsh(np.cov((pts - cen).T) + 1e-6 * np.eye(3)))[::-1]
        el = float(np.sqrt(ev[0] / ev[2]))
        dv = D[tuple(pts.T)]
        ci = tuple(int(round(v)) for v in cen)
        rows.append(dict(voxels=nv, centre=[int(v) for v in ci], extent=[int(s.stop - s.start) for s in sl],
                         elongation=round(el, 2), D_mean=round(float(dv.mean()), 3), D_peak=round(float(dv.max()), 3),
                         depth=round(float(edge[ci]), 1), score=round(nv ** (1 / 3) * float(dv.mean()) / max(el, 1.0) ** 0.5, 3)))
    rows.sort(key=lambda r: -r["score"])
    zz = np.nonzero(inner.any(axis=(1, 2)))[0]
    rep[subj] = dict(shape=list(raw["pre"].shape), scale=sc, ref_p75_inner=ref, median_inner=med,
                     raw_level_ratio_post_over_pre=dict(p75=ref["post"] / ref["pre"], median=med["post"] / med["pre"]),
                     shift_post_vs_pre_voxels=[round(v, 3) for v in shift], ncc_inner=ncc, inner_frac=float(inner.mean()),
                     inner_z=[int(zz.min()), int(zz.max())], D_inner_p50_p99=[float(np.percentile(D[inner], q)) for q in (50, 99)],
                     n_candidates=len(rows), candidates=rows[:12])
    d = OUT / "subjects" / subj / "lesion"
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "truth_D.npy", D.astype(np.float32))
    np.save(d / "inner_region.npy", inner)
    json.dump(rep[subj], open(d / "lesionfind.json", "w"), indent=1)
    zs = list(range(int(zz.min()) + 2, int(zz.max()) - 1, a.step))
    per = 12
    for k in range(0, len(zs), per):
        part = zs[k:k + per]
        fig, axs = plt.subplots(3, per, figsize=(per * 1.76, 3 * 2.32 + 0.3), squeeze=False)
        for j in range(per):
            for r in range(3):
                axs[r, j].axis("off")
            if j >= len(part):
                continue
            z = part[j]
            for r, (img, lo, hi) in enumerate(((pn[z], 0, 1.5), (qn[z], 0, 1.5), (D[z], -0.25, 1.0))):
                axs[r, j].imshow(show(img), cmap="gray", vmin=lo, vmax=hi, origin="lower", interpolation="nearest")
                axs[r, j].contour(show(inner[z]).astype(float), levels=[0.5], colors="c", linewidths=0.3)
            axs[0, j].set_title(f"z={z}", fontsize=8, pad=1)
        fig.subplots_adjust(left=0, right=1, top=0.97, bottom=0, wspace=0.01, hspace=0.01)
        fig.savefig(ART / f"lesionfind_{subj}_{k // per}.png", dpi=110)
        plt.close(fig)
    big = dict(s.split(":") for s in a.big.split(";") if s).get(subj)
    if big:
        part = [int(v) for v in big.split(",")]
        fig, axs = plt.subplots(3, len(part), figsize=(len(part) * 3.6, 3 * 4.75), squeeze=False)
        for j, z in enumerate(part):
            for r, (img, lo, hi) in enumerate(((pn[z], 0, 1.5), (qn[z], 0, 1.5), (D[z], -0.25, 1.0))):
                axs[r, j].imshow(show(img), cmap="gray", vmin=lo, vmax=hi, origin="lower", interpolation="nearest")
                axs[r, j].axis("off")
            axs[0, j].set_title(f"{subj} z={z}", fontsize=9, pad=1)
        fig.subplots_adjust(left=0, right=1, top=0.98, bottom=0, wspace=0.01, hspace=0.01)
        fig.savefig(ART / f"lesionbig_{subj}.png", dpi=120)
        plt.close(fig)
    sys.path.pop(0)
    for k in [k for k in sys.modules if k.startswith("diag_artefact")]:
        del sys.modules[k]
json.dump(rep, open(ART / "lesionfind.json", "w"), indent=1)
print(json.dumps(rep, indent=1))
