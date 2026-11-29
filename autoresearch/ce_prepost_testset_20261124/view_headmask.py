#!/usr/bin/env python3
"""view_headmask.py -- (CPU) the scorer's head mask drawn on a subject's truth: is a wrapped region inside it?

The mask is the scorer's own (topic scripts: diag_artefact.headonly.head_mask on the truth magnitude). Three planes
through the brightest voxel OUTSIDE the largest connected part of the mask are added when such a part exists.
  gpu.py run --cpu -- @python autoresearch/ce_prepost_testset_20261124/view_headmask.py --subjects A,B,C
Writes headmask_<subject>.png and headmask.json to the artifact dir. No clock value is read or written.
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
from scipy import ndimage

OUT = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_ce_prepost_testset_20261124")
ART = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
ap = argparse.ArgumentParser()
ap.add_argument("--subjects", required=True)
a = ap.parse_args()
rep = {}
for subj in a.subjects.split(","):
    T = OUT / "subjects" / subj / "topic_af12"
    sys.path.insert(0, str(T / "scripts"))
    from diag_artefact.headonly import head_mask
    gt = np.load(T / "sim/gt.npz")
    fig, axs = plt.subplots(2, 3, figsize=(13, 8.5))
    rep[subj] = {}
    for row, scan in enumerate(("pre", "post")):
        v = np.abs(gt[scan]).astype(np.float32)
        m = head_mask(v).astype(bool)
        lab, n = ndimage.label(m)
        sizes = ndimage.sum(m, lab, range(1, n + 1)) if n else []
        big = lab == (1 + int(np.argmax(sizes))) if n else m
        hi = float(np.percentile(v[m], 99.5))
        bright = (v > hi) & m                                     # brightest 0.5 % of the masked voxels
        zc = [int(round(c)) for c in ndimage.center_of_mass(m)]
        # share of the brightest masked voxels per octant-free measure: distance from the mask's centre of mass
        idx = np.argwhere(bright)
        r = np.linalg.norm((idx - np.array(zc)) / np.array(v.shape), axis=1)
        rep[subj][scan] = dict(shape=list(v.shape), head_frac=float(m.mean()), components=int(n),
                               largest_share=float(big.sum() / max(m.sum(), 1)), p995=hi,
                               bright_far_share=float((r > 0.35).mean()) if len(r) else 0.0,
                               truth_max=float(v.max()), truth_max_inside=bool(m[np.unravel_index(v.argmax(), v.shape)]),
                               truth_max_at=[int(i) for i in np.unravel_index(v.argmax(), v.shape)])
        c = rep[subj][scan]["truth_max_at"] if row == 0 else rep[subj]["pre"]["truth_max_at"]
        vmax = float(np.percentile(v, 99.9))
        for k, (img, mk, name) in enumerate(((v[c[0]], m[c[0]], f"x={c[0]}"), (v[:, c[1]], m[:, c[1]], f"ky={c[1]}"),
                                             (v[:, :, c[2]], m[:, :, c[2]], f"kz={c[2]}"))):
            ax = axs[row, k]
            ax.imshow(img.T, cmap="gray", vmin=0, vmax=vmax, origin="lower")
            ax.contour(mk.T.astype(float), levels=[0.5], colors="r", linewidths=0.6)
            ax.set_title(f"{subj} {scan} {name} (plane through the truth maximum of pre)", fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(ART / f"headmask_{subj}.png", dpi=130)
    plt.close(fig)
    sys.path.pop(0)
    for k in [k for k in sys.modules if k.startswith("diag_artefact")]:
        del sys.modules[k]
json.dump(rep, open(ART / "headmask.json", "w"), indent=1)
print(json.dumps(rep, indent=1))
