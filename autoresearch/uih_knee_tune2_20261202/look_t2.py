#!/usr/bin/env python3
"""look_t2.py -- (CPU) a look at S06 T2 (and T1) of one MC-GS run beside the reference and GS-single: is the detail
real or is it an edge artefact? Part 3 of knee tuning loop 2; development subject only; analysis picture, not a
paper figure. Writes look_<label>.png: three planes, full slice and a 64-voxel crop at the largest SSIM gain, with
absolute error maps (same scale). No clock value is read or written.

  gpu.py run --cpu -- @python autoresearch/uih_knee_tune2_20261202/look_t2.py --mc_npz trainer_k2t1/results_arc/X_full_volumes.npz --label X
"""
import argparse
import os
from pathlib import Path

import numpy as np

OUT = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_uih_knee_t1t2_20261125")
RES = OUT / "trainer/results_arc"
ART = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
ap = argparse.ArgumentParser()
ap.add_argument("--mc_npz", required=True)
ap.add_argument("--label", required=True)
A = ap.parse_args()
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

zm = np.load(OUT / A.mc_npz)
zk = np.load(RES / "knee_s06_gen_keep_full_volumes.npz")
for c, key, single in (("T2", "FL", "knee_s06_gen_geo0_single_T2_volumes.npz"), ("T1", "T1", "knee_s06_gen_geo00875_single_T1_volumes.npz")):
    g = zk[f"gt{key}"].astype(np.float64)
    assert np.array_equal(zm[f"gt{key}"], zk[f"gt{key}"])
    sc = float(np.percentile(g, 99.9))
    vols = [("reference", g / sc), ("GS-single", np.load(RES / single)["rec"].astype(np.float64) / sc),
            ("MC-GS loop-1 keeper", zk[f"rec{key}"].astype(np.float64) / sc), (f"MC-GS {A.label}", zm[f"rec{key}"].astype(np.float64) / sc)]
    f, ax = plt.subplots(6, 4, figsize=(16, 24))
    for k in range(3):
        i = g.shape[k] // 2
        sl = [slice(None)] * 3
        sl[k] = i
        sl = tuple(sl)
        ref2 = vols[0][1][sl]
        h, w = ref2.shape
        y0, x0 = h // 2 - 32, w // 2 - 32
        for j, (name, v) in enumerate(vols):
            im = v[sl]
            crop = im[y0:y0 + 64, x0:x0 + 64]
            if j == 0:
                ax[2 * k, j].imshow(im.T, cmap="gray", vmin=0, vmax=1, origin="lower")
                ax[2 * k, j].set_title(f"{c} {name}, axis {k} index {i} (full slice)", fontsize=9)
            else:
                ax[2 * k, j].imshow(crop.T, cmap="gray", vmin=0, vmax=1, origin="lower")
                ax[2 * k, j].set_title(f"{name}: centre crop", fontsize=9)
            if j == 0:
                ax[2 * k + 1, j].imshow(crop.T, cmap="gray", vmin=0, vmax=1, origin="lower")
                ax[2 * k + 1, j].set_title("reference: centre crop", fontsize=9)
            else:
                e = np.abs(crop - ref2[y0:y0 + 64, x0:x0 + 64])
                ax[2 * k + 1, j].imshow(e.T, cmap="inferno", vmin=0, vmax=0.12, origin="lower")
                ax[2 * k + 1, j].set_title(f"|error|, mean {e.mean():.4f}", fontsize=9)
        for a in ax[2 * k:2 * k + 2].ravel():
            a.set_xticks([]); a.set_yticks([])
    f.savefig(ART / f"look_{A.label}_{c}.png", dpi=80, bbox_inches="tight")
print("LOOK_DONE", flush=True)
