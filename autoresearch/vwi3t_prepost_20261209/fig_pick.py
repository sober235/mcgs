#!/usr/bin/env python3
"""fig_pick.py -- (CPU, display only) localiser of a subject's slab truth with voxel ticks, to choose the slices and
zoom boxes of the record-format figure by anatomy. Post-contrast truth (topic recon/gt_post_complex.npy), each panel
scaled by the volume's P99.9; volume orientation, origin lower (axial: anterior at the bottom). Writes
pick_<S>.png to MCGS_ARTIFACT_DIR.

  gpu.py run --cpu -- @python autoresearch/vwi3t_prepost_20261209/fig_pick.py --subject V01 --slab 249-400 \
      --x 64 70 76 82 --ky 150 170 190 --kz 148
"""
import argparse
import os
from pathlib import Path

import numpy as np

OUT = Path("/data2/congcong/code/codex_artifacts/mcgs_vwi3t_prepost_20261209")
ART = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
ap = argparse.ArgumentParser()
ap.add_argument("--subject", required=True)
ap.add_argument("--slab", required=True)
ap.add_argument("--scan", default="post")
ap.add_argument("--x", nargs="+", type=int, required=True, help="slab-local readout indices (axial planes)")
ap.add_argument("--ky", nargs="+", type=int, required=True, help="coronal planes")
ap.add_argument("--kz", nargs="+", type=int, required=True, help="sagittal planes")
a = ap.parse_args()

v = np.abs(np.load(OUT / "subjects" / a.subject / f"topic_af12_x{a.slab}" / f"recon/gt_{a.scan}_complex.npy"))
vmax = float(np.quantile(v[::2, ::2, ::2], 0.999))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

panels = [("axial x", i, v[i]) for i in a.x] + [("coronal ky", i, v[:, i, :]) for i in a.ky] + \
         [("sagittal kz", i, v[:, :, i]) for i in a.kz]
n = len(panels)
nc = min(4, n)
nr = (n + nc - 1) // nc
fig, ax = plt.subplots(nr, nc, figsize=(5.0 * nc, 4.6 * nr), squeeze=False)
ax = ax.ravel()
for k, (name, i, img) in enumerate(panels):
    ax[k].imshow(img, cmap="gray", vmin=0, vmax=vmax, origin="lower", interpolation="none", aspect="equal")
    ax[k].set_title(f"{a.subject} {a.scan} truth, {name}={i} (rows {img.shape[0]}, cols {img.shape[1]})", fontsize=8)
    ax[k].set_xticks(np.arange(0, img.shape[1], 20)); ax[k].set_yticks(np.arange(0, img.shape[0], 20))
    ax[k].tick_params(labelsize=5)
    ax[k].grid(color="c", lw=0.3, alpha=0.5)
for k in range(n, len(ax)):
    ax[k].axis("off")
fig.tight_layout()
fig.savefig(ART / f"pick_{a.subject}.png", dpi=130)
print("PICK_OK", a.subject, a.slab, a.x, a.ky, a.kz, flush=True)
