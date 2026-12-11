"""Localiser for the readout slab (CPU): axial slices of the post-contrast truth at several x, plus two parasagittal
slices with the x positions marked.  Display only (each panel scaled by the volume's P99.9).  Writes
slab_localiser_<S>.png to MCGS_ARTIFACT_DIR.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

OUT = Path("/data2/congcong/code/codex_artifacts/mcgs_vwi3t_prepost_20261209")
ART = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
ap = argparse.ArgumentParser()
ap.add_argument("--subject", required=True)
ap.add_argument("--x", nargs="+", type=int, default=[290, 305, 320, 335, 350, 365, 380, 395])
ap.add_argument("--kz", nargs=2, type=int, default=[118, 178])
a = ap.parse_args()

sel = json.load(open(OUT / "subjects" / a.subject / "truth_crop0.8" / "truth_selection.json"))
v = np.abs(np.load(sel["scans"]["post"]["truth"], mmap_mode="r"))
nx, ny, nz = v.shape
vmax = np.percentile(v[::3, ::3, ::3], 99.9)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

n = len(a.x)
fig, ax = plt.subplots(2, (n + 2 + 1) // 2 + 1, figsize=(3.4 * ((n + 1) // 2 + 1), 7.2))
ax = ax.ravel()
for j, kz in enumerate(a.kz):
    ax[j].imshow(v[:, :, kz], cmap="gray", vmin=0, vmax=vmax, origin="lower", interpolation="none")
    for xx in a.x:
        ax[j].axhline(xx, color="c", lw=0.5)
        ax[j].text(2, xx + 1, str(xx), color="c", fontsize=6)
    ax[j].set_title(f"post truth, sagittal kz={kz}", fontsize=8)
for j, xx in enumerate(a.x):
    k = j + 2
    ax[k].imshow(v[xx], cmap="gray", vmin=0, vmax=vmax, origin="lower", interpolation="none")
    ax[k].set_title(f"axial x={xx}", fontsize=8)
for k in range(len(ax)):
    ax[k].set_xticks([]); ax[k].set_yticks([])
for k in range(n + 2, len(ax)):
    ax[k].axis("off")
fig.tight_layout()
fig.savefig(ART / f"slab_localiser_{a.subject}.png", dpi=110)
print("FIG_OK", a.subject, a.x)
