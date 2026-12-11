"""Quality-control figure of the CS-SENSE truth of one subject (CPU).

Rows: pre ZF-SENSE, pre truth, post ZF-SENSE, post truth.  Columns: sagittal (kz mid), coronal (ky mid) and two
axial slices.  Each image is scaled by its own P99.9 magnitude (display only).  Grid lines every 50 rows along x help
to choose a readout slab later.  Writes truth_qc_<S>.png and truth_qc_<S>.json to MCGS_ARTIFACT_DIR.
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
ap.add_argument("--axial", nargs=2, type=int, default=None, help="two x indices for the axial columns")
a = ap.parse_args()

SUB = OUT / "subjects" / a.subject
sel = json.load(open(SUB / "truth_crop0.8" / "truth_selection.json"))
vols, rep = {}, {}
for s in ("pre", "post"):
    t = np.abs(np.load(sel["scans"][s]["truth"], mmap_mode="r"))
    z = np.abs(np.load(SUB / f"work_{s}" / "zf_sense.npy", mmap_mode="r"))
    assert t.shape == z.shape, (t.shape, z.shape)
    vols[f"{s} ZF-SENSE"] = z
    vols[f"{s} CS-SENSE truth (lambda {sel['scans'][s]['lam']:g})"] = t
    rep[s] = dict(shape=list(t.shape), truth_p999=float(np.percentile(t[::3, ::3, ::3], 99.9)),
                  zf_p999=float(np.percentile(z[::3, ::3, ::3], 99.9)), lam=sel["scans"][s]["lam"],
                  heldout=sel["scans"][s]["heldout"], kres_full=sel["scans"][s]["kres_full"])

nx, ny, nz = next(iter(vols.values())).shape
ax_x = a.axial or [int(nx * 0.35), int(nx * 0.65)]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

cols = [("sagittal kz=%d" % (nz // 2), lambda v: v[:, :, nz // 2]),
        ("coronal ky=%d" % (ny // 2), lambda v: v[:, ny // 2, :]),
        ("axial x=%d" % ax_x[0], lambda v: v[ax_x[0]]),
        ("axial x=%d" % ax_x[1], lambda v: v[ax_x[1]])]
fig, ax = plt.subplots(len(vols), len(cols), figsize=(4.2 * len(cols), 4.6 * len(vols)),
                       gridspec_kw=dict(width_ratios=[ny, nz, nz, nz]))
for i, (name, v) in enumerate(vols.items()):
    vmax = np.percentile(v[::3, ::3, ::3], 99.9)
    for j, (cname, f) in enumerate(cols):
        im = np.asarray(f(v))
        ax[i, j].imshow(im, cmap="gray", vmin=0, vmax=vmax, origin="lower", aspect="equal", interpolation="none")
        if j < 2:
            for xx in range(0, nx, 50):
                ax[i, j].axhline(xx, color="y", lw=0.4, alpha=0.6)
                ax[i, j].text(2, xx + 2, str(xx), color="y", fontsize=6)
            for xx in ax_x:
                ax[i, j].axhline(xx, color="c", lw=0.6)
        ax[i, j].set_xticks([])
        ax[i, j].set_yticks([])
        if i == 0:
            ax[i, j].set_title(cname, fontsize=9)
    ax[i, 0].set_ylabel(name, fontsize=9)
fig.suptitle(f"{a.subject}: zero-filled SENSE vs CS-SENSE truth (each image scaled by its own P99.9)", fontsize=10)
fig.tight_layout()
fig.savefig(ART / f"truth_qc_{a.subject}.png", dpi=110)
(ART / f"truth_qc_{a.subject}.json").write_text(json.dumps(dict(subject=a.subject, axial_x=ax_x, scans=rep), indent=2))
print("FIG_OK", a.subject, ax_x)
