#!/usr/bin/env python3
"""fig_lambda.py -- how the CS-SENSE reference changes with lambda: zoom boxes of one VWI subject (CPU).

Rows: ZF-SENSE of the acquired data, then the CS-SENSE runs that already exist for the lambda selection (fit on 95 %
of the acquired lines, 5 % held out) and the reference itself (the chosen lambda refit on all lines).
Columns: the three boxes (transverse, coronal, sagittal) for pre, then for post.
Window per column: [0, P99.9 of the reference box]; the ZF-SENSE row uses its own box P99.9. Display only; nothing
is recomputed. Display as the record figure: transverse = rot90(slice.T), coronal / sagittal as stored, origin lower.

  gpu.py run --cpu -- @python autoresearch/vwi3t_prepost_20261209/fig_lambda.py --subject V01
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

OUT = Path("/data2/congcong/code/codex_artifacts/mcgs_vwi3t_prepost_20261209")
ART = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))

ap = argparse.ArgumentParser()
ap.add_argument("--subject", required=True)
ap.add_argument("--slices", type=int, nargs=3, default=[321, 150, 148], metavar=("X", "KY", "KZ"))
ap.add_argument("--box_centres", type=int, nargs=6, default=[135, 148, 309, 148, 309, 145],
                help="global in-plane centres: transverse (ky kz), coronal (x kz), sagittal (x ky)")
ap.add_argument("--box", type=int, default=64)
ap.add_argument("--lams", default="0.0005,0.001,0.002,0.004,0.016", help="fit runs to show besides the reference")
ap.add_argument("--crop", default="0.8")
a = ap.parse_args()

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 6, "axes.linewidth": 0.5, "pdf.fonttype": 42, "savefig.facecolor": "white"})
MM = 1 / 25.4
RED = "#E64B35"
SUB = OUT / "subjects" / a.subject
T = SUB / f"truth_crop{a.crop}"
sel = json.load(open(T / "truth_selection.json"))
FIG = OUT / "figures" / "reference"
FIG.mkdir(parents=True, exist_ok=True)
hw = a.box // 2


def D(im, axis):
    return np.rot90(im.T, 1) if axis == 0 else im


def boxes(path):
    v = np.load(path, mmap_mode="r")
    out = []
    for axis in range(3):
        s = [slice(None)] * 3
        s[axis] = a.slices[axis]
        im = np.abs(np.asarray(v[tuple(s)]))
        ca, cb = a.box_centres[2 * axis:2 * axis + 2]
        assert hw <= ca <= im.shape[0] - hw and hw <= cb <= im.shape[1] - hw
        out.append(D(im[ca - hw:ca + hw, cb - hw:cb + hw], axis))
    return out


lams = [float(x) for x in a.lams.split(",")]
cols, rows_by_scan, info = [], {}, {}
for scan in ("pre", "post"):
    s = sel["scans"][scan]
    best = s["lam"]
    rows = [("ZF-SENSE\n(acquired data)", boxes(SUB / f"work_{scan}" / "zf_sense.npy"), None)]
    for lam in sorted(set(lams + [best])):
        if lam == best:
            p = Path(s["truth"])
            lab = f"$\\lambda$ {lam:g} reference\nheld-out {s['heldout'][f'{lam:g}']:.4f}"
        else:
            p = T / "tv_sense" / f"cssense_o200_lam{lam:g}_fit_{scan}_complex.npy"
            ho = s["heldout"].get(f"{lam:g}")
            lab = f"$\\lambda$ {lam:g}\nheld-out {ho:.4f}" if ho is not None else f"$\\lambda$ {lam:g}"
        assert p.is_file(), p
        rows.append((lab, boxes(p), lam == best))
    rows_by_scan[scan] = rows
    ref = [r for r in rows if r[2]][0][1]
    info[scan] = dict(lam=best, heldout=s["heldout"], windows_ref=[float(np.percentile(b, 99.9)) for b in ref],
                      windows_zf=[float(np.percentile(b, 99.9)) for b in rows[0][1]])
nrow = len(rows_by_scan["pre"])
assert nrow == len(rows_by_scan["post"])

lab_w = 0.95
W = 183 * MM
pw = W / (6 + lab_w + 0.05)
head = 6.5 * MM
H = pw * nrow + head + 0.6 * MM
fig = plt.figure(figsize=(W, H))
gs = GridSpec(nrow, 6, figure=fig, left=lab_w / (6 + lab_w + 0.05), right=0.998, top=1 - head / H,
              bottom=0.6 * MM / H, wspace=0.02, hspace=0.02)
names = ["Transverse", "Coronal", "Sagittal"]
for si, scan in enumerate(("pre", "post")):
    for r, (lab, bx, is_ref) in enumerate(rows_by_scan[scan]):
        for j in range(3):
            ax = fig.add_subplot(gs[r, 3 * si + j])
            win = info[scan]["windows_zf"][j] if r == 0 else info[scan]["windows_ref"][j]
            ax.imshow(bx[j], cmap="gray", vmin=0, vmax=win, origin="lower", interpolation="none", aspect="equal")
            ax.set_xticks([])
            ax.set_yticks([])
            if is_ref:
                for sp in ax.spines.values():
                    sp.set_edgecolor(RED)
                    sp.set_linewidth(0.8)
            if r == 0:
                ax.set_title(names[j], fontsize=6, pad=2)
            if si == 0 and j == 0:
                ax.set_ylabel(lab, fontsize=5.5, rotation=0, ha="right", va="center", labelpad=3,
                              fontweight="bold" if is_ref else "normal")
for si, name in enumerate(("Pre-contrast", "Post-contrast")):
    x0 = (lab_w + 3 * si + 1.5) / (6 + lab_w + 0.05)
    fig.text(x0, 1 - 1.2 * MM / H, name, fontsize=7, ha="center", va="top", fontweight="bold")
stem = f"lambda_series_{a.subject}"
fig.savefig(FIG / f"{stem}.png", dpi=600)
fig.savefig(FIG / f"{stem}.pdf")
fig.savefig(ART / f"{stem}.png", dpi=300)
plt.close(fig)
legend = (f"{a.subject}: CS-SENSE (TV, ADMM 200 outer iterations) at several lambda, {a.box}-voxel boxes on transverse "
          f"x {a.slices[0]}, coronal ky {a.slices[1]}, sagittal kz {a.slices[2]} (box centres {a.box_centres}). Top row: "
          f"ZF-SENSE of the acquired data (own window). Other rows: the lambda-selection runs (fit on 95 % of the acquired "
          f"lines, the other 5 % held out; held-out k-space residual in brackets) and, outlined in red, the reference "
          f"(chosen lambda refit on all lines). Window per column [0, P99.9 of the reference box].")
(FIG / f"{stem}_legend.txt").write_text(legend + "\n")
(ART / f"{stem}_legend.txt").write_text(legend + "\n")
rec = dict(subject=a.subject, slices=a.slices, box=a.box, box_centres=a.box_centres, scans=info,
           png=str(FIG / f"{stem}.png"), png_sha256=hashlib.sha256((FIG / f"{stem}.png").read_bytes()).hexdigest())
(FIG / f"{stem}.json").write_text(json.dumps(rec, indent=2))
(ART / f"{stem}.json").write_text(json.dumps(rec, indent=2))
print("FIG_OK", stem, nrow, flush=True)
