#!/usr/bin/env python3
"""fig_reference.py -- the CS-SENSE reference (truth) of one VWI subject on three planes, pre and post (CPU).

Rows: pre CS-SENSE reference, pre ZF-SENSE of the acquired data, post reference, post ZF-SENSE.
Columns: transverse, coronal, sagittal (full 448 x 372 x 296 grid), then the three zoom boxes magnified.
Planes and boxes default to the V01 record figure (transverse x 321 = slab 72, coronal ky 150, sagittal kz 148;
48-voxel boxes on the circle of Willis / supraclinoid ICA). The experiment's readout slab is dashed on the coronal
and sagittal planes. Window per volume: [0, P99.9 of the whole volume (every 2nd voxel)], the same on all planes.
Display as the record figure: transverse = rot90(slice.T), coronal / sagittal as stored, origin lower.

Writes <OUT>/figures/reference/reference_<S>.{png (600 dpi), pdf} + _legend.txt + .json, and a 300-dpi PNG,
legend and json to MCGS_ARTIFACT_DIR.

  gpu.py run --cpu -- @python autoresearch/vwi3t_prepost_20261209/fig_reference.py --subject V01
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
ap.add_argument("--box", type=int, default=48)
ap.add_argument("--slab", default="249-400")
ap.add_argument("--crop", default="0.8")
a = ap.parse_args()

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 6, "axes.linewidth": 0.5, "pdf.fonttype": 42, "savefig.facecolor": "white"})
MM = 1 / 25.4
RED, YEL = "#E64B35", "#F2C14E"
SUB = OUT / "subjects" / a.subject
sel = json.load(open(SUB / f"truth_crop{a.crop}" / "truth_selection.json"))
FIG = OUT / "figures" / "reference"
FIG.mkdir(parents=True, exist_ok=True)
s0, s1 = (int(v) for v in a.slab.split("-"))
hw = a.box // 2


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def D(im, axis):
    return np.rot90(im.T, 1) if axis == 0 else im


def sl(v, axis, idx):
    s = [slice(None)] * 3
    s[axis] = idx
    return np.asarray(v[tuple(s)])


vols, info = [], {}
for scan in ("pre", "post"):
    s = sel["scans"][scan]
    tp = Path(s["truth"])
    zp = SUB / f"work_{scan}" / "zf_sense.npy"
    t = np.abs(np.load(tp, mmap_mode="r"))
    z = np.abs(np.load(zp, mmap_mode="r"))
    assert t.shape == z.shape
    wt = float(np.percentile(t[::2, ::2, ::2], 99.9))
    wz = float(np.percentile(z[::2, ::2, ::2], 99.9))
    lam = f"{s['lam']:g}" + (" (edge)" if s.get("at_edge") else "")
    name = dict(pre="Pre-contrast", post="Post-contrast")[scan]
    vols.append((f"{name}\nCS-SENSE\nreference\n" + r"$\lambda$ " + lam, t, wt))
    vols.append((f"{name}\nZF-SENSE\n(acquired data)", z, wz))
    info[scan] = dict(truth=str(tp), truth_sha256=sha(tp), zf=str(zp), lam=s["lam"], at_edge=s.get("at_edge"),
                      heldout=s.get("heldout"), kres_full=s.get("kres_full"), window_truth=wt, window_zf=wz)
SHAPE = vols[0][1].shape
planes = [(0, "Transverse", f"x {a.slices[0]}"), (1, "Coronal", f"ky {a.slices[1]}"), (2, "Sagittal", f"kz {a.slices[2]}")]

zooms = []
for axis, _, _ in planes:
    shp = [n for i, n in enumerate(SHAPE) if i != axis]
    ca, cb = a.box_centres[2 * axis:2 * axis + 2]
    assert hw <= ca <= shp[0] - hw and hw <= cb <= shp[1] - hw, (axis, ca, cb, shp)
    m = np.zeros(shp, bool)
    m[ca - hw:ca + hw, cb - hw:cb + hw] = True
    rr, cc = np.nonzero(D(m, axis))
    zooms.append((int(rr.min()), int(rr.max()) + 1, int(cc.min()), int(cc.max()) + 1))

hts = [D(sl(vols[0][1], ax, a.slices[ax]), ax).shape for ax, _, _ in planes]
wr = [w / h for h, w in hts] + [1.0, 1.0, 1.0]
lab_w = 0.55
W = 183 * MM
ph = (W - lab_w * W / (sum(wr) + lab_w)) / sum(wr)          # panel height (all rows equal)
head = 3.2 * MM
H = ph * len(vols) + head + 0.8 * MM
fig = plt.figure(figsize=(W, H))
gs = GridSpec(len(vols), len(wr), figure=fig, width_ratios=wr, left=lab_w / (sum(wr) + lab_w), right=0.998,
              top=1 - head / H, bottom=0.8 * MM / H, wspace=0.02, hspace=0.02)
kw = dict(origin="lower", interpolation="none", aspect="equal", cmap="gray")
for r, (rname, v, win) in enumerate(vols):
    for j, (axis, pname, pidx) in enumerate(planes):
        im = D(sl(v, axis, a.slices[axis]), axis)
        ax = fig.add_subplot(gs[r, j])
        ax.imshow(im, vmin=0, vmax=win, **kw)
        r0, r1, c0, c1 = zooms[j]
        ax.add_patch(Rectangle((c0 - 0.5, r0 - 0.5), c1 - c0, r1 - r0, fill=False, ec=RED, lw=0.5))
        if axis in (1, 2):
            for xx in (s0, s1):
                ax.axhline(xx, color=YEL, lw=0.4, ls=(0, (3, 2)))
        ax.set_xticks([])
        ax.set_yticks([])
        if r == 0:
            ax.set_title(f"{pname} {pidx}", fontsize=6, pad=2)
        if j == 0:
            ax.set_ylabel(rname, fontsize=5.5, labelpad=2, rotation=0, ha="right", va="center")
        axz = fig.add_subplot(gs[r, 3 + j])
        axz.imshow(im[r0:r1, c0:c1], vmin=0, vmax=win, **kw)
        axz.set_xticks([])
        axz.set_yticks([])
        for sp in axz.spines.values():
            sp.set_edgecolor(RED)
            sp.set_linewidth(0.6)
        if r == 0:
            axz.set_title(f"{pname} box", fontsize=6, pad=2)
for r in range(len(vols)):
    fig.text(0.004, 1 - (head + ph * r) / H - 0.6 * MM / H, "abcd"[r], fontsize=8, fontweight="bold", ha="left", va="top")
stem = f"reference_{a.subject}"
fig.savefig(FIG / f"{stem}.png", dpi=600)
fig.savefig(FIG / f"{stem}.pdf")
fig.savefig(ART / f"{stem}.png", dpi=300)
plt.close(fig)

legend = (f"{a.subject}: CS-SENSE reference (truth) and zero-filled SENSE of the acquired data. a, pre-contrast "
          f"reference (ADMM, 200 outer iterations, lambda {info['pre']['lam']:g} chosen on 5 % held-out lines, refit on all "
          f"acquired lines); b, pre-contrast ZF-SENSE (sum_c conj(S_c) F^H y_c of the vendor-undersampled acquisition); "
          f"c, d, the same for post-contrast (lambda {info['post']['lam']:g}). Columns: transverse x {a.slices[0]}, "
          f"coronal ky {a.slices[1]}, sagittal kz {a.slices[2]} of the full 448 x 372 x 296 grid (0.52 mm isotropic), "
          f"then the {a.box}-voxel boxes (red) magnified. Dashed lines: the readout slab x {s0}-{s1} used for the "
          f"method comparison. Each row has one window [0, P99.9 of its whole volume] on all planes. Display: transverse "
          f"= rot90(slice.T), coronal / sagittal as stored, origin lower.")
(FIG / f"{stem}_legend.txt").write_text(legend + "\n")
(ART / f"{stem}_legend.txt").write_text(legend + "\n")
rec = dict(subject=a.subject, slices=a.slices, box=a.box, box_centres=a.box_centres, slab=[s0, s1], scans=info,
           png=str(FIG / f"{stem}.png"), png_sha256=sha(FIG / f"{stem}.png"))
(FIG / f"{stem}.json").write_text(json.dumps(rec, indent=2))
(ART / f"{stem}.json").write_text(json.dumps(rec, indent=2))
print("FIG_OK", stem, {k: (round(v["window_truth"], 1), round(v["window_zf"], 1)) for k, v in info.items()}, flush=True)
