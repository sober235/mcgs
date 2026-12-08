#!/usr/bin/env python3
"""fig_knee_reference_image_kspace_mask.py -- (CPU, read only) the knee REFERENCE of one subject in the image domain
and in k-space, with the PLACEMENT OF THE SAMPLING MASK beside every k-space panel, on the three planes of the result
figures.

User, 2026-12-07 (session Ablation), on fig_knee_reference_image_kspace.py's figure: "OK, so place the two masks with
the undersampling directions in the sagittal plane." and "Add the mask placement to this figure."

This is fig_knee_reference_image_kspace.py (that script and its figures are not touched) with one more column per
contrast: image | k-space | mask. Image and k-space panels are computed exactly as there.

Mask: the retrospective AF12 mask of the topic, data/mask_af12_pe.npy, defined on the phase-encode plane (Y, Z) =
(head-foot, anterior-posterior) and shared by T1 and T2; the array multiplied onto the prepared k-space is its copy
along the readout X (data/mask_af12_3d.h5, checked equal here). Each contrast has its own acquired region
(data/support_T1.npy / support_T2.npy, prep_knee.py), so the mask acts as two masks:
  white = in the mask and acquired for this contrast (data used),
  red   = in the mask but outside the region the scanner acquired for this contrast (known zero, no data),
  black = not in the mask.
A mask panel shows the mask on the SAME plane as the k-space panel left of it (cut with the same function and the
same index), so:
  sagittal row    k_y x k_z  both undersampled directions -> the 2-D pattern (one for T1, one for T2),
  coronal row     k_y x k_x  one undersampled direction x readout (fully sampled) -> lines,
  transverse row  k_z x k_x  the other undersampled direction x readout -> lines.

Checks written to the record (the run stops if one fails):
  1. mask_af12_3d.h5 equals mask_af12_pe.npy repeated along X;
  2. support_<c>.npy equals the set of (y, z) lines where the prepared k-space of <c> is not exactly zero;
  3. the calibration block (acs x acs of logs/prep_knee.json) around the k-space centre of each contrast is fully
     inside the mask.

Nature style, 600-dpi PNG + PDF + record JSON + SHA256SUMS in <output root>/gen/figures_kspace on amax (refuses to
overwrite), copies to MCGS_ARTIFACT_DIR. No clock value is read or written; no personal name is printed or stored.

  gpu.py run --cpu -- @python autoresearch/uih_knee_generalize_20261130/fig_knee_reference_image_kspace_mask.py 15 --slices 38 110 121
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("subject", type=int, nargs="?", default=15)
ap.add_argument("--edition", default="knee4")
ap.add_argument("--slices", type=int, nargs=3, metavar=("SAGITTAL", "CORONAL", "TRANSVERSE"))
ap.add_argument("--vmin", type=float, default=-6.0)
ap.add_argument("--suffix", default="_v2")     # v2: legend below the axis labels, wider gap before the mask panels, acquired-region outline (v1 kept on the server)
args = ap.parse_args()

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(v, "8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import h5py  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy import ndimage as nd  # noqa: E402

import collect_gen as cg  # noqa: E402  (thread limits, output root, file names)

os.nice(10)
SI, ED, VMIN = args.subject, args.edition, args.vmin
SID = f"S{SI:02d}"
TOPIC = Path(f"/data0/congcong/code/GS/Results_20260908/KNEE_UIH_T1T2_AF12_{SID}")
OUT = cg.OUT / "gen/figures_kspace"
KEY = {"T1": "T1", "T2": "FL"}                          # npz member suffix of the reference
MM = 1 / 25.4
# plane, volume axis the layer is perpendicular to, layer as displayed (rows, columns), column axis, row axis
PLANES = [("Sagittal", 0, lambda v, i: v[i], "z", "y"),
          ("Coronal", 2, lambda v, i: v[:, :, i].T, "x", "y"),
          ("Transverse", 1, lambda v, i: v[:, i, :].T, "x", "z")]
AXN = {"x": "left–right, readout", "y": "head–foot", "z": "anterior–posterior"}
KIND = {"Sagittal": "phase encoding\n× phase encoding", "Coronal": "phase encoding\n× readout",
        "Transverse": "phase encoding\n× readout"}
MKIND = {"Sagittal": "undersampled\n× undersampled", "Coronal": "undersampled\n× readout", "Transverse": "undersampled\n× readout"}
RED, BLUE = "#E64B35", "#4DBBD5"
log = lambda *a: print(*a, flush=True)  # noqa: E731


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


PJ = cg.full_npz(SI, cg.EDITIONS[ED])
prep = json.load(open(TOPIC / "logs/prep_knee.json"))
mask = np.load(TOPIC / "data/mask_af12_pe.npy") > 0                          # (Y, Z)
with h5py.File(TOPIC / "data/mask_af12_3d.h5", "r") as f:
    mask3 = np.array(f["mask"]) > 0                                         # (X, Y, Z)
chk = dict(mask3d_equals_pe_mask_along_readout=bool(np.array_equal(mask3, np.broadcast_to(mask, mask3.shape))))
assert chk["mask3d_equals_pe_mask_along_readout"], "mask_af12_3d.h5 is not mask_af12_pe.npy repeated along X"
NX = mask3.shape[0]
del mask3
acs = int(prep["mask"]["acs"])
rec = dict(subject=SID, edition=ED, axes="X = readout (left-right), Y = head-foot, Z = anterior-posterior",
           image="reference of the result figures: gt member of the joint run / its 99.9th percentile; grey window "
                 "[0, 99.9th percentile of the layer]",
           kspace="prepared fully acquired k-space of the topic (unacquired positions exactly zero, T2 phase-shifted "
                  "onto T1); log10( coil root-sum-of-squares |k| / its maximum ), central planes",
           mask="data/mask_af12_pe.npy on (Y, Z), repeated along the readout X; shown on the plane of the k-space panel "
                "beside it; white = in the mask and acquired, red = in the mask but outside the acquired region of the "
                "contrast, black = not in the mask",
           mask_sha256=sha(TOPIC / "data/mask_af12_pe.npy"), mask_plane_yz=list(mask.shape), mask_points=int(mask.sum()),
           af_whole_plane=float(mask.size / mask.sum()), acs=acs, display_log10_range=[VMIN, 0.0],
           reference_npz=PJ.name, checks=chk, contrasts={})
gt, kl, kc, code, supp = {}, {}, {}, {}, {}
with np.load(PJ) as J:
    for c in ("T1", "T2"):
        g = J[f"gt{KEY[c]}"].astype(np.float64)
        gt[c] = (g / float(np.percentile(g, 99.9))).astype(np.float32)
for c in ("T1", "T2"):
    with h5py.File(TOPIC / f"data/ksp_{c}.h5", "r") as f:
        d = f["kspace"]                                                     # (C, X, Y, Z)
        assert d.shape[1:] == gt[c].shape == (NX, *mask.shape), (d.shape, gt[c].shape, mask.shape)
        acc = np.zeros(d.shape[1:])
        for i in range(d.shape[0]):
            acc += np.abs(d[i]).astype(np.float64) ** 2
        ncoil = int(d.shape[0])
    M = np.sqrt(acc)
    kc[c] = tuple(int(v) for v in np.unravel_index(np.argmax(M), M.shape))
    kl[c] = np.log10(np.maximum(M / M.max(), 1e-12)).astype(np.float32)
    sup = np.load(TOPIC / f"data/support_{c}.npy") > 0                       # (Y, Z)
    nonzero = M.max(axis=0) > 0
    cy, cz = kc[c][1], kc[c][2]
    blk = mask[cy - acs // 2:cy + acs // 2, cz - acs // 2:cz + acs // 2]
    info = dict(shape_xyz=list(M.shape), coils=ncoil, kspace_centre_xyz=list(kc[c]),
                kspace_sha256=sha(TOPIC / f"data/ksp_{c}.h5"), support_sha256=sha(TOPIC / f"data/support_{c}.npy"),
                acquired_fraction_of_pe_plane=float(sup.mean()),
                mask_points_acquired=int((mask & sup).sum()), mask_points_outside_acquired_region=int((mask & ~sup).sum()),
                af_vs_acquired_region=float(sup.sum() / (mask & sup).sum()),
                check_support_equals_nonzero_kspace_lines=bool(np.array_equal(sup, nonzero)),
                check_calibration_block_fully_in_mask=bool(blk.shape == (acs, acs) and blk.all()))
    assert info["check_support_equals_nonzero_kspace_lines"], f"{c}: support file and the non-zero k-space lines differ"
    assert info["check_calibration_block_fully_in_mask"], f"{c}: calibration block around the k-space centre is not in the mask"
    assert info["mask_points_acquired"] == prep["contrasts"][c]["sampled_inside_support"]
    supp[c] = sup
    code2 = np.where(mask & sup, 1, np.where(mask, 2, 0)).astype(np.uint8)   # (Y, Z): 0 not sampled, 1 used, 2 no data
    code[c] = np.broadcast_to(code2, (NX, *code2.shape))                    # (X, Y, Z), as the mask is applied
    rec["contrasts"][c] = info
    log(f"{SID} {c}: " + json.dumps(info))
    del acc, M

if args.slices:
    sl = dict(zip(("Sagittal", "Coronal", "Transverse"), args.slices))
else:
    cx, cy, cz = (int(round(v)) for v in nd.center_of_mass(gt["T1"] > 0.05))
    sl = {"Sagittal": cx, "Coronal": cz, "Transverse": cy}
rec["image_layers"] = {k.lower(): v for k, v in sl.items()}
rec["kspace_and_mask_planes"] = "through the k-space centre of each contrast"

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 6, "axes.linewidth": 0.5, "pdf.fonttype": 42, "mathtext.default": "it"})
FW = 183 * MM
COLS = [("T1", "image"), ("T1", "k"), ("T1", "mask"), ("T2", "image"), ("T2", "k"), ("T2", "mask")]
GAPS = [0.066, 0.058, 0.024, 0.058, 0.058, 0.024]                             # width fraction left of each column
right = 0.062
shp = [fn(gt["T1"], 0).shape for _, _, fn, _, _ in PLANES]                    # (rows, columns) per plane
wslot = max(s[1] for s in shp)
scale = (1 - sum(GAPS) - right) / (len(COLS) * wslot)                         # figure-width fraction per point
top, bot, vgap = 0.20, 0.82, 0.46                                             # inches
hrow = [s[0] * scale * FW for s in shp]                                       # inches
FH = top + bot + sum(hrow) + 2 * vgap
fig = plt.figure(figsize=(FW, FH))
CMAP = ListedColormap(["black", "white", RED])
letters = iter("abcdefghijklmnopqr")
im_k = None
y_in = top
for (pname, axis, fn, ca, ra), s, h_in in zip(PLANES, shp, hrow):
    w, h = s[1] * scale, h_in / FH
    fig.text(0.006, 1 - (y_in + h_in / 2) / FH, pname, rotation=90, fontsize=7, fontweight="bold", va="center", ha="left")
    x = 0.0
    for (c, dom), g in zip(COLS, GAPS):
        x += g
        ax = fig.add_axes([x + (wslot - s[1]) * scale / 2, 1 - y_in / FH - h, w, h])
        x += wslot * scale
        if dom == "image":
            img = fn(gt[c], sl[pname])
            ax.imshow(img, cmap="gray", vmin=0, vmax=float(np.quantile(img, 0.999)), interpolation="nearest", aspect="equal")
            ax.set_xlabel(f"${ca}$ ({AXN[ca]})", labelpad=1.5)
            ax.set_ylabel(f"${ra}$ ({AXN[ra]})", labelpad=1.5)
            head, note = f"{c} image", f"layer ${'xyz'[axis]}$ = {sl[pname]}"
        elif dom == "k":
            im_k = ax.imshow(fn(kl[c], kc[c][axis]), cmap="gray", vmin=VMIN, vmax=0.0, interpolation="nearest", aspect="equal")
            ax.set_xlabel(f"$k_{ca}$ ({AXN[ca]})", labelpad=1.5)
            ax.set_ylabel(f"$k_{ra}$ ({AXN[ra]})", labelpad=1.5)
            head, note = f"{c} k-space", KIND[pname]
        else:                                                               # the mask on the plane of the k-space panel
            ax.imshow(fn(code[c], kc[c][axis]), cmap=CMAP, vmin=0, vmax=2, interpolation="nearest", aspect="equal")
            ax.set_xlabel(f"$k_{ca}$" + (" (fully sampled)" if ca == "x" else ""), labelpad=1.5)
            ax.tick_params(labelleft=False)
            if pname == "Sagittal":                                         # outline of this contrast's acquired region
                ax.contour(supp[c].astype(float), levels=[0.5], colors=BLUE, linewidths=0.5)
            head, note = f"{c} mask", MKIND[pname]
        ax.tick_params(length=1.5, width=0.4, pad=1.5)
        ax.set_xticks([0, s[1] // 2, s[1] - 1])
        ax.set_yticks([0, s[0] // 2, s[0] - 1])
        ax.text(0.0, 1.015, next(letters), transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")
        ax.text(0.17, 1.015, head, transform=ax.transAxes, fontsize=6, va="bottom", ha="left")
        ax.text(0.03, 0.03, note, transform=ax.transAxes, fontsize=5.5, va="bottom", ha="left", color="w",
                bbox=dict(facecolor="k", edgecolor="none", alpha=0.65, pad=1.0))
    y_in += h_in + vgap
cax = fig.add_axes([1 - right + 0.012, 1 - (top + hrow[0]) / FH, 0.011, hrow[0] / FH])
cb = fig.colorbar(im_k, cax=cax)
cb.set_label("k-space: log$_{10}$ ( |k| / max |k| )", labelpad=2)
cb.ax.tick_params(length=1.5, width=0.4, pad=1.5)
cb.outline.set_linewidth(0.5)

# legend of the mask panels, under the figure
n1, n2 = (rec["contrasts"][c]["mask_points_acquired"] for c in ("T1", "T2"))
n = rec["mask_points"]
items = [("white", f"in the AF{int(round(rec['af_whole_plane']))} mask and acquired (data used): T1 {n1:,} / T2 {n2:,} of {n:,} mask points"),
         (RED, "in the mask, outside the region the scanner acquired for this contrast (no data)"),
         ("black", "not in the mask"),
         (BLUE, "outline of the region the scanner acquired for this contrast (sagittal mask panels)")]
sq, yl = 0.055, 0.06                                                          # inches
xl = GAPS[0]
for i, (col, txt) in enumerate(items):
    yy = (yl + (len(items) - 1 - i) * 0.10) / FH
    fig.patches.append(Rectangle((xl, yy), sq / FW, sq / FH, transform=fig.transFigure, facecolor=col, edgecolor="k",
                                 linewidth=0.4))
    fig.text(xl + (sq + 0.04) / FW, yy + sq / FH / 2, txt, fontsize=6, va="center", ha="left")
fig.text(1 - 0.01, yl / FH, "mask panels: the mask on the plane of the k-space panel to their left;\n"
         "readout fully sampled, so the two undersampled directions lie in the sagittal plane",
         fontsize=6, va="bottom", ha="right")

OUT.mkdir(parents=True, exist_ok=True)
NAME = (f"knee_{SID.lower()}_t1t2_reference_image_kspace_mask_three_planes_" + "_".join(str(sl[p]) for p, *_ in PLANES)
        + (f"_vmin{VMIN:g}" if VMIN != -6.0 else "") + args.suffix)
files = [OUT / f"{NAME}.png", OUT / f"{NAME}.pdf", OUT / f"{NAME}_record.json"]
assert not any(f.exists() for f in files), "refusing to overwrite an existing figure"
fig.savefig(files[0], dpi=600)
fig.savefig(files[1])
files[2].write_text(json.dumps(rec, indent=1))
sums = files[0].with_name(files[0].stem + "_SHA256SUMS")
sums.write_text("".join(f"{sha(f)}  {f.name}\n" for f in files))
art = os.environ.get("MCGS_ARTIFACT_DIR")
if art:
    for f in (*files, sums):
        shutil.copy2(f, Path(art) / f.name)
for f in files:
    log(f"{os.path.getsize(f) / 2 ** 20:8.1f} MiB  {f.name}")
log("REFERENCE_MASK_FIG_DONE", files[0].stem)
