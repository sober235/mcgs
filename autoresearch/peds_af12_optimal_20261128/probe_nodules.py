#!/usr/bin/env python3
"""probe_nodules.py -- where are the T2* signal voids inside the zoom box of the pediatric figure, and which of the
three drawn planes (transverse 46 / coronal 149 / sagittal 171) cut them? Display aid for the arrow positions of
fig_peds_optimal.py --arrow_mode lesion. Reads the reference volumes only (read-only, CPU); nothing here enters a
reconstruction.

  gpu.py run --cpu -- @python autoresearch/peds_af12_optimal_20261128/probe_nodules.py [--slices TRA COR SAG]
"""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import find_objects, label

R = Path("/data0/congcong/code/GS/Results_20260908/Peds_TSC_MTP_AF12_retro")
art = Path(os.environ.get("MCGS_ARTIFACT_DIR", "probe_out")).resolve()
art.mkdir(parents=True, exist_ok=True)
VOXEL = (0.7, 0.7, 1.35)
CEN, HB = (157, 171, 46), (24, 24, 12)
ap = argparse.ArgumentParser()
ap.add_argument("--slices", type=int, nargs=3, default=[46, 149, 171], metavar=("TRA", "COR", "SAG"))
SL = tuple(ap.parse_args().slices)                    # transverse (SPE), coronal (RO), sagittal (PE)
gt = {c: np.abs(np.load(R / f"recon/gt_{c}_complex.npy")).astype(np.float32) for c in ("T1w", "T2s")}
lo = [c - h for c, h in zip(CEN, HB)]
box = tuple(slice(c - h, c + h) for c, h in zip(CEN, HB))
t1, t2 = gt["T1w"][box], gt["T2s"][box]
med1, med2 = float(np.median(t1)), float(np.median(t2))
print(f"box RO {lo[0]}..{lo[0] + 47}, PE {lo[1]}..{lo[1] + 47}, SPE {lo[2]}..{lo[2] + 23}; box median T1w {med1:.4g}, T2* {med2:.4g}")
out = {}
for frac in (0.5, 0.65):
    lab, n = label(t2 < frac * med2)
    print(f"\nT2* < {frac} x box median: {n} components (>= 4 voxels listed; volume coordinates RO, PE, SPE)")
    comps = []
    for i, sl in enumerate(find_objects(lab), 1):
        m = lab[sl] == i
        nv = int(m.sum())
        if nv < 4:
            continue
        idx = np.argwhere(lab == i)
        cen = idx.mean(0) + lo
        ext = [(int(s.start + o), int(s.stop - 1 + o)) for s, o in zip(sl, lo)]
        cuts = [("transverse", ext[2][0] <= SL[0] <= ext[2][1]), ("coronal", ext[0][0] <= SL[1] <= ext[0][1]),
                ("sagittal", ext[1][0] <= SL[2] <= ext[1][1])]
        mm = [(b - a + 1) * v for (a, b), v in zip(ext, VOXEL)]
        comps.append(dict(id=i, voxels=nv, volume_mm3=nv * float(np.prod(VOXEL)), centre=[round(float(v), 1) for v in cen],
                          extent=ext, extent_mm=[round(v, 1) for v in mm], t2s_min_over_med=float(t2[lab == i].min() / med2),
                          t1w_mean_over_med=float(t1[lab == i].mean() / med1), cut_by=[k for k, v in cuts if v]))
    comps.sort(key=lambda d: -d["voxels"])
    for d in comps:
        print(f"  #{d['id']:<3} {d['voxels']:>4} vox {d['volume_mm3']:6.1f} mm3  centre RO {d['centre'][0]} PE {d['centre'][1]} SPE {d['centre'][2]}"
              f"  extent RO {d['extent'][0]} PE {d['extent'][1]} SPE {d['extent'][2]}  = {d['extent_mm']} mm"
              f"  T2*min/med {d['t2s_min_over_med']:.2f}  T1w/med {d['t1w_mean_over_med']:.2f}  cut by {d['cut_by']}")
    out[str(frac)] = comps
(art / "probe_nodules.json").write_text(json.dumps(out, indent=1))

# the three drawn boxes with crop-pixel grids (display orientation of the figure: transverse as is, others transposed)
lab, _ = label(t2 < 0.5 * med2)
fig, axs = plt.subplots(3, 3, figsize=(21, 21))
for row, (axis, name, idx) in enumerate(((2, "Transverse", SL[0]), (0, "Coronal", SL[1]), (1, "Sagittal", SL[2]))):
    s = [slice(None)] * 3
    s[axis] = idx - lo[axis]
    s = tuple(s)
    D = (lambda x: x) if axis == 2 else (lambda x: x.T)
    ra, ca = {0: (2, 1), 1: (2, 0), 2: (0, 1)}[axis]
    asp = VOXEL[ra] / VOXEL[ca]
    for col, (img, ttl) in enumerate(((D(t1[s]), "T1w"), (D(t2[s]), "T2*"), (D(t2[s]), "T2* + voids (< 0.5 median)"))):
        a = axs[row, col]
        a.imshow(img, cmap="gray", vmin=0, vmax=float(np.quantile(img, 0.999)), aspect=asp, interpolation="nearest")
        if col == 2:
            L = D(lab[s])
            for i in np.unique(L[L > 0]):
                a.contour(L == i, levels=[0.5], colors="red", linewidths=1.2)
                yy, xx = np.nonzero(L == i)
                a.text(xx.mean() + 1.5, yy.mean(), str(int(i)), color="yellow", fontsize=13)
        a.set_xticks(range(0, img.shape[1], 4)); a.set_yticks(range(0, img.shape[0], 2 if axis != 2 else 4))
        a.grid(color="cyan", lw=0.3, alpha=0.5)
        a.set_title(f"{name} {idx} {ttl}  (crop x = {'PE' if ca == 1 else 'RO'} - {lo[ca]}, crop y = {'RO' if ra == 0 else 'SPE'} - {lo[ra]})", fontsize=11)
fig.tight_layout()
fig.savefig(art / "probe_nodules.png", dpi=110)
print("wrote", art / "probe_nodules.png")
print("DONE")
