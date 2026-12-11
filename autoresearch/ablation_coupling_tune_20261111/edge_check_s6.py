#!/usr/bin/env python3
"""edge_check_s6.py -- (CPU) edge check of the stage-6 keeper K9 on its saved volumes (program.md section 14,
finalisation). K9 keeps a negative forward directional-TV floor (-0.4: at strong T1 edges the weight turns negative
and FLAIR is pushed towards an edge), so look for halo or ringing at edges, as the knee study did
(uih_knee_tune2_20261202: error spectrum per radial frequency bin, crops).

Per task (AF16 t1flair, AF24 t1flair24) and contrast, for K9 (s6fin_full_vol), K7 (stage-5 volume rerun
s5fin_full_vol) and the registered single GS w/ reg (fw_<task>_nojoint_<C>):
  * error spectrum: mean squared error per radial frequency bin (8 bins, 0 = centre, 1 = Nyquist), head-masked
    error, same definition as the knee study's ssim_diag.py;
  * error by distance from the reference's strongest edges: edge voxels = top 5 % of |grad reference| inside the
    head; ring1 = 1-2 voxels outside them, ring2 = 3-4 voxels outside, flat = the rest of the head with |grad| below
    its median. A halo raises the ring error; ringing raises it too and makes the signed error alternate. Reported:
    mean |error| / max(reference) and mean signed error / max(reference) per band;
  * a PNG per task: for each figure plane (180 / 124 / 76) and contrast, a 64-voxel crop where the strongest edges
    are densest, reference / single GS / K7 / K9 and their absolute errors (error range [0, 0.1] of max, as in
    the ablation figures).
Analysis picture, not a paper figure. No clock value is read or written.

  gpu.py run --cpu -- @python autoresearch/ablation_coupling_tune_20261111/edge_check_s6.py
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, uniform_filter

A = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_framework_ablation_20261110")
ART = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
PLANES = (180, 124, 76)
ANAT = {0: "Transverse", 1: "Coronal", 2: "Sagittal"}
CROP = 64
ap = argparse.ArgumentParser()
ap.add_argument("--k9", default="s6fin_full_vol", help="run name of the K9 volumes (a code test may pass another run)")
ap.add_argument("--tasks", nargs="+", default=["t1flair", "t1flair24"])
ARGS = ap.parse_args()
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def spectrum(err, head, nb=8):
    e = np.where(head, err, 0.0)
    F = np.abs(np.fft.fftn(e)) ** 2
    fr = np.sqrt(sum(np.meshgrid(*[np.fft.fftfreq(s) ** 2 for s in e.shape], indexing="ij")[i] for i in range(3))) / 0.5
    idx = np.minimum((fr * nb).astype(int), nb - 1)
    tot = np.bincount(idx.ravel(), weights=F.ravel(), minlength=nb)
    return (tot / e.size / max(head.sum(), 1)).tolist()


out = {}
for task in ARGS.tasks:
    zk9 = np.load(A / "trainer_s5rev/results_arc" / f"tn_{task}_{ARGS.k9}_volumes.npz")
    zk7 = np.load(A / "trainer_s5rev/results_arc" / f"tn_{task}_s5fin_full_vol_volumes.npz")
    res = {}
    fig, ax = plt.subplots(6, 7, figsize=(21, 18))
    r = 0
    for C, suf in (("T1", "T1"), ("FLAIR", "FL")):
        zs = np.load(A / "trainer/results_arc" / f"fw_{task}_nojoint_{C}_volumes.npz")
        assert str(zs["contrast_name"]) == C
        g = zk9["gt" + suf].astype(np.float64)
        gmax = float(g.max())
        for k_, gg in (("K7", zk7["gt" + suf]), ("single", zs["gt"])):
            d = float(np.abs(gg.astype(np.float64) - g).max()) / gmax
            assert d < 1e-5, f"{task} {C}: reference of {k_} differs ({d:.2e} of max)"
        head = g > .05 * float(np.quantile(g, .999))
        gm = np.sqrt(sum(x ** 2 for x in np.gradient(g)))
        edge = head & (gm >= np.quantile(gm[head], .95))
        d2, d4 = binary_dilation(edge, iterations=2), binary_dilation(edge, iterations=4)
        bands = {"edge": edge, "ring1": d2 & ~edge & head, "ring2": d4 & ~d2 & head,
                 "flat": head & ~d4 & (gm <= np.median(gm[head]))}
        vols = {"single": zs["rec"].astype(np.float64), "K7": zk7["rec" + suf].astype(np.float64),
                "K9": zk9["rec" + suf].astype(np.float64)}
        rc = {}
        for m, v in vols.items():
            e = (v - g) / gmax
            rc[m] = dict(head_psnr_like=float(-10 * np.log10(np.mean(e[head] ** 2))),
                         spectrum=spectrum(e, head),
                         bands={b: dict(n=int(msk.sum()), mean_abs=float(np.abs(e[msk]).mean()),
                                        mean_signed=float(e[msk].mean())) for b, msk in bands.items()})
        for ref in ("single", "K7"):
            rc[f"K9_over_{ref}"] = dict(
                spectrum=[a / b for a, b in zip(rc["K9"]["spectrum"], rc[ref]["spectrum"])],
                bands={b: rc["K9"]["bands"][b]["mean_abs"] / rc[ref]["bands"][b]["mean_abs"] for b in bands})
        res[C] = rc
        print(f"{task} {C}: spectrum K9/single " + " ".join(f"{x:.3f}" for x in rc["K9_over_single"]["spectrum"]))
        print(f"{task} {C}: spectrum K9/K7     " + " ".join(f"{x:.3f}" for x in rc["K9_over_K7"]["spectrum"]))
        for ref in ("single", "K7"):
            print(f"{task} {C}: mean|err| K9/{ref} by band " + " ".join(
                f"{b} {rc[f'K9_over_{ref}']['bands'][b]:.3f}" for b in bands))
        print(f"{task} {C}: signed err by band (single / K7 / K9) " + "; ".join(
            f"{b} " + " / ".join(f"{rc[m]['bands'][b]['mean_signed']:+.5f}" for m in vols) for b in bands), flush=True)
        vmax = float(np.quantile(g, .999))
        for axis, idx in enumerate(PLANES):
            sl = [slice(None)] * 3
            sl[axis] = idx
            sl = tuple(sl)
            dens = uniform_filter(edge[sl].astype(float), size=CROP // 2, mode="constant")
            ci, cj = np.unravel_index(np.argmax(dens), dens.shape)
            h, w = dens.shape
            i0 = int(np.clip(ci - CROP // 2, 0, h - CROP)); j0 = int(np.clip(cj - CROP // 2, 0, w - CROP))
            cr = (slice(i0, i0 + CROP), slice(j0, j0 + CROP))
            panels = [("reference", g[sl][cr], "gray", 0, vmax)]
            panels += [(m, vols[m][sl][cr], "gray", 0, vmax) for m in vols]
            panels += [(f"|err| {m}", np.abs(vols[m][sl][cr] - g[sl][cr]) / gmax, "inferno", 0, 0.1) for m in vols]
            for c_, (lab, im, cm, lo, hi) in enumerate(panels):
                ax[r, c_].imshow(im, cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
                ax[r, c_].set_xticks([]); ax[r, c_].set_yticks([])
                ax[r, c_].set_title(f"{C} {ANAT[axis]} {idx}: {lab}" if c_ == 0 else lab, fontsize=8)
            res[C].setdefault("crops", []).append(dict(plane=f"{ANAT[axis]} {idx}", origin=[i0, j0], size=CROP))
            r += 1
    fig.suptitle(f"{task}: crops at the densest strongest edges; error range [0, 0.1] of max", fontsize=10)
    fig.tight_layout()
    fig.savefig(ART / f"edge_check_s6_{task}.png", dpi=110)
    plt.close(fig)
    out[task] = res
json.dump(dict(k9_run=ARGS.k9, tasks=out), open(ART / "edge_check_s6.json", "w"), indent=1)
print("EDGE CHECK DONE")
