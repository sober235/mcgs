#!/usr/bin/env python3
"""guide_probe.py -- (CPU) which kind of cross-contrast guidance would raise T2 SSIM? An offline look on S06.

Part 3 of knee tuning loop 2. ssim_diag.py showed that MC-GS loses T2 SSIM to GS-single in the bone-marrow texture,
where its T2 has less local variance. Before a training is spent, this script applies a few image operators to the
STORED S06 MC-GS volumes (generalisation study, loop-1 keeper, or --mc_npz) and scores the result with the
evaluator's head PSNR / SSIM. It is an analysis to choose the direction of a training prior; its outputs are not
results of any method and are not compared with the comparison methods. No held-out subject is read.

Operators on the regularised contrast p with the other contrast I as the guide (both MC-GS reconstructions):
  gf r eps a     blend (1 - a) p + a GF_I(p): the guided filter (local affine model of p in I, window (2r+1)^3)
  box r a        blend with the plain box mean (no guide): what smoothing alone does
  sharp s a      p + a (p - gaussian(p, s)): what more high-frequency content alone does
Reported for T2 guided by T1, and for T1 guided by T2 (control: the kept T2-guided dTV on T1 gained +0.175 dB, so
guidance in that direction should also show up here).
No clock value is read or written.

  gpu.py run --cpu -- @python autoresearch/uih_knee_tune2_20261202/guide_probe.py
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage.metrics import structural_similarity

OUT = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_uih_knee_t1t2_20261125")
RES = OUT / "trainer/results_arc"
ART = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
ap = argparse.ArgumentParser()
ap.add_argument("--mc_npz", default="trainer/results_arc/knee_s06_gen_keep_full_volumes.npz")
ap.add_argument("--label", default="")
A = ap.parse_args()
log = lambda *a: print(*a, flush=True)


def gf(p, I, r, eps):
    f = lambda v: ndimage.uniform_filter(v, 2 * r + 1, mode="reflect")
    mI, mp = f(I), f(p)
    a = (f(I * p) - mI * mp) / (f(I * I) - mI * mI + eps)
    b = mp - a * mI
    return f(a) * I + f(b)


def main():
    z = np.load(OUT / A.mc_npz)
    R = {"mc_npz": A.mc_npz}
    for c, key, okey, single in (("T2", "FL", "T1", "knee_s06_gen_geo0_single_T2_volumes.npz"),
                                 ("T1", "T1", "FL", "knee_s06_gen_geo00875_single_T1_volumes.npz")):
        g = z[f"gt{key}"].astype(np.float64)
        sc = float(np.percentile(g, 99.9))
        ref = (g / sc).astype(np.float32)
        head = ref > 0.05 * float(np.quantile(ref, 0.999))
        gmax = float(ref.max())
        p = z[f"rec{key}"].astype(np.float64) / sc
        go = z[f"gt{okey}"].astype(np.float64)
        I = z[f"rec{okey}"].astype(np.float64) / float(np.percentile(go, 99.9))

        def sco(v):
            v = v.astype(np.float32)
            _, sm = structural_similarity(v, ref, data_range=gmax, full=True)
            mse = float(((v.astype(np.float64) - ref.astype(np.float64))[head] ** 2).mean())
            return float(20 * np.log10(gmax) - 10 * np.log10(mse)), float(sm[head].mean())

        b0 = sco(p)
        gs = sco(np.load(RES / single)["rec"].astype(np.float64) / sc)
        rows = {"MC-GS": b0, "GS-single": gs}
        log(f"{c}: MC-GS {b0[0]:.3f} / {b0[1]:.4f} | GS-single {gs[0]:.3f} / {gs[1]:.4f} | the rows below are differences from MC-GS")
        ops = []
        for r in (1, 2, 3):
            for eps in (1e-5, 1e-4, 1e-3):
                q = gf(p, I, r, eps)
                for a in (0.25, 0.5, 1.0):
                    ops.append((f"gf r{r} eps{eps:g} a{a}", (1 - a) * p + a * q))
        for r in (1, 2):
            q = ndimage.uniform_filter(p, 2 * r + 1, mode="reflect")
            for a in (0.25, 0.5):
                ops.append((f"box r{r} a{a}", (1 - a) * p + a * q))
        for s in (0.7, 1.0, 1.5):
            hp = p - ndimage.gaussian_filter(p, s)
            for a in (0.1, 0.25, 0.5):
                ops.append((f"sharp s{s} a{a}", p + a * hp))
        # the guide's own detail, scaled by the local regression slope (what a local affine model would add)
        for r in (1, 2):
            f = lambda v: ndimage.uniform_filter(v, 2 * r + 1, mode="reflect")
            mI, mp = f(I), f(p)
            a_loc = f((f(I * p) - mI * mp) / (f(I * I) - mI * mI + 1e-4))
            for a in (0.25, 0.5):
                ops.append((f"addguide r{r} a{a}", p + a * (a_loc * (I - mI) - (p - mp))))
        for name, v in ops:
            s = sco(np.maximum(v, 0))
            rows[name] = s
            log(f"  {name:24s} PSNR {s[0] - b0[0]:+.3f}  SSIM {s[1] - b0[1]:+.4f}")
        R[c] = rows
    suf = f"_{A.label}" if A.label else ""
    (ART / f"guide_probe{suf}.json").write_text(json.dumps(R, indent=1))
    log("PROBE_DONE")


if __name__ == "__main__":
    main()
