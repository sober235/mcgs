#!/usr/bin/env python3
"""ssim_diag.py -- (CPU) where does MC-GS lose SSIM to GS-single on the development subject S06?

Part 3 of knee tuning loop 2 (user, 2026-12-04: "continue"): after frozen check 2 the only cells MC-GS loses on the
held-out subjects are T2 SSIM (to GS-single). This script only LOOKS at stored S06 volumes; it trains nothing and
touches no held-out subject. The reference is used for scoring only, as in the evaluator.

Pairs (S06, seed 42, volumes of the generalisation study, and any --mc run given):
  T2: MC-GS (gen_keep = loop-1 keeper, or --mc_npz)  against  GS-single T2 (gen_geo0)
  T1: MC-GS                                          against  GS-single T1 (gen_geo00875)   (control)
For each pair: the evaluator's SSIM (skimage, 7^3 uniform window, data_range max|GT|, mean over the head mask) and its
parts -- luminance l and contrast-structure cs -- recomputed with the same window; the local variance and covariance
ratios; the split of the SSIM difference over bins of the reference's local mean and local standard deviation; the
error spectrum in radial frequency bins. Writes ssim_diag[_<label>].json and a PNG of the SSIM difference map.
No clock value is read or written.

  gpu.py run --cpu -- @python autoresearch/uih_knee_tune2_20261202/ssim_diag.py
  gpu.py run --cpu -- @python autoresearch/uih_knee_tune2_20261202/ssim_diag.py --mc_npz trainer_k2t1/results_arc/X_full_volumes.npz --label X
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
ap.add_argument("--mc_npz", default="trainer/results_arc/knee_s06_gen_keep_full_volumes.npz", help="relative to the output root")
ap.add_argument("--label", default="")
A = ap.parse_args()
log = lambda *a: print(*a, flush=True)
WIN = 7


def parts(x, y, gmax):
    """luminance and contrast-structure maps with skimage's conventions (uniform window, sample covariance)"""
    x, y = x.astype(np.float64), y.astype(np.float64)
    f = lambda v: ndimage.uniform_filter(v, WIN, mode="reflect")
    n = WIN ** 3
    cn = n / (n - 1.0)
    ux, uy = f(x), f(y)
    vx, vy, vxy = cn * (f(x * x) - ux * ux), cn * (f(y * y) - uy * uy), cn * (f(x * y) - ux * uy)
    c1, c2 = (0.01 * gmax) ** 2, (0.03 * gmax) ** 2
    lum = (2 * ux * uy + c1) / (ux * ux + uy * uy + c1)
    cs = (2 * vxy + c2) / (vx + vy + c2)
    return dict(l=lum, cs=cs, ux=ux, uy=uy, vx=vx, vy=vy, vxy=vxy, c2=c2)


def spectrum(err, head, nb=8):
    """share of the error energy per radial frequency bin (0 = centre, 1 = Nyquist along the axes), head-masked error"""
    e = np.where(head, err, 0.0)
    F = np.abs(np.fft.fftn(e)) ** 2
    fr = np.sqrt(sum(np.meshgrid(*[np.fft.fftfreq(s) ** 2 for s in e.shape], indexing="ij")[i] for i in range(3))) / 0.5
    idx = np.minimum((fr * nb).astype(int), nb - 1)
    tot = np.bincount(idx.ravel(), weights=F.ravel(), minlength=nb)
    return (tot / e.size / max(head.sum(), 1)).tolist()            # mean squared error contributed by each bin


def pair(name, g, mc, gs):
    sc = float(np.percentile(g.astype(np.float64), 99.9))
    ref = (g.astype(np.float64) / sc).astype(np.float32)
    head = ref > 0.05 * float(np.quantile(ref, 0.999))
    gmax = float(ref.max())
    out = {"gmax": gmax, "head_frac": float(head.mean()), "c2": (0.03 * gmax) ** 2}
    maps = {}
    for lab, v in (("MC-GS", mc), ("GS-single", gs)):
        x = (v.astype(np.float64) / sc).astype(np.float32)
        _, sm = structural_similarity(x, ref, data_range=gmax, full=True)
        p = parts(x, ref, gmax)
        err = x.astype(np.float64) - ref.astype(np.float64)
        maps[lab] = dict(ssim=sm, err=err, **p)
        mse = float((err[head] ** 2).mean())
        out[lab] = {"head_ssim": float(sm[head].mean()), "head_psnr": float(20 * np.log10(gmax) - 10 * np.log10(mse)),
                    "mean_l": float(p["l"][head].mean()), "mean_cs": float(p["cs"][head].mean()),
                    "own_ssim": float((p["l"] * p["cs"])[head].mean()),
                    "var_ratio": float(p["vx"][head].sum() / p["vy"][head].sum()),        # recon variance / reference variance
                    "cov_ratio": float(p["vxy"][head].sum() / p["vy"][head].sum()),       # covariance / reference variance
                    "mean_ratio": float(p["ux"][head].sum() / p["uy"][head].sum()),
                    "err_spectrum": spectrum(err, head)}
    d = maps["MC-GS"]["ssim"] - maps["GS-single"]["ssim"]
    out["diff_head_ssim"] = float(d[head].mean())
    out["diff_mean_l"] = out["MC-GS"]["mean_l"] - out["GS-single"]["mean_l"]
    out["diff_mean_cs"] = out["MC-GS"]["mean_cs"] - out["GS-single"]["mean_cs"]
    out["err_corr"] = float(np.corrcoef(maps["MC-GS"]["err"][head], maps["GS-single"]["err"][head])[0, 1])
    uy, sy = maps["MC-GS"]["uy"], np.sqrt(np.maximum(maps["MC-GS"]["vy"], 0))
    for key, q in (("by_ref_local_mean", uy), ("by_ref_local_std", sy), ("by_ref_cv", sy / (uy + 1e-6))):
        edges = np.quantile(q[head], [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0])
        rows = []
        for i in range(10):
            m = head & (q >= edges[i]) & ((q <= edges[i + 1]) if i == 9 else (q < edges[i + 1]))
            rows.append({"lo": float(edges[i]), "hi": float(edges[i + 1]), "n": int(m.sum()),
                         "ssim_mc": float(maps["MC-GS"]["ssim"][m].mean()), "ssim_gs": float(maps["GS-single"]["ssim"][m].mean()),
                         "diff": float(d[m].mean()), "share_of_diff": float(d[m].sum() / head.sum()),
                         "var_ratio_mc": float(maps["MC-GS"]["vx"][m].sum() / maps["MC-GS"]["vy"][m].sum()),
                         "var_ratio_gs": float(maps["GS-single"]["vx"][m].sum() / maps["GS-single"]["vy"][m].sum()),
                         "cov_ratio_mc": float(maps["MC-GS"]["vxy"][m].sum() / maps["MC-GS"]["vy"][m].sum()),
                         "cov_ratio_gs": float(maps["GS-single"]["vxy"][m].sum() / maps["GS-single"]["vy"][m].sum()),
                         "mse_mc": float((maps["MC-GS"]["err"][m] ** 2).mean()), "mse_gs": float((maps["GS-single"]["err"][m] ** 2).mean())})
        out[key] = rows
    log(f"{name}: SSIM MC-GS {out['MC-GS']['head_ssim']:.4f} GS-single {out['GS-single']['head_ssim']:.4f} diff {out['diff_head_ssim']:+.4f} "
        f"| l {out['diff_mean_l']:+.5f} cs {out['diff_mean_cs']:+.5f} | PSNR {out['MC-GS']['head_psnr']:.3f} / {out['GS-single']['head_psnr']:.3f} "
        f"| var ratio {out['MC-GS']['var_ratio']:.4f} / {out['GS-single']['var_ratio']:.4f} | cov ratio {out['MC-GS']['cov_ratio']:.4f} / "
        f"{out['GS-single']['cov_ratio']:.4f} | err corr {out['err_corr']:.4f}")
    for key in ("by_ref_local_mean", "by_ref_local_std", "by_ref_cv"):
        log(f"  {key}: bin diff " + " ".join(f"{r['diff']:+.4f}" for r in out[key]))
        log(f"  {key}: share    " + " ".join(f"{r['share_of_diff']:+.5f}" for r in out[key]))
        log(f"  {key}: ssim gs  " + " ".join(f"{r['ssim_gs']:.3f}" for r in out[key]))
        log(f"  {key}: var mc/gs " + " ".join(f"{r['var_ratio_mc']:.3f}/{r['var_ratio_gs']:.3f}" for r in out[key]))
        log(f"  {key}: cov mc/gs " + " ".join(f"{r['cov_ratio_mc']:.3f}/{r['cov_ratio_gs']:.3f}" for r in out[key]))
        log(f"  {key}: mse mc/gs " + " ".join(f"{r['mse_mc'] / r['mse_gs']:.3f}" for r in out[key]))
    log("  err spectrum MC-GS / GS-single per radial bin: " + " ".join(
        f"{a / b:.3f}" for a, b in zip(out["MC-GS"]["err_spectrum"], out["GS-single"]["err_spectrum"])))
    log("  err spectrum GS-single (share): " + " ".join(f"{b / sum(out['GS-single']['err_spectrum']):.3f}" for b in out["GS-single"]["err_spectrum"]))
    return out, ref, d, head


def main():
    zm = np.load(OUT / A.mc_npz)
    zk = np.load(RES / "knee_s06_gen_keep_full_volumes.npz")
    R, fig = {"mc_npz": A.mc_npz}, {}
    for c, key, single in (("T2", "FL", "knee_s06_gen_geo0_single_T2_volumes.npz"),
                           ("T1", "T1", "knee_s06_gen_geo00875_single_T1_volumes.npz")):
        g = zk[f"gt{key}"].astype(np.float32)
        assert np.array_equal(zm[f"gt{key}"].astype(np.float32), g), f"{c}: the MC-GS run saw another reference"
        zs = np.load(RES / single)
        assert np.array_equal(zs["gt"].astype(np.float32), g), f"{c}: the GS-single run saw another reference"
        R[c], ref, d, head = pair(c, g, zm[f"rec{key}"], zs["rec"])
        fig[c] = (ref, d, head)
    suf = f"_{A.label}" if A.label else ""
    (ART / f"ssim_diag{suf}.json").write_text(json.dumps(R, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f, ax = plt.subplots(4, 3, figsize=(11, 14))
    for r, c in enumerate(("T2", "T1")):
        ref, d, head = fig[c]
        ds = ndimage.uniform_filter(np.where(head, d, 0.0), 5)
        for k in range(3):
            i = ref.shape[k] // 2
            sl = [slice(None)] * 3
            sl[k] = i
            ax[2 * r, k].imshow(ref[tuple(sl)].T, cmap="gray", vmin=0, vmax=1, origin="lower")
            ax[2 * r, k].set_title(f"{c} reference, axis {k} index {i}", fontsize=8)
            im = ax[2 * r + 1, k].imshow(ds[tuple(sl)].T, cmap="RdBu", vmin=-0.05, vmax=0.05, origin="lower")
            ax[2 * r + 1, k].set_title(f"{c} SSIM map: MC-GS minus GS-single (5-voxel mean; blue = MC-GS higher)", fontsize=7)
            for a in (ax[2 * r, k], ax[2 * r + 1, k]):
                a.set_xticks([]); a.set_yticks([])
        f.colorbar(im, ax=ax[2 * r + 1, :], fraction=0.02)
    f.savefig(ART / f"ssim_diag{suf}.png", dpi=110, bbox_inches="tight")
    log("DIAG_DONE")


if __name__ == "__main__":
    main()
