#!/usr/bin/env python3
"""label_check.py -- (CPU, read-only) are T1 and T2 of a UIH knee subject mixed up anywhere between the source files
and the figures? (user, 2026-12-06, on the S15 figure: "Did you possibly mix up the contrast settings for the T1W and
T2W images of the knee?")

Two separate questions:
  A. the chain of labels inside this project: source file *_T1_mx3d* / *_T2_mx3d*  ->  topic reference (gtT1 = plain
     channel, gtFL = second channel of the joint trainer)  ->  figure rows "T1" / "T2". Checked by the correlation of
     the coil-combined source image (root sum of squares of the centred inverse FFT of the file's k-space) with the two
     references of the trainer volumes: the right pairing must be the higher one.
  B. what the files labelled T1 / T2 / PD look like: tissue classes (k-means on the log intensities, as
     contrast_check.py) and the voxels with the highest T2 / T1 ratio (in a T2-weighted image free fluid is bright,
     in a T1-weighted image it is dark). No TR / TE exists on the server, so B is evidence from the images only.
Writes label_check_S<NN>.json and label_check_S<NN>.png (same layers of every image, each divided by its own 99.5th
percentile, grey [0, 1]). Folder and file names with personal names are never printed: only the part of the file name
from the contrast tag on. No clock value is read or written.

  gpu.py run --cpu -- @python autoresearch/uih_knee_kspace_audit_20261125/label_check.py 15
"""
import glob
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage as nd
from scipy.cluster.vq import kmeans2

SI = int(sys.argv[1])
SRC_ROOT = "/data2/congcong/data/3D/3D_data20261112/kspace_csm/knee"
OUT = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_uih_knee_t1t2_20261125")
NPZ = OUT / f"trainer_k2t1/results_arc/knee_s{SI:02d}_k2s1fz_frozen_full_volumes.npz"
ART = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
log = lambda *a: print(*a, flush=True)


def rss(tag, sub):
    hit = sorted(glob.glob(sub + "/*_" + tag.lower() + "_mx3d*.mat"))      # the file names carry t1 / t2 / pd
    names = [os.path.basename(p)[os.path.basename(p).index("_" + tag.lower() + "_mx3d") + 1:] for p in hit]
    log(f"{tag}: {len(hit)} file(s) match *_{tag.lower()}_mx3d*.mat; name from the tag on: {names}")
    assert len(hit) == 1, (tag, len(hit))
    with h5py.File(hit[0], "r") as f:
        k = f["kspace"][()]                                   # (n0, C, n2, n3)
    if k.dtype.names:                                         # MATLAB v7.3 complex = compound (real, imag)
        k = k["real"] + 1j * k["imag"]
    k = np.transpose(k, (2, 0, 3, 1))                         # (X = n2, Y = n0, Z = n3, C), as prep_knee.py
    acc = np.zeros(k.shape[:3])
    for c in range(k.shape[3]):
        x = np.fft.fftshift(np.fft.ifftn(np.fft.ifftshift(k[..., c].astype(np.complex128)), norm="ortho"))
        acc += np.abs(x) ** 2
    return np.sqrt(acc)


def corr(a, b, m):
    return float(np.corrcoef(a[m], b[m])[0, 1])


def main():
    subs = sorted({os.path.dirname(p) for p in glob.glob(SRC_ROOT + "/**/*.mat", recursive=True)})
    sub = subs[SI - 1]
    src = {}
    for tag in ("T1", "T2", "PD"):
        try:
            src[tag] = rss(tag, sub)
            log(f"  {tag} grid {src[tag].shape}")
        except Exception as e:                                # a missing or unreadable file is reported, not hidden
            log(f"  {tag}: not usable ({type(e).__name__}: {e})")
    z = np.load(NPZ)
    ref = {"T1": z["gtT1"].astype(np.float64), "T2": z["gtFL"].astype(np.float64)}
    R = {"subject": f"S{SI:02d}", "trainer_volumes": str(NPZ), "grids": {t: list(v.shape) for t, v in src.items()},
         "reference_grid": list(ref["T1"].shape)}

    # ---- A. label chain: source image against the two references ----
    log("\nA. correlation of the source image (RSS) with the references of the trainer volumes (inside the tissue mask)")
    R["chain"] = {}
    for rname, r in ref.items():
        m = r > 0.05 * np.quantile(r, 0.999)
        row = {t: corr(v, r, m) for t, v in src.items() if v.shape == r.shape}
        R["chain"][f"reference_{rname}"] = row
        log(f"  figure row / reference '{rname}': " + "  ".join(f"source {t} r = {c:.4f}" for t, c in row.items())
            + f"   -> highest: source {max(row, key=row.get)}")
    R["chain_ok"] = all(max(R["chain"][f"reference_{t}"], key=R["chain"][f"reference_{t}"].get) == t for t in ref)
    log("  label chain consistent (reference T1 <- source T1, reference T2 <- source T2):", R["chain_ok"])

    # ---- B. what the contrasts look like ----
    same = [t for t in ("T1", "T2", "PD") if t in src and src[t].shape == src["T1"].shape]
    sm = {t: nd.uniform_filter(src[t], 3) for t in same}
    mask = np.ones(src["T1"].shape, bool)
    for t in same:
        mask &= sm[t] > 0.08 * np.quantile(sm[t], 0.999)
    rel = {t: sm[t] / np.median(sm[t][mask]) for t in same}
    L = np.stack([np.log(rel[t][mask]) for t in same], 1)
    log(f"\nB. tissue classes of the source images ({', '.join(same)}; k-means on the log intensities, 5 classes, "
        f"{int(mask.sum())} voxels); intensity relative to each image's own median")
    np.random.seed(0)
    cen, lab = kmeans2(L, 5, minit="++", seed=0)
    order = np.argsort(cen[:, same.index("T1")])
    R["classes"] = []
    log("    share  " + "  ".join(f"{t:>5}" for t in same) + "  |  T2/T1" + ("  T2/PD  T1/PD" if "PD" in same else ""))
    for i in order:
        v = {t: float(np.exp(cen[i, same.index(t)])) for t in same}
        row = {"share": float((lab == i).mean()), **v, "T2_over_T1": v["T2"] / v["T1"]}
        txt = f"    {row['share']:.3f}  " + "  ".join(f"{v[t]:5.2f}" for t in same) + f"  |  {row['T2_over_T1']:5.2f}"
        if "PD" in same:
            row.update(T2_over_PD=v["T2"] / v["PD"], T1_over_PD=v["T1"] / v["PD"])
            txt += f"  {row['T2_over_PD']:5.2f}  {row['T1_over_PD']:5.2f}"
        R["classes"].append(row)
        log(txt)
    R["log_corr"] = {f"{a}-{b}": float(np.corrcoef(np.log(rel[a][mask]), np.log(rel[b][mask]))[0, 1])
                     for i, a in enumerate(same) for b in same[i + 1:]}
    log("  log-intensity correlation: " + "  ".join(f"{k} {v:.3f}" for k, v in R["log_corr"].items()))
    ratio = np.where(mask, rel["T2"] / rel["T1"], np.nan)
    R["ratio_extremes"] = {}
    for name, sel in (("highest 1 % of T2/T1", ratio >= np.nanpercentile(ratio, 99)),
                      ("lowest 1 % of T2/T1", ratio <= np.nanpercentile(ratio, 1))):
        v = {t: float(np.median(rel[t][sel])) for t in same}
        R["ratio_extremes"][name] = v
        log(f"  voxels with the {name}: median intensity " + "  ".join(f"{t} {v[t]:.2f}" for t in same)
            + "  (relative to each image's median)")

    # ---- picture ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cx, cy, cz = (int(round(v)) for v in nd.center_of_mass(mask))
    cols = [(f"source file {t}", src[t]) for t in ("T1", "T2", "PD") if t in same] + \
           [("figure reference 'T1'", ref["T1"]), ("figure reference 'T2'", ref["T2"])]
    views = [("sagittal", lambda v: v[cx]), ("coronal", lambda v: v[:, :, cz].T), ("transverse", lambda v: v[:, cy, :].T)]
    f, ax = plt.subplots(3, len(cols) + 1, figsize=(3.0 * (len(cols) + 1), 9.6))
    for j, (name, v) in enumerate(cols):
        vv = v / np.quantile(v, 0.995)
        for i, (vn, fn) in enumerate(views):
            ax[i, j].imshow(fn(vv), cmap="gray", vmin=0, vmax=1)
            ax[i, j].set_title(f"{name}, {vn}", fontsize=8)
    lr = np.log2(np.where(mask, rel["T2"] / rel["T1"], 1.0))
    for i, (vn, fn) in enumerate(views):
        im = ax[i, -1].imshow(fn(lr), cmap="RdBu_r", vmin=-1.5, vmax=1.5)
        ax[i, -1].set_title(f"log2(source T2 / source T1), {vn}\n(red = brighter in T2)", fontsize=8)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    f.colorbar(im, ax=ax[:, -1], fraction=0.04)
    f.suptitle(f"UIH knee S{SI:02d}: source images by file label and the references the figures use "
               f"(each divided by its own 99.5th percentile)", fontsize=10)
    f.savefig(ART / f"label_check_S{SI:02d}.png", dpi=150, bbox_inches="tight")
    R["layers"] = {"sagittal_x": cx, "coronal_z": cz, "transverse_y": cy}
    (ART / f"label_check_S{SI:02d}.json").write_text(json.dumps(R, indent=1))
    log("LABEL_CHECK_DONE")


if __name__ == "__main__":
    main()
