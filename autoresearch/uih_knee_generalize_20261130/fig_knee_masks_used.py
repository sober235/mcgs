#!/usr/bin/env python
"""fig_knee_masks_used.py -- the masks the knee T1 + T2 AF12 reconstructions of one subject actually used (CPU, read only).

User, 2026-12-08 (session Ablation), after the review of mask_axes_check_all.py: "Alternatively, you could provide two
masks used in the early reconstruction for this knee data."

Two things were used as "the mask" in the knee study, and they are drawn side by side for T1 and T2, on the plane of the
two undersampled directions (k_y x k_z, the sagittal k-space plane; rows k_y, columns k_z, as panels c and f of
fig_knee_reference_image_kspace_mask.py):

  a, b  the sampling mask data/mask_af12_pe.npy, one file for both contrasts and for every method (the nine comparison
        methods read data/mask_af12_3d.h5 = this mask repeated along the readout; run_knee_arms.py). A mask point that
        lies outside the region the scanner acquired for the contrast carries no data (the k-space value there is 0).
  c, d  the set of phase-encode lines the Gaussian trainer fitted (GS-single and MC-GS): mask_fit = mask OR Z, where Z
        is the region the scanner did not acquire (data.*.known_zero with known_zero_support = data/support_<c>.npy);
        on Z the trainer fits the value 0. The comparison methods were not given Z.

c and d are not redrawn from an assumption: Z and mask_fit are computed here by the trainer's own functions
(paired_gs/data/known_zero.py of the trainer copy the MC-GS knee4 run used: known_zero_from_support, build_fit_tensors)
on the same k-space, mask and support files, and compared with (i) mask OR NOT support and (ii) the numbers the runs
recorded in their score files (n_sampled_lines, n_zero_lines, frac_z_used). Any mismatch stops the script.

  gpu.py run --cpu -- @python autoresearch/uih_knee_generalize_20261130/fig_knee_masks_used.py 15

Nature style, 600-dpi PNG + PDF + record JSON + SHA256SUMS in <output root>/gen/figures_kspace on amax (refuses to
overwrite), copies to MCGS_ARTIFACT_DIR. No clock value is read or written.
"""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(v, "8")
import h5py  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

os.nice(10)
args = sys.argv[1:]
SUFFIX = "_v1"
if "--suffix" in args:
    i = args.index("--suffix")
    SUFFIX = args[i + 1]
    del args[i:i + 2]
SI = int(args[0]) if args else 15
OUT = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_uih_knee_t1t2_20261125")
TOPIC = Path(f"/data0/congcong/code/GS/Results_20260908/KNEE_UIH_T1T2_AF12_S{SI:02d}")
FIGDIR = OUT / "gen/figures_kspace"
ART = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
NAME = f"knee_s{SI:02d}_t1t2_af12_masks_used_in_reconstruction{SUFFIX}"
TRAINER = {"MC-GS (knee4)": OUT / "trainer_k2t1", "GS-single": OUT / "trainer"}
RES = {"MC-GS (knee4)": OUT / f"trainer_k2t1/results_arc/knee_s{SI:02d}_k2s1fz_frozen_full_score.json",
       "GS-single T1": OUT / f"trainer/results_arc/knee_s{SI:02d}_gen_geo00875_single_T1_score.json",
       "GS-single T2": OUT / f"trainer/results_arc/knee_s{SI:02d}_gen_geo0_single_T2_score.json"}
SLOT = {"MC-GS (knee4)": {"T1": "plain", "T2": "contrast"}, "GS-single T1": {"T1": "plain"}, "GS-single T2": {"T2": "plain"}}
MM = 1 / 25.4
log = lambda *a: print(*a, flush=True)  # noqa: E731


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ---- the trainer's own mask code ---------------------------------------------------------------------------------
kz_sha = {n: sha(p / "paired_gs/data/known_zero.py") for n, p in TRAINER.items()}
sys.path.insert(0, str(TRAINER["MC-GS (knee4)"] / "paired_gs"))
from data.known_zero import build_fit_tensors, known_zero_from_support, load_support_map  # noqa: E402

rep = {"subject": f"S{SI:02d}", "plane": "rows k_y (head-foot), columns k_z (anterior-posterior); readout k_x fully sampled",
       "user_request": "Alternatively, you could provide two masks used in the early reconstruction for this knee data.",
       "known_zero_py_sha256": kz_sha, "known_zero_py_same_in_both_trainer_copies": len(set(kz_sha.values())) == 1,
       "files": {}, "contrasts": {}, "recorded_by_runs": {}}
with h5py.File(TOPIC / "data/mask_af12_3d.h5", "r") as f:
    mask3 = np.array(f["mask"]) > 0
m = np.load(TOPIC / "data/mask_af12_pe.npy") > 0
assert np.array_equal(mask3, np.broadcast_to(m, mask3.shape)), "the 3-D mask is not the PE mask repeated along X"
ny, nz = m.shape
for fn in ("mask_af12_pe.npy", "mask_af12_3d.h5", "support_T1.npy", "support_T2.npy"):
    rep["files"][fn] = sha(TOPIC / "data" / fn)
rep["mask"] = dict(plane_shape_yz=[ny, nz], sampled_points=int(m.sum()), same_file_for_T1_and_T2=True,
                   mask3d_equals_pe_mask_along_readout=True)
mt = torch.from_numpy(mask3.astype(np.float32))

scores = {n: json.load(open(p)) for n, p in RES.items()}
SUP, CEN = {}, {}
for c in ("T1", "T2"):
    with h5py.File(TOPIC / f"data/ksp_{c}.h5", "r") as f:
        k = np.array(f["kspace"])                                           # (C, X, Y, Z)
    assert k.shape[1:] == mask3.shape, (k.shape, mask3.shape)
    sup = np.load(TOPIC / f"data/support_{c}.npy") > 0
    assert sup.shape == m.shape
    a = np.abs(k)
    assert np.array_equal(a.max(axis=(0, 1)) > 0, sup), f"{c}: support map differs from the non-zero k-space lines"
    E3 = (a.astype(np.float64) ** 2).sum(0)
    del a
    cx, cy, cz = (int(v) for v in np.unravel_index(np.argmax(E3), E3.shape))
    del E3
    kt = torch.from_numpy(k)
    Z, info = known_zero_from_support(load_support_map(str(TOPIC / f"data/support_{c}.npy")), kt, mt, 0)
    mask_fit, k_dc, _, _ = build_fit_tensors(kt, mt, kt, Z, None)
    Zn, mf = Z.numpy().astype(bool), mask_fit.numpy() > 0.5
    assert (Zn == Zn[:1]).all() and (mf == mf[:1]).all(), f"{c}: the trainer's Z / mask_fit vary along the readout"
    z_pe, fit_pe = Zn[0], mf[0]
    assert np.array_equal(z_pe, ~sup), f"{c}: the trainer's Z is not the complement of the support map"
    assert np.array_equal(fit_pe, m | ~sup), f"{c}: the trainer's mask_fit is not mask OR NOT support"
    row = dict(kspace_centre_xyz=[cx, cy, cz], acquired_region_points=int(sup.sum()),
               acquired_region_fraction=float(sup.mean()), mask_points=int(m.sum()),
               mask_points_with_data=int((m & sup).sum()), mask_points_without_data=int((m & ~sup).sum()),
               trainer_n_sampled_lines=int(info.n_sampled_lines), trainer_n_zero_lines=int(info.n_zero_lines),
               trainer_frac_z_used=float(Z.float().mean()), known_zero_lines=int(z_pe.sum()),
               lines_fitted_by_gs=int(fit_pe.sum()), lines_fitted_by_gs_fraction=float(fit_pe.mean()),
               kspace_unchanged_by_zeroing_Z=bool(torch.equal(k_dc, kt)),
               trainer_Z_equals_not_support=True, trainer_mask_fit_equals_mask_or_not_support=True)
    assert row["trainer_n_sampled_lines"] == row["mask_points"] and row["trainer_n_zero_lines"] == row["mask_points_without_data"]
    assert row["lines_fitted_by_gs"] == row["mask_points_with_data"] + row["known_zero_lines"]
    for n, slots in SLOT.items():                                           # what the runs themselves recorded
        if c not in slots:
            continue
        ph = scores[n][slots[c]]["physics"]
        got = {q: ph[q] for q in ("known_zero", "ro_axis", "dc", "cuts", "n_sampled_lines", "n_zero_lines", "n_nonzero_in_z",
                                  "frac_z_used")}
        rep["recorded_by_runs"][f"{n} / {c}"] = got
        assert got["known_zero"] is True and got["cuts"] == {"source": "explicit_support"} and got["ro_axis"] == 0, (n, c, got)
        assert got["n_sampled_lines"] == row["trainer_n_sampled_lines"] and got["n_zero_lines"] == row["trainer_n_zero_lines"], (n, c, got)
        assert abs(got["frac_z_used"] - row["trainer_frac_z_used"]) < 1e-6 and list(got["dc"]) == [cx, cy, cz], (n, c, got)
    rep["contrasts"][c] = row
    SUP[c], CEN[c] = sup, (cy, cz)
    log(f"MASKS {c}: " + json.dumps(row))
    del k, kt, Z, mask_fit, k_dc, Zn, mf
e1, e2 = m & SUP["T1"], m & SUP["T2"]
rep["T1_vs_T2"] = dict(mask_points_with_data_both=int((e1 & e2).sum()), T1_only=int((e1 & ~e2).sum()), T2_only=int((e2 & ~e1).sum()),
                       fitted_lines_both=int(((m | ~SUP["T1"]) & (m | ~SUP["T2"])).sum()),
                       fitted_lines_T1_only=int(((m | ~SUP["T1"]) & ~(m | ~SUP["T2"])).sum()),
                       fitted_lines_T2_only=int(((m | ~SUP["T2"]) & ~(m | ~SUP["T1"])).sum()))
rep["comparison_methods"] = ("the nine comparison methods read data/mask_af12_3d.h5 (run_knee_arms.py: tc.MASK) and are not given Z; "
                             "that their zero-filled start equals the k-space this mask leaves is shown in "
                             "tables/mask_axes_check_all_s%02d.json (test A)" % SI)
log("RECORDED " + json.dumps(rep["recorded_by_runs"]))
log("T1_VS_T2 " + json.dumps(rep["T1_vs_T2"]))

# ---- figure ------------------------------------------------------------------------------------------------------
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 6.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42, "svg.fonttype": "none",
                     "mathtext.default": "regular"})
BLACK, WHITE, RED, BLUE = "#000000", "#FFFFFF", "#E64B35", "#4DBBD5"
CMAP = ListedColormap([BLACK, WHITE, RED, BLUE])
FW = 183 * MM
L, R, G1, G2, TOP, BOT = 0.50, 0.08, 0.38, 0.66, 0.46, 1.04
pw = (FW - L - R - 2 * G1 - G2) / 4
ph_ = pw * ny / nz
FH = TOP + ph_ + BOT
xs = [L, L + pw + G1, L + 2 * pw + G1 + G2, L + 3 * pw + 2 * G1 + G2]
fig = plt.figure(figsize=(FW, FH))
fmt = lambda n: f"{n:,}"  # noqa: E731
panels = []
for c in ("T1", "T2"):
    r = rep["contrasts"][c]
    panels.append((c, np.where(m & SUP[c], 1, np.where(m, 2, 0)),
                   f"{fmt(r['mask_points'])} mask points\n{fmt(r['mask_points_with_data'])} with data, {fmt(r['mask_points_without_data'])} without"))
for c in ("T1", "T2"):
    r = rep["contrasts"][c]
    panels.append((c, np.where(m & SUP[c], 1, np.where(~SUP[c], 3, 0)),
                   f"{fmt(r['lines_fitted_by_gs'])} lines fitted\n{fmt(r['mask_points_with_data'])} data + {fmt(r['known_zero_lines'])} zero"))
for i, (c, code, note) in enumerate(panels):
    ax = fig.add_axes([xs[i] / FW, BOT / FH, pw / FW, ph_ / FH])
    ax.imshow(code, cmap=CMAP, vmin=0, vmax=3, interpolation="nearest", origin="upper", aspect="auto")
    cy, cz = CEN[c]
    ax.set_xticks([0, cz, nz - 1])
    ax.set_yticks([0, cy, ny - 1])
    ax.tick_params(labelsize=6, pad=1.5)
    ax.set_xlabel(r"$k_z$ (anterior–posterior)", fontsize=6.5, labelpad=1.5)
    if i in (0, 2):
        ax.set_ylabel(r"$k_y$ (head–foot)", fontsize=6.5, labelpad=1.5)
    ax.text(0.0, 1.025, "abcd"[i], transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")
    ax.text(0.13, 1.03, c, transform=ax.transAxes, fontsize=7, va="bottom", ha="left")
    fig.text((xs[i] + pw / 2) / FW, (BOT - 0.36) / FH, note, fontsize=5.8, ha="center", va="top", linespacing=1.25)
for j, head in ((0, "Sampling mask (the same file for T1, T2 and every method)"),
                (2, "Lines fitted by GS-single and MC-GS: mask + region not acquired")):
    fig.text((xs[j] + xs[j + 1] + pw) / 2 / FW, (BOT + ph_ + 0.27) / FH, head, fontsize=7, ha="center", va="bottom")
LEG = {0: ((WHITE, "mask point with data"),
           (RED, "mask point outside the region acquired for this contrast: no data (value 0)"),
           (BLACK, "not sampled")),
       2: ((WHITE, "mask point with data: fitted to the measurement"),
           (BLUE, "region not acquired for this contrast: fitted as 0 (not given to the other methods)"),
           (BLACK, "not fitted"))}
for j, rows in LEG.items():
    for q, (col, txt) in enumerate(rows):
        y = 0.36 - 0.13 * q
        fig.patches.append(Rectangle((xs[j] / FW, (y - 0.035) / FH), 0.075 / FW, 0.075 / FH, transform=fig.transFigure,
                                     facecolor=col, edgecolor="black", linewidth=0.4))
        fig.text((xs[j] + 0.12) / FW, y / FH, txt, fontsize=5.8, ha="left", va="center")

FIGDIR.mkdir(parents=True, exist_ok=True)
files = [FIGDIR / f"{NAME}.png", FIGDIR / f"{NAME}.pdf", FIGDIR / f"{NAME}_record.json", FIGDIR / f"{NAME}_SHA256SUMS"]
assert not any(f.exists() for f in files), "refusing to overwrite an existing figure"
fig.savefig(files[0], dpi=600)
fig.savefig(files[1])
rep["figure"] = dict(name=NAME, width_mm=183, height_mm=round(FH / MM, 1), dpi=600,
                     panels={"a": "T1 sampling mask", "b": "T2 sampling mask", "c": "T1 lines fitted by the Gaussian trainer",
                             "d": "T2 lines fitted by the Gaussian trainer"},
                     colours={"white": "mask point with data", "red": "mask point without data", "blue": "known-zero region Z",
                              "black": "not sampled / not fitted"})
files[2].write_text(json.dumps(rep, indent=1))
files[3].write_text("".join(f"{sha(f)}  {f.name}\n" for f in files[:3]))
for f in files:
    shutil.copy2(f, ART / f.name)
log("PNG_SHA256", sha(files[0]))
log(f"FIG_KNEE_MASKS_USED_DONE S{SI:02d} {NAME}")
