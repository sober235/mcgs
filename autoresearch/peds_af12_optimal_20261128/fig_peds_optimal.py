#!/usr/bin/env python3
"""fig_peds_optimal.py -- the pediatric TSC T1w + T2* AF12 figure of the paper (lesion planes transverse 46 / coronal 149 /
sagittal 171, user 2026-09-18) in the look of the "optimal result of the stage" figures of the other studies
(plain-scan / enhanced: ce_af12_rerun_20261112/figures/results_optimal; different masks:
diffmask_af16_masks_20261111/fig_masks_record_format.py --arrow_mode own).

Layout (the plain-scan / enhanced record format, as peds_af12_lead_fig_20261111/fig_peds_prepost_format.py)
  one figure for both contrasts; rows: transverse T1w, transverse T2*, coronal T1w, coronal T2*, sagittal T1w,
  sagittal T2*; under each image row a zoom row: per method the magnified box of the image (left) and the same box of
  the error map (right); GT column of the zoom row: GT box | sampling mask in that plane
  columns GT, ZF, CG-SENSE, CS-SENSE, Joint SENSE, L1-SPIRiT, ZS-SSDU, 3D-DIP, 3D-INR, MC-INR, GS-single, MC-GS

What the optimal look adds (user rules of 2026-11-22 ... 2026-11-26)
  error map inferno [0, 0.08] instead of jet [0, 0.1]
  panel text in the corner that clears the outlined box (--text_corner auto)
  red arrows ONLY in the magnified weighted-image box, never on the slice, never in the error map
    --arrow_mode lesion (default since 2026-11-29; user approved after the clinical check of version 1): the same
      arrows in all twelve panels of a row and in both contrasts, at the rim of the nodules (LESIONS) that the plane
      cuts. A patient figure marks the finding; an arrow at "the largest error" is read as "the lesion is here".
    --arrow_mode own (version 1): per panel the largest error of THAT panel's own error box (local mean over about
      5 x 5 mm), kept --arrow_inner_mm inside the head outline and --arrow_margin_mm inside the box frame; GT panel:
      the largest median error of the ten reconstructions.
    Either way the arrows are placed with the help of the reference and are for display only.
  --out_dir: a NEW server folder with the 600-dpi PNG, the PDF (vector text, panels at 600 dpi), the drawn slices
  (<stem>_data.npz), the record JSON, MANIFEST.json and this script as run

What stays this topic's own (Peds_TSC_MTP_AF12_retro)
  volumes: the registered arms (logs/summary.json; MC-GS = gs_joint_p5; GS-single = gs_single_p3f on T1w,
  gs_single_ar on T2*); anatomy: volume (RO 320, PE 304, SPE 104), axis 2 transverse, 0 coronal, 1 sagittal,
  voxels 0.7 x 0.7 x 1.35 mm, panels at true proportions; grey window: slice P99.9
  metric arithmetic: head = |GT| > 0.05 P99.9 of the volume, PSNR at max|GT|, 7x7 SSIM map averaged over the head
  pixels, head NMSE
  zoom box: 48 x 48 x 24 voxels = 33.6 x 33.6 x 32.4 mm (square on the page), centred between the two nodules
  (RO 157 / PE 171 / SPE 46, the centre of the paper figure's box)
  wording (2026-11-29): no side in the title -- the data carry no orientation record, so the patient's left / right
  is not known; "consistent with subependymal nodules" -- the lesions were not read by a radiologist

Check: every drawn PSNR (and SSIM where recorded) is compared with the topic's per-slice record
logs/find_slice_all_first_<c>.json and the script stops on a difference. Read-only on the topic. CPU only.
Neither GT nor any ROI enters a reconstruction.

  gpu.py run --cpu -- @python autoresearch/peds_af12_optimal_20261128/fig_peds_optimal.py [--out_dir NEW_FOLDER]
"""
import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--slices", type=int, nargs=3, default=[46, 149, 171], metavar=("TRA", "COR", "SAG"),
                help="transverse (SPE), coronal (RO), sagittal (PE); default: the paper's lesion planes")
ap.add_argument("--box", type=int, nargs=3, default=[48, 48, 24], metavar=("RO", "PE", "SPE"), help="zoom box extent in voxels")
ap.add_argument("--box_center", type=int, nargs=3, default=[157, 171, 46], metavar=("RO", "PE", "SPE"),
                help="centre of the zoom box (default: between the two nodules, as the paper figure); -1 = the slice index")
ap.add_argument("--what", default="planes through ventricular-wall nodules consistent with subependymal nodules",
                help="words after the slice numbers in the title (2026-11-29: no side -- the data carry no orientation "
                     "record, so patient left / right is not known; 'consistent with' -- the lesions were not read by a radiologist)")
ap.add_argument("--role", default="Pediatric case (16 y, tuberous sclerosis)", help="head of the title")
ap.add_argument("--err_vmax", type=float, default=0.08)
ap.add_argument("--err_cmap", default="inferno")
ap.add_argument("--brightness", type=float, default=1.0, help="display only: window top = slice P99.9 / brightness")
ap.add_argument("--text_corner", default="auto", choices=["tl", "auto"],
                help="corner of the panel text: auto = per row the first of tl, tr, bl, br that clears the outlined box")
ap.add_argument("--no_arrow", action="store_true")
ap.add_argument("--arrow_mode", default="lesion", choices=["lesion", "own"],
                help="lesion (default since 2026-11-29, user: a patient figure marks the lesion): the same arrows in all "
                     "twelve panels of a row, at the rim of every lesion of LESIONS that the plane cuts; own: per panel the "
                     "largest error of its own error box (the rule of the different-mask figure, version 1 of this figure)")
ap.add_argument("--arrow_len_mm", type=float, default=7.0, help="lesion mode: length of the arrow")
ap.add_argument("--arrow_color", default="#FF1A1A")
ap.add_argument("--arrow_inner_mm", type=float, default=19.6,
                help="the arrow keeps this distance from the head outline (19.6 mm = the 28 voxels of the different-mask figure)")
ap.add_argument("--arrow_margin_mm", type=float, default=5.6,
                help="the arrow keeps this distance from the box frame (5.6 mm = 8 pixels of the 48-pixel box)")
ap.add_argument("--arrow_smooth_mm", type=float, default=4.9, help="edge of the local-mean window of the error (4.9 mm = 7 pixels)")
ap.add_argument("--title_fs", type=float, default=22.0)
ap.add_argument("--png_dpi", type=int, default=200, help="resolution of the viewing PNG in MCGS_ARTIFACT_DIR")
ap.add_argument("--hi_dpi", type=int, default=600, help="resolution of the PNG and of the PDF panels in --out_dir")
ap.add_argument("--out_dir", help="a NEW server folder for the full-resolution set (PNG, PDF, data npz, record, manifest, script)")
ap.add_argument("--note", default="", help="free text for MANIFEST.json (who asked, local date)")
ap.add_argument("--sag_mask_rot", type=int, default=1, choices=[0, 1, 2, 3],
                help="quarter turns of the sampling-mask cell of the sagittal rows (user 2026-11-11: 1)")
ap.add_argument("--tag", default="", help="suffix of the output file name")
ap.add_argument("--mcgs_run", help="MC-GS column from a run of the tuning worktree (results_arc/<RUN>_volumes.npz, "
                "keys recT1 / recFL) instead of the registered gs_joint_p5, e.g. p6_f1_wfloor005 (tuning loop of "
                "2026-12-02). Its panel numbers are not in the topic's record; they are checked with --mcgs_expect")
ap.add_argument("--mcgs_base_run", default="p5_ptvp001c002_i8000",
                help="the run whose npz must equal the registered gs_joint_p5 files (proves the npz key mapping)")
ap.add_argument("--mcgs_expect", nargs="*", default=[], metavar="PLANE:IDX:CONTRAST:PSNR",
                help="PSNR of the MC-GS column from an independent source (tuning ledger / viz_keeper.py), "
                     "checked to the number of decimals given")
ap.add_argument("--mcgs_title", default="", help="MC-GS description at the end of the title (default: the stage-5 text)")
args = ap.parse_args()

import h5py  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy.ndimage import (binary_dilation, binary_fill_holes, binary_opening, distance_transform_edt,  # noqa: E402
                           uniform_filter)
from skimage.metrics import structural_similarity  # noqa: E402

os.nice(10)
R = Path("/data0/congcong/code/GS/Results_20260908/Peds_TSC_MTP_AF12_retro")
CONTRASTS = ("T1w", "T2s")
SHOW = {"T1w": "T1w", "T2s": "T2*"}
MCGS_KEY = "gs_joint_p5"
W_ARC = Path("/data0/congcong/code/GS/mcgs_peds_wt/results_arc")   # tuning worktree (read-only here)
NPZ_KEY = {"T1w": "recT1", "T2s": "recFL"}                         # the trainer names the second contrast FL
SINGLE_KEY = {"T1w": "gs_single_p3f", "T2s": "gs_single_ar"}
MC = "MC-GS"
PLANES = [(2, "Transverse"), (0, "Coronal"), (1, "Sagittal")]      # display order; this topic's axes
VOXEL = (0.7, 0.7, 1.35)                                           # mm along (RO, PE, SPE)
METRICS = ("psnr", "ssim", "nmse")
METRIC_COLOR = "#FFC23D"
ZC, ZLW = METRIC_COLOR, 2.2
ARROW = not args.no_arrow
log = lambda *a: print(*a, flush=True)
art = Path(os.environ.get("MCGS_ARTIFACT_DIR", "peds_optimal_out")).resolve()
art.mkdir(parents=True, exist_ok=True)
if args.out_dir:
    dest_hi = Path(args.out_dir)
    assert not dest_hi.exists() or not any(dest_hi.iterdir()), f"{dest_hi} exists and is not empty: not overwriting"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def D(x, axis):
    """this topic's display: transverse as the vendor exports it, the other two transposed (partition axis vertical)"""
    return x if axis == 2 else x.T


def slice_mm(axis):
    """voxel size (mm) along the two axes of a slice array taken at `axis` (volume orientation, before D)"""
    return [VOXEL[i] for i in range(3) if i != axis]


def disp_mm(axis):
    """voxel size (mm) along (rows, columns) of the displayed slice"""
    ra, ca = {0: (2, 1), 1: (2, 0), 2: (0, 1)}[axis]
    return VOXEL[ra], VOXEL[ca]


def phys(axis, shape):
    """(height, width) in mm of a displayed (rows, cols) extent"""
    rm, cm = disp_mm(axis)
    return shape[0] * rm, shape[1] * cm


# ---------------- the topic's per-slice record ----------------
J = {c: json.load(open(R / f"logs/find_slice_all_first_{c}.json")) for c in CONTRASTS}
for c in CONTRASTS:
    assert J[c]["key"] == MCGS_KEY, (c, J[c]["key"])
M = {c: {(e["plane"], e["idx"]): e for e in J[c]["slices"]} for c in CONTRASTS}
slices = list(args.slices)
log("slices (transverse, coronal, sagittal):", slices)

# ---------------- volumes: the registered arms, as the topic's figure script ----------------
summary = json.load(open(R / "logs/summary.json"))


def arms(c):
    rows = {r["method"]: r for r in summary if r["contrast"] == c}

    def lam_file(row_key, prefix):
        lam = rows[row_key]["lam"]
        hit = [p for p in R.glob(f"recon/{prefix}_lam*_{c}_complex.npy")
               if (m := re.fullmatch(re.escape(prefix) + r"_lam([0-9.]+)_" + c + r"_complex\.npy", p.name))
               and abs(float(m.group(1)) - float(lam)) < 1e-12]
        assert len(hit) == 1, f"{c} {row_key}: expected one volume at lambda {lam}, got {hit}"
        return hit[0]

    return [("zf", "ZF", R / f"recon/zf_{c}_complex.npy"),
            ("cgsense", "CG-SENSE", R / f"recon/cgsense_{c}_complex.npy"),
            ("cssense_o200", "CS-SENSE", lam_file("cssense_o200", "cssense_o200")),
            ("jcssense", "Joint SENSE", lam_file("jcssense", "jcssense_o200")),
            ("spirit", "L1-SPIRiT", R / f"recon/{rows['spirit']['src']}_{c}_complex.npy"),
            ("zsssdu", "ZS-SSDU", R / f"recon/zsssdu_{c}_complex.npy"),
            ("dip", "3D-DIP", R / f"recon/dip_{c}_complex.npy"),
            ("inr", "3D-INR", R / f"recon/inr_{c}_complex.npy"),
            ("mcinr", "MC-INR", R / f"recon/mcinr_{c}_complex.npy"),
            (SINGLE_KEY[c], "GS-single", R / f"recon/{SINGLE_KEY[c]}_{c}_mag.npy"),
            (args.mcgs_run, MC, W_ARC / f"{args.mcgs_run}_volumes.npz") if args.mcgs_run else
            (MCGS_KEY, MC, R / f"recon/{MCGS_KEY}_{c}_mag.npy")]


def load_mag(p, c):
    if p.suffix == ".npz":
        with np.load(p) as z:
            return np.abs(z[NPZ_KEY[c]]).astype(np.float32)
    return np.abs(np.load(p)).astype(np.float32)


ARMS = {c: arms(c) for c in CONTRASTS}
LABELS = [lab for _, lab, _ in ARMS["T1w"]]
assert LABELS == [lab for _, lab, _ in ARMS["T2s"]] and LABELS[-1] == MC
KEY = {c: {lab: key for key, lab, _ in ARMS[c]} for c in CONTRASTS}
gt, gmax, head, vol = {}, {}, {}, {c: {} for c in CONTRASTS}
record = dict(topic=str(R), format="plain-scan / enhanced record format (zoom rows, single bars) in the optimal look",
              mcgs_key=args.mcgs_run or MCGS_KEY, single_key=SINGLE_KEY,
              slices=dict(zip(("transverse", "coronal", "sagittal"), slices)),
              volumes={c: {} for c in CONTRASTS}, gt_sha256={}, rows=[])
if args.mcgs_run:      # the npz key mapping: the registered gs_joint_p5 files are the base run's npz volumes
    record["mcgs_mapping_check"] = {}
    for c in CONTRASTS:
        reg = np.abs(np.load(R / f"recon/{MCGS_KEY}_{c}_mag.npy")).astype(np.float32)
        d = float(np.abs(reg - load_mag(W_ARC / f"{args.mcgs_base_run}_volumes.npz", c)).max())
        assert d == 0.0, f"{c}: {args.mcgs_base_run} {NPZ_KEY[c]} differs from the registered {MCGS_KEY} by {d}"
        record["mcgs_mapping_check"][c] = dict(base_run=args.mcgs_base_run, npz_key=NPZ_KEY[c], max_abs_diff=d)
    log(f"npz key mapping checked: {args.mcgs_base_run} recT1 / recFL == registered {MCGS_KEY} T1w / T2s (max |diff| 0)")
for c in CONTRASTS:
    g = R / f"recon/gt_{c}_complex.npy"
    gt[c] = np.abs(np.load(g)).astype(np.float32)
    gmax[c] = float(gt[c].max())
    head[c] = gt[c] > 0.05 * float(np.quantile(gt[c], 0.999))
    record["gt_sha256"][c] = sha(g)
    for key, lab, p in ARMS[c]:
        assert p.exists(), f"missing volume {p}"
        vol[c][lab] = load_mag(p, c)
        assert vol[c][lab].shape == gt[c].shape, (c, lab, vol[c][lab].shape)
        record["volumes"][c][lab] = dict(key=key, path=str(p), sha256=sha(p))
SHAPE = gt["T1w"].shape
assert gt["T2s"].shape == SHAPE
log("volumes loaded and hashed:", SHAPE)

with h5py.File(R / "data/mask_af12_3d.h5", "r") as f:               # the sampling pattern Omega
    mask3 = np.array(f["mask"]) > 0
assert mask3.shape == SHAPE and np.all(mask3 == mask3[:1]), "expected a 3-D mask, readout (axis 0) fully sampled"
dens = uniform_filter(mask3[0].astype(float), size=9, mode="constant")
kcen = (mask3.shape[0] // 2, *(int(v) for v in np.unravel_index(np.argmax(dens), dens.shape)))
NPL, NSAMP = mask3.shape[1] * mask3.shape[2], int(mask3[0].sum())
AF = NPL / NSAMP
DISK = np.hypot(*np.mgrid[-6:7, -6:7]) <= 6


def head_region(m):
    """display region of the error maps: filled head without thin protrusions + 2-px rim (house rule)"""
    return binary_dilation(binary_fill_holes(binary_opening(binary_fill_holes(m), structure=DISK)), iterations=2)


def plane_metrics(rec, truth, mask, gm):
    t, v = truth.astype(np.float64), rec.astype(np.float64)
    _, smap = structural_similarity(t, v, data_range=gm, full=True, win_size=7)
    e = v[mask] - t[mask]
    return {"psnr": float(20 * np.log10(gm) - 10 * np.log10(float((e * e).mean()))),
            "ssim": float(smap[mask].mean()),
            "nmse": float((e * e).sum() / (t[mask] ** 2).sum())}


# ---------------- zoom box, in volume coordinates ----------------
_tra, _cor, _sag = slices
cen = [v if v >= 0 else d for v, d in zip(args.box_center, (_cor, _sag, _tra))]
hb = [v // 2 for v in args.box]
for name, c0, h_, idx, n in zip(("RO", "PE", "SPE"), cen, hb, (_cor, _sag, _tra), SHAPE):
    assert 0 <= c0 - h_ and c0 + h_ <= n, f"the zoom box leaves the volume along {name}"
    assert c0 - h_ <= idx < c0 + h_, f"the {name} slice {idx} misses the zoom box {c0 - h_}..{c0 + h_ - 1}"
BOX = np.zeros(SHAPE, bool)
BOX[cen[0] - hb[0]:cen[0] + hb[0], cen[1] - hb[1]:cen[1] + hb[1], cen[2] - hb[2]:cen[2] + hb[2]] = True
BOX_MM = [2 * h_ * v for h_, v in zip(hb, VOXEL)]
record["zoom_box"] = dict(centre_ro_pe_spe=cen, extent_voxels=[2 * h_ for h_ in hb], extent_mm=BOX_MM)

# ---------------- rows ----------------
TOL = {"psnr": 1e-6, "ssim": 1e-7}
rows, checked, maxdiff = [], 0, {"psnr": 0.0, "ssim": 0.0}
for (axis, pname), idx in zip(PLANES, slices):
    sl = [slice(None)] * 3; sl[axis] = idx; sl = tuple(sl)
    bm = D(BOX[sl], axis)
    rr, cc = np.nonzero(bm)
    zoom = dict(x0=int(cc.min()), y0=int(rr.min()), w=int(cc.max() - cc.min() + 1), h=int(rr.max() - rr.min() + 1))
    for c in CONTRASTS:
        g2, m2 = gt[c][sl], head[c][sl]
        num = {lab: plane_metrics(vol[c][lab][sl], g2, m2, gmax[c]) for lab in LABELS}
        e = M[c].get((pname.lower(), idx))
        assert e is not None, f"{pname} {idx} {c}: not in the topic's per-slice record"
        for lab in LABELS[1:]:                       # ZF is not in the record
            if lab == MC and args.mcgs_run:          # a tuning run is not in the record: --mcgs_expect checks it
                continue
            for m in ("psnr", "ssim"):
                ref = (e.get(m) or {}).get(KEY[c][lab])
                if ref is None:
                    continue
                d = abs(num[lab][m] - ref)
                maxdiff[m] = max(maxdiff[m], d); checked += 1
                assert d <= TOL[m], f"{pname} {idx} {c} {lab} {m}: drawn {num[lab][m]} vs recorded {ref}"
        best = {m: (min if m == "nmse" else max)(LABELS, key=lambda lab: num[lab][m]) for m in METRICS}
        margin, runner = {}, {}
        for m in METRICS:
            opp = {lab: num[lab][m] for lab in LABELS[:-1]}
            runner[m] = (min if m == "nmse" else max)(opp, key=opp.get)
            margin[m] = (opp[runner[m]] - num[MC][m]) if m == "nmse" else (num[MC][m] - opp[runner[m]])
        rows.append(dict(axis=axis, pname=pname, idx=idx, c=c, sl=sl, g2=g2, m2=m2, emask=head_region(m2), num=num,
                         best=best, margin=margin, runner=runner, zoom=zoom, vmax=float(np.quantile(g2, 0.999)),
                         med=float(np.median(g2[m2]))))
log(f"{checked} panel numbers match logs/find_slice_all_first_*.json (max |diff| PSNR {maxdiff['psnr']:.2e} dB, SSIM {maxdiff['ssim']:.2e})")
record["check"] = dict(n_compared=checked, max_abs_diff=maxdiff, tolerance=TOL)
if args.mcgs_run:
    record["mcgs_expect_check"] = []
    for s in args.mcgs_expect:
        pl, ix, c, val = s.split(":")
        r = [r for r in rows if r["pname"].lower() == pl.lower() and r["idx"] == int(ix) and r["c"] == c]
        assert len(r) == 1, f"--mcgs_expect {s}: no such drawn row"
        got, nd = r[0]["num"][MC]["psnr"], len(val.split(".")[1]) if "." in val else 0
        assert abs(got - float(val)) <= 0.5 * 10 ** -nd + 1e-9, f"--mcgs_expect {s}: drawn {got}"
        record["mcgs_expect_check"].append(dict(expect=s, drawn=got))
        log(f"MC-GS {pl} {ix} {c}: drawn {got:.6f} dB matches the independent value {val}")
    assert args.mcgs_expect, "--mcgs_run needs at least one --mcgs_expect value"

for c in CONTRASTS:      # house grey windows: slice P99.9; the sagittal row at the other planes' in-head median level
    other = [r["med"] / r["vmax"] for r in rows if r["c"] == c and r["axis"] != 1]
    for r in rows:
        if r["c"] == c and r["axis"] == 1 and other:
            r["vmax"] = r["med"] / float(np.mean(other))
for r in rows:
    r["vmax"] /= args.brightness


def crop(img, z):
    return img[z["y0"]:z["y0"] + z["h"], z["x0"]:z["x0"] + z["w"]]


# ---------------- arrows: per panel, the largest local-mean error of its own error box ----------------
def odd(n):
    n = int(round(n))
    return max(3, n if n % 2 else n - 1)


# The two T2* signal voids at the wall of the lateral ventricle inside the zoom box (probe_nodules.py: components of
# T2* < 0.5 x the box median in the reference; centre and extent in volume voxels RO, PE, SPE). Visual, not a
# radiological reading. A: ring on T1w + round void on T2*, 40 mm3. B: void of 32 mm3 without a T1w ring. A plane
# cuts a lesion if its index lies inside the lesion's extent along the plane's axis:
#   planes 46 / 149 / 171 (version 2, the paper's set): transverse A + B, coronal B, sagittal B
#   planes 46 / 166 / 174 (version 3, user 2026-11-30: through nodule A): transverse A + B, coronal A, sagittal A + B
# Per plane: the direction of the arrow tail seen from the lesion centre (degrees on the page, 0 = right, 90 = up)
# and the distance from the centre at which the arrow head stops (the rim).
LESIONS = [
    dict(name="A", centre=(165.6, 173.9, 46.5), extent=((163, 169), (172, 178), (45, 48)),
         arrows={"Transverse": dict(tail_deg=-40.0, rim_mm=3.2), "Coronal": dict(tail_deg=60.0, rim_mm=3.2),
                 "Sagittal": dict(tail_deg=90.0, rim_mm=3.2)}),
    dict(name="B", centre=(147.7, 172.8, 44.7), extent=((143, 150), (168, 176), (44, 46)),
         arrows={"Transverse": dict(tail_deg=135.0, rim_mm=1.8), "Coronal": dict(tail_deg=105.0, rim_mm=2.3),
                 "Sagittal": dict(tail_deg=90.0, rim_mm=2.2)}),
]

if ARROW and args.arrow_mode == "lesion":
    # the same arrows in every panel of a row: head at the rim of each lesion the plane cuts
    record["arrows"] = []
    for r in rows:
        axis, z = r["axis"], r["zoom"]
        ra, ca = {0: (2, 1), 1: (2, 0), 2: (0, 1)}[axis]             # volume axes along displayed rows, columns
        bh_mm, bw_mm = phys(axis, (z["h"], z["w"]))
        r["arrow_lesion"] = []
        for L in LESIONS:
            if not L["extent"][axis][0] <= r["idx"] <= L["extent"][axis][1]:
                continue                                              # this plane does not cut the lesion
            spec, p3 = L["arrows"][r["pname"]], L["centre"]
            fx, fy = (p3[ca] - z["x0"] + 0.5) / z["w"], 1 - (p3[ra] - z["y0"] + 0.5) / z["h"]
            u = np.array([np.cos(np.deg2rad(spec["tail_deg"])), np.sin(np.deg2rad(spec["tail_deg"]))])
            tip = (fx + u[0] * spec["rim_mm"] / bw_mm, fy + u[1] * spec["rim_mm"] / bh_mm)
            far = spec["rim_mm"] + args.arrow_len_mm
            tail = (fx + u[0] * far / bw_mm, fy + u[1] * far / bh_mm)
            assert all(0.03 <= v <= 0.97 for v in (*tip, *tail)), f"{r['pname']}: the arrow at lesion {L['name']} leaves the box (tip {tip}, tail {tail})"
            r["arrow_lesion"].append((tip, tail))
            if r["c"] == CONTRASTS[0]:
                record["arrows"].append(dict(plane=r["pname"], index=r["idx"], lesion=L["name"], centre_ro_pe_spe=list(p3),
                                             centre_crop_xy=[p3[ca] - z["x0"], p3[ra] - z["y0"]], **spec,
                                             tip_axes_fraction=list(tip), tail_axes_fraction=list(tail)))
        assert r["arrow_lesion"], f"{r['pname']} {r['idx']}: no lesion of LESIONS is cut by this plane"
        if r["c"] == CONTRASTS[0]:
            cut_ = [L["name"] for L in LESIONS if L["extent"][axis][0] <= r["idx"] <= L["extent"][axis][1]]
            log(f"  arrows {r['pname']:<10} {r['idx']}: lesion(s) {' + '.join(cut_)}, the same in all panels of both contrasts")
    record["arrow_rule"] = dict(mode="lesion", on="zoom", lesions=LESIONS, arrow_len_mm=args.arrow_len_mm,
                                note="positions read from the reference volumes (T2* signal voids at the ventricular wall, "
                                     "probe_nodules.py); visual, not a radiological reading; for display only")
if ARROW and args.arrow_mode == "own":
    record["arrows"] = []
    for r in rows:
        axis, z, c = r["axis"], r["zoom"], r["c"]
        size = [odd(args.arrow_smooth_mm / mm) for mm in slice_mm(axis)]
        sm = {lab: uniform_filter(np.abs(vol[c][lab][r["sl"]] - r["g2"]) / gmax[c] * r["emask"], size=size, mode="nearest")
              for lab in LABELS}
        filled = binary_fill_holes(r["m2"])
        inner = distance_transform_edt(filled, sampling=slice_mm(axis)) >= args.arrow_inner_mm
        mr, mc_ = (max(1, int(round(args.arrow_margin_mm / mm))) for mm in disp_mm(axis))
        inner_box = crop(D(inner, axis), z).astype(bool)
        if not inner_box[mr:-mr, mc_:-mc_].any():
            log(f"  {r['pname']} {c}: no point of the box is {args.arrow_inner_mm} mm inside the head outline; using the filled head")
            inner_box = crop(D(filled, axis), z).astype(bool)
        assert inner_box[mr:-mr, mc_:-mc_].any(), f"{r['pname']} {c}: no arrow candidate in the box"

        def box_peak(x):
            s_ = crop(D(x, axis), z).astype(np.float64).copy()
            s_[:mr] = s_[-mr:] = -np.inf; s_[:, :mc_] = s_[:, -mc_:] = -np.inf
            s_[~inner_box] = -np.inf
            y_, x_ = np.unravel_index(np.argmax(s_), s_.shape)
            return (int(x_), int(y_)), float(s_[y_, x_])

        r["arrow_own"] = {lab: box_peak(sm[lab]) for lab in LABELS}
        r["arrow_gt"] = box_peak(np.median([sm[lab] for lab in LABELS if lab != "ZF"], axis=0))
        log(f"  arrows {r['pname']:<10} {SHOW[c]:<3} (crop x, y; local-mean error): GT {r['arrow_gt'][0]} {r['arrow_gt'][1]:.4f}; "
            + "; ".join(f"{lab} {p_} {e_:.4f}" for lab, (p_, e_) in r["arrow_own"].items()))
        record["arrows"].append(dict(plane=r["pname"], contrast=c, smooth_window_px=size, margin_px_rows_cols=[mr, mc_],
                                     gt_panel=dict(crop_xy=r["arrow_gt"][0], median_error=r["arrow_gt"][1]),
                                     per_panel={lab: dict(crop_xy=p_, local_mean_error=e_) for lab, (p_, e_) in r["arrow_own"].items()}))
    record["arrow_rule"] = dict(mode="own", on="zoom", inner_mm=args.arrow_inner_mm, margin_mm=args.arrow_margin_mm,
                                smooth_mm=args.arrow_smooth_mm)
record["error_display"] = dict(vmax=args.err_vmax, cmap=args.err_cmap)

# ---------------- figure (geometry of the record format: zoom rows, single bars) ----------------
ncol = len(LABELS) + 1
pw, gap, zgap = 2.6, 0.025, 0.02
CBTRIM, cbpad, cbw, cbroom = 0.10, 0.06, 0.13, 0.95
half = (pw - zgap) / 2
hs, ehs = [], []
for r in rows:
    H, W = phys(r["axis"], D(r["g2"], r["axis"]).shape)
    hs.append(pw * H / W)
    bh, bw = phys(r["axis"], (r["zoom"]["h"], r["zoom"]["w"]))
    ehs.append(half * bh / bw)                     # the magnified box keeps its true proportions
fw = ncol * pw + (ncol - 1) * gap + cbpad + cbw + cbroom

t_, c_, s_ = slices
TITLE = (f"{args.role}: T1w + T2*, acceleration factor {AF:.0f}   --   Transverse {t_} / Coronal {c_} / Sagittal {s_}"
         + (f" ({args.what})" if args.what else "")
         + f"   --   MC-GS = {args.mcgs_title or MCGS_KEY + ' (stage 5: phase TV, 8000 it.)'}")
win = "slice P99.9" + (f" / {args.brightness:g}" if args.brightness != 1 else "")
CAP = ["head-masked slice PSNR / SSIM (7x7 window) / NMSE in each panel = computed from the topic's registered volumes"
       + (f" (MC-GS: tuning run {args.mcgs_run}, seed 42, not a registered arm)" if args.mcgs_run else "")
       + ", the best of each row in bold" + ("; text placed in a panel corner clear of the outlined box" if args.text_corner == "auto" else ""),
       f"error |recon - GT| / max(GT), {args.err_cmap} [0, {args.err_vmax:g}], inside the head only",
       "row under each image row: left = the magnified box of the image, right = the same box of the error map; "
       "GT column: GT box | sampling mask in that plane (k-space"
       + (f", sagittal turned {90 * args.sag_mask_rot} deg)" if args.sag_mask_rot else ")") + ", the same mask for T1w and T2*",
       f"in every panel, the {BOX_MM[0]:.1f} x {BOX_MM[1]:.1f} x {BOX_MM[2]:.1f} mm box ({2 * hb[0]} x {2 * hb[1]} x {2 * hb[2]} voxels) "
       f"centred at RO {cen[0]} / PE {cen[1]} / SPE {cen[2]} is outlined on the slice and magnified in the row below",
       f"grey bar: intensity as a fraction of each row's own window ({win})"]
if ARROW and args.arrow_mode == "lesion":
    CAP.append("red arrows in the magnified image boxes: the nodules at the ventricular wall (T2* signal voids; appearance "
               "consistent with calcified subependymal nodules -- visual, not a radiological reading), at the same position "
               "in all twelve panels of a row and in both contrasts; positions taken from the reference, for display only")
if ARROW and args.arrow_mode == "own":
    CAP.append(f"red arrow in each magnified image box: the largest error of that panel's own error box (local mean over about "
               f"{args.arrow_smooth_mm:g} mm), at least {args.arrow_inner_mm:g} mm inside the head outline and {args.arrow_margin_mm:g} mm "
               "inside the box; GT panel: the largest median error of the ten reconstructions; chosen against GT, for display only")


def wrap(parts, width_in, fs):
    """join caption parts with ';   ' and break lines so that none is wider than the figure"""
    meas = plt.figure(figsize=(1, 1)); rend = meas.canvas.get_renderer()
    lines, cur = [], ""
    for p in parts:
        trial = (cur + ";   " + p) if cur else p
        if cur and meas.text(0, 0, trial, fontsize=fs).get_window_extent(rend).width > 0.97 * width_in * 100.0:
            lines.append(cur); cur = p
        else:
            cur = trial
    plt.close(meas)
    return lines + [cur]


cap_lines = wrap(CAP, fw, 11)
cap_y = 0.10 + 13 * 1.35 / 72 + 0.06
top_in = cap_y + len(cap_lines) * 11 * 1.32 / 72 + 0.10 + (args.title_fs * 1.2 + 4) / 72
fh = top_in + sum(hs) + sum(ehs) + (2 * len(rows) - 1) * gap + 0.16
fig = plt.figure(figsize=(fw, fh))


def zframe(a):
    for sp in a.spines.values():
        sp.set_visible(True); sp.set_edgecolor(ZC); sp.set_linewidth(ZLW)


def axes_at(x0, y0, w, hh):
    a = fig.add_axes([x0 / fw, 1 - (y0 + hh) / fh, w / fw, hh / fh])
    a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values():
        sp.set_visible(False)
    return a


def label(a, text, bold=False, line=0, fs=12, hh=None, color="white", corner="tl", nlines=1):
    """one text line in a panel corner; line 0 is the top line of the block in every corner"""
    k_ = line if corner[0] == "t" else nlines - 1 - line
    dy = k_ * fs * 1.28 / 72 / hh if k_ else 0.0
    t = a.text(0.025 if corner[1] == "l" else 0.975, 0.975 - dy if corner[0] == "t" else 0.025 + dy, text,
               transform=a.transAxes, ha="left" if corner[1] == "l" else "right",
               va="top" if corner[0] == "t" else "bottom", color=color, fontsize=fs,
               fontweight="bold" if bold else "normal")
    t.set_path_effects([pe.withStroke(linewidth=2.5, foreground="black")])
    return t


def text_corner(a, r, h):
    """--text_corner auto: the first corner (tl, tr, bl, br) where the row label of the GT panel and the widest
    PSNR / SSIM / NMSE block of the row (drawn bold) clear the outlined box by 3 pt; if none does, the corner with the
    least overlap. All panels of a row have the size of this one, so the corner holds along the row."""
    if args.text_corner == "tl":
        return "tl"
    rend = fig.canvas.get_renderer()
    z = r["zoom"]
    bb = a.transData.transform(np.array([[z["x0"] - 0.5, z["y0"] - 0.5], [z["x0"] + z["w"] - 0.5, z["y0"] + z["h"] - 0.5]]))
    pad = 3 * fig.dpi / 72
    bx0, by0 = bb.min(0) - pad
    bx1, by1 = bb.max(0) + pad
    nums = [(f"{n['psnr']:.2f} dB", f"SSIM {n['ssim']:.4f}", f"NMSE {n['nmse']:.5f}") for n in r["num"].values()]
    blocks = [((r["pname"], SHOW[r["c"]]), 13), (max(nums, key=lambda t: max(map(len, t))), 10.5)]
    cost = {}
    for cn in ("tl", "tr", "bl", "br"):
        ov = 0.0
        for lines, fs in blocks:
            for i, txt in enumerate(lines):
                t = label(a, txt, bold=True, line=i, fs=fs, hh=h, corner=cn, nlines=len(lines))
                e = t.get_window_extent(renderer=rend)
                t.remove()
                ov += max(0.0, min(e.x1, bx1) - max(e.x0, bx0)) * max(0.0, min(e.y1, by1) - max(e.y0, by0))
        if ov == 0.0:
            return cn
        cost[cn] = ov
    return min(cost, key=cost.get)


def outline(a, z):
    a.add_patch(Rectangle((z["x0"] - 0.5, z["y0"] - 0.5), z["w"], z["h"], fill=False, ec=ZC, lw=ZLW))


def arrow_at(a, pt, z):
    """an arrow whose head sits at pt (crop pixel x, y) of a magnified box; the tail points towards the box centre"""
    fx, fy = (pt[0] + 0.5) / z["w"], 1 - (pt[1] + 0.5) / z["h"]
    v = np.array([0.5 - fx, 0.5 - fy])
    n = float(np.hypot(*v))
    v = v / n * 0.27 if n > 0.08 else np.array([0.19, 0.19])
    a.annotate("", xy=(fx, fy), xytext=(fx + v[0], fy + v[1]), xycoords="axes fraction", textcoords="axes fraction",
               arrowprops=dict(arrowstyle="-|>", color=args.arrow_color, lw=1.8, mutation_scale=13, shrinkA=0, shrinkB=1))


def panel_arrows(a, r, lab, z):
    """the arrows of one magnified image box (lab None = the GT panel)"""
    if not ARROW:
        return
    if args.arrow_mode == "own":
        arrow_at(a, (r["arrow_gt"] if lab is None else r["arrow_own"][lab])[0], z)
        return
    for tip, tail in r["arrow_lesion"]:
        a.annotate("", xy=tip, xytext=tail, xycoords="axes fraction", textcoords="axes fraction",
                   arrowprops=dict(arrowstyle="-|>", color=args.arrow_color, lw=1.8, mutation_scale=13, shrinkA=0, shrinkB=0))


IMKW = dict(origin="upper", aspect="auto")
y, im = top_in, None
for k, (r, h, eh) in enumerate(zip(rows, hs, ehs)):
    c, axis, z = r["c"], r["axis"], r["zoom"]
    gkw = dict(cmap="gray", vmin=0, vmax=r["vmax"], **IMKW)
    for j in range(ncol):
        x = j * (pw + gap)
        a = axes_at(x, y, pw, h)
        bL = axes_at(x, y + h + gap, half, eh)
        bR = axes_at(x + half + zgap, y + h + gap, half, eh)
        if j == 0:
            a.imshow(D(r["g2"], axis), **gkw)
            outline(a, z)
            tc = r["text_corner"] = text_corner(a, r, h)
            label(a, r["pname"], bold=True, fs=13, hh=h, corner=tc, nlines=2)
            label(a, SHOW[c], bold=True, line=1, fs=13, hh=h, corner=tc, nlines=2)
            bL.imshow(crop(D(r["g2"], axis), z), **gkw)
            zframe(bL)
            panel_arrows(bL, r, None, z)
            bR.set_facecolor("black")
            kplane = D(mask3.take(kcen[axis], axis=axis), axis)
            if axis == 1:
                kplane = np.rot90(kplane, args.sag_mask_rot)
            bR.imshow(kplane, cmap="gray", vmin=0, vmax=1, interpolation="nearest", **IMKW)
            if k == 0:
                a.set_title("GT", fontsize=args.title_fs, pad=4)
            continue
        lab = LABELS[j - 1]
        v = vol[c][lab][r["sl"]]
        a.imshow(D(v, axis), **gkw)
        outline(a, z)
        n = r["num"][lab]
        for i, (txt, met) in enumerate(((f"{n['psnr']:.2f} dB", "psnr"), (f"SSIM {n['ssim']:.4f}", "ssim"),
                                         (f"NMSE {n['nmse']:.5f}", "nmse"))):
            label(a, txt, bold=lab == r["best"][met], line=i, fs=10.5, hh=h, color=METRIC_COLOR, corner=tc, nlines=3)
        emap = D(np.abs(v - r["g2"]) / gmax[c] * r["emask"], axis)
        bL.imshow(crop(D(v, axis), z), **gkw)
        im = bR.imshow(crop(emap, z), cmap=args.err_cmap, vmin=0.0, vmax=args.err_vmax, **IMKW)
        zframe(bL); zframe(bR)
        panel_arrows(bL, r, lab, z)
        if k == 0:
            a.set_title(lab if "SPIRiT" in lab else lab.upper(), fontsize=args.title_fs, pad=4)
    if k == 0:           # one grey bar in units of each row's own window, one error bar (same scale in every row)
        x_cb = (ncol * pw + (ncol - 1) * gap + cbpad) / fw
        e0 = y + h + gap + 0.04
        gsm = ScalarMappable(norm=Normalize(0, 1), cmap="gray")
        for handle, t0, t1, tk, lab_ in ((gsm, y, y + h - CBTRIM, np.linspace(0, 1, 5), "intensity / row window"),
                                         (im, e0, y + h + gap + eh, np.arange(0, 5) * args.err_vmax / 4, "|error| / max GT")):
            cax = fig.add_axes([x_cb, 1 - t1 / fh, cbw / fw, (t1 - t0) / fh])
            cb = fig.colorbar(handle, cax=cax, ticks=tk)
            cb.ax.tick_params(labelsize=9.5)
            cb.set_label(lab_, fontsize=10)
    y += h + eh + 2 * gap

fig.suptitle(TITLE, fontsize=13, fontweight="bold", y=1 - 0.10 / fh, va="top")
fig.text(0.5, 1 - cap_y / fh, "\n".join(cap_lines), ha="center", va="top", fontsize=11, linespacing=1.32)

stem = f"peds_af12_optimal_{t_}_{c_}_{s_}_T1w_T2s{'_lesionarrow' if ARROW and args.arrow_mode == 'lesion' else ''}{args.tag}"
from PIL import Image  # noqa: E402
Image.MAX_IMAGE_PIXELS = None
log(f"figure {fw:.2f} x {fh:.2f} in; viewing PNG at {args.png_dpi} dpi -> {art / (stem + '.png')}")
fig.savefig(art / f"{stem}.png", dpi=args.png_dpi)
with Image.open(art / f"{stem}.png") as I:
    I.convert("RGB").resize((2400, round(2400 * I.height / I.width)), Image.LANCZOS).save(art / f"{stem}_preview.jpg", quality=88)

# ---------------- numbers ----------------
log("\nMC-GS on each row (rank among the 11 drawn arms; margin over the best other drawn arm):")
all_first = True
for r in rows:
    rank = {m: 1 + sorted(LABELS, key=lambda lab: r["num"][lab][m], reverse=m != "nmse").index(MC) for m in METRICS}
    all_first &= all(v == 1 for v in rank.values())
    record["rows"].append(dict(plane=r["pname"], index=r["idx"], contrast=r["c"], numbers=r["num"], best=r["best"],
                               mcgs_rank=rank, mcgs_margin=r["margin"], best_other=r["runner"], window=r["vmax"],
                               text_corner=r["text_corner"]))
    n = r["num"][MC]
    log(f"  {r['pname']:<10} {r['idx']:>3} {SHOW[r['c']]:<3}  PSNR {n['psnr']:.3f} dB #{rank['psnr']} ({r['margin']['psnr']:+.3f} vs {r['runner']['psnr']})"
        f"  SSIM {n['ssim']:.4f} #{rank['ssim']} ({r['margin']['ssim']:+.4f} vs {r['runner']['ssim']})"
        f"  NMSE {n['nmse']:.5f} #{rank['nmse']} ({r['margin']['nmse']:+.5f} vs {r['runner']['nmse']})")
record["mcgs_first_on_every_row_and_metric"] = bool(all_first)
record["figure"] = f"{stem}.png"
record["figure_inches"] = [fw, fh]
log("MC-GS first on PSNR, SSIM and NMSE in all six rows:", all_first)

# ---------------- the full-resolution set on the server ----------------
if args.out_dir:
    dest_hi.mkdir(parents=True, exist_ok=True)
    hi_png, hi_pdf = f"{stem}_{args.hi_dpi}dpi.png", f"{stem}_{args.hi_dpi}dpi.pdf"
    fig.savefig(dest_hi / hi_png, dpi=args.hi_dpi)
    with Image.open(dest_hi / hi_png) as I:
        hi_px = list(I.size)
    log("wrote", dest_hi / hi_png, hi_px)
    fig.savefig(dest_hi / hi_pdf, dpi=args.hi_dpi)       # text as vectors (TrueType), every panel embedded at hi_dpi
    log("wrote", dest_hi / hi_pdf)
    dat = {}
    for r in rows:
        k_ = f"{r['pname']}_{r['idx']}_{r['c']}"
        dat[f"{k_}__GT"], dat[f"{k_}__head_mask"], dat[f"{k_}__error_region"] = r["g2"], r["m2"], r["emask"]
        for lab in LABELS:
            dat[f"{k_}__{lab.replace(' ', '_')}"] = vol[r["c"]][lab][r["sl"]]
    for axis, pname in PLANES:
        dat[f"{pname}__sampling_mask_plane"] = mask3.take(kcen[axis], axis=axis)
    dat["meta_json"] = np.array(json.dumps(dict(
        note="magnitude slices in volume orientation (RO, PE, SPE with the slice axis removed; display: transverse as "
             "is, coronal / sagittal transposed, origin upper); error = |recon - GT| / gt_max inside error_region; "
             "metrics inside head_mask with PSNR peak gt_max",
        slices=record["slices"], gt_max=gmax, voxel_mm=VOXEL, zoom_box=record["zoom_box"],
        zoom_display_px={f"{r['pname']}": r["zoom"] for r in rows}, arrows=record.get("arrows"),
        error_display=record["error_display"], volumes=record["volumes"])))
    np.savez_compressed(dest_hi / f"{stem}_data.npz", **dat)
    log("wrote", dest_hi / f"{stem}_data.npz")
    record["figure_hi"] = dict(png=hi_png, pdf=hi_pdf, px=hi_px, dpi=args.hi_dpi)
    (dest_hi / f"record_{stem}.json").write_text(json.dumps(record, indent=2))
    shutil.copyfile(art / f"{stem}_preview.jpg", dest_hi / f"{stem}_preview.jpg")
    shutil.copyfile(Path(__file__).resolve(), dest_hi / Path(__file__).name)
    files = {}
    for f in sorted(dest_hi.iterdir()):
        if f.is_file():
            files[f.name] = dict(bytes=f.stat().st_size, sha256=sha(f))
    files[hi_png].update(px=hi_px, dpi=args.hi_dpi)
    files[hi_pdf].update(image_dpi=args.hi_dpi, text="vector (TrueType embedded)")
    man = dict(what="pediatric TSC T1w + T2* AF12 (Peds_TSC_MTP_AF12_retro): "
                    + ("the paper's lesion planes " if slices == [46, 149, 171] else "planes ")
                    + f"transverse {t_} / coronal {c_} / sagittal {s_} in the optimal-result look "
                    f"({args.err_cmap} [0, {args.err_vmax:g}], zoom-box arrows "
                    + ("at the nodules, the same in all panels)" if args.arrow_mode == "lesion" else "at each panel's own largest error)"),
               note=args.note, columns=["GT"] + LABELS, zoom_box=record["zoom_box"], gt_sha256=record["gt_sha256"],
               per_row={f"{r_['plane']} {r_['index']} {r_['contrast']}": dict(
                   mcgs_psnr=round(r_["numbers"][MC]["psnr"], 3), lead_psnr=round(r_["mcgs_margin"]["psnr"], 3),
                   vs=r_["best_other"]["psnr"], mcgs_rank=r_["mcgs_rank"]) for r_ in record["rows"]},
               mcgs_first_on_every_row_and_metric=record["mcgs_first_on_every_row_and_metric"],
               volumes="every column's file and SHA-256: record_" + stem + ".json",
               caveats="one subject; MC-GS and the GS-single arms were tuned on this subject against its reference; the "
                       "reference is GRAPPA-completed 2x data; the T1w leads are hundredths of a dB"
                       + (f"; MC-GS = tuning run {args.mcgs_run} (seed 42), not a registered arm of the topic: its "
                          "settings were chosen on this subject's T1w head PSNR and differ per contrast, and GS-single "
                          "was not re-run with the same settings, so the lead over GS-single is tuned MC-GS against the "
                          "registered arms, not evidence for joint modelling" if args.mcgs_run else ""),
               regenerate="gpu.py run --cpu -- @python autoresearch/peds_af12_optimal_20261128/fig_peds_optimal.py "
                          + (shlex.join([("<new folder>" if sys.argv[i - 1] == "--out_dir" else x)
                                         for i, x in enumerate(sys.argv[1:], 1)]) if args.mcgs_run else
                             f"--slices {t_} {c_} {s_} --box_center {cen[0]} {cen[1]} {cen[2]} --err_vmax {args.err_vmax:g} "
                             "--out_dir <new folder>"),
               files=files)
    (dest_hi / "MANIFEST.json").write_text(json.dumps(man, indent=2))
    shutil.copyfile(dest_hi / "MANIFEST.json", art / "MANIFEST.json")
    log("folder", dest_hi, ":", ", ".join(f"{k} ({v['bytes'] / 2**20:.1f} MiB)" for k, v in files.items()))
plt.close(fig)
(art / f"record_{stem}.json").write_text(json.dumps(record, indent=2))
log("wrote", art / f"{stem}.png")
log("DONE")
