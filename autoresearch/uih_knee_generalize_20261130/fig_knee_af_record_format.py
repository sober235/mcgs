#!/usr/bin/env python3
"""fig_knee_af_record_format.py -- (CPU) UIH knee T1 + T2, AF12: one subject drawn THE WAY OF THE ACCELERATION-FACTOR
FIGURES (user, 2026-12-06: "Keep the drawing method of the knee consistent with that of different acceleration
multiples."), i.e. the current record of t1flair_af_record_fig_20261120/fig_t1flair_af_record_format.py (article figures
AF16 / AF20, v2 of 2026-12-02). The drawing code is taken from that script; only the data source differs.

Format (unchanged): rows = transverse T1, transverse T2, coronal T1, coronal T2, sagittal T1, sagittal T2; twelve
columns (reference, ZF, CG-SENSE, CS-SENSE, Joint SENSE, L1-SPIRiT, ZS-SSDU, 3D-DIP, 3D-INR, MC-INR, GS-single, MC-GS);
under each image row a zoom row (left = the magnified box of the image, right = the same box of the error map;
reference column: reference box | sampling mask in that plane); slice PSNR / SSIM / NMSE inside the tissue mask in
every panel, best of the row in bold; one grey bar (each row's own window = slice P99.9) and one error bar; bold title
line, no caption text in the figure (written to <stem>_caption.txt); inferno error map; one red arrow per panel in the
magnified image box at THAT panel's own largest error (7x7 local mean; reference panel: the largest median error of the
ten reconstructions other than ZF), --arrow_margin pixels inside the box and --arrow_inner voxels inside the tissue
outline (28 as in the acceleration figures, or the largest smaller value that leaves a candidate in every row).

What the user asked for on the knee figure the same day ("Change the colorbar range to [0, 0.13], and then use the
zoom-in function to display the largest area of the error map"):
  --err_vmax 0.13     (the acceleration figures use 0.09)
  --box_rule maxerr   one box per plane, shared by T1 and T2, where the box mean of the median absolute error of the
                      ten reconstructions other than ZF (T1 + T2 summed) is largest, the whole box at least
                      --box_inner voxels inside the tissue outline (the rule of the different-mask figure of
                      2026-12-03). "centre" = the box around the centroid of the tissue in the slice.
What differs from the brain figures because the data differ: the first column is headed "Reference" (the T2 reference
is the partial-Fourier zero-filled image, and both scans leave the corners of k-space unacquired); slices = the
centroid of the tissue mask (--slices overrides); layers drawn as stored (sagittal = v[x], coronal = v[:, :, z].T,
transverse = v[:, y, :].T, origin upper), the orientation of the earlier knee figures; every row's grey window is its
own slice P99.9 (the brain rule for the sagittal row is not applied).

Volumes, reference, tissue mask and the method set are those of fig_gen_11methods.py --methods af (collect_gen.py).
Check: every volume's tissue PSNR is recomputed and compared with the score collect_gen.py cached (stops above
--tol_db). Read-only on the results; writes PNG (200 dpi), PDF (--pdf, images at 600 dpi), a 2000-px preview, the
record JSON and the caption text into MCGS_ARTIFACT_DIR and copies them to <output root>/gen/figures_afformat (an
existing file is never overwritten). No clock value is read or written.

  gpu.py run --cpu -- @python autoresearch/uih_knee_generalize_20261130/fig_knee_af_record_format.py 15 --edition knee4 --err_vmax 0.13 --pdf
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ap = argparse.ArgumentParser()
ap.add_argument("subject", type=int)
ap.add_argument("--edition", choices=("knee", "knee2", "knee3", "knee4"), default="knee4")
ap.add_argument("--slices", type=int, nargs=3, default=None, metavar=("TRA_Y", "COR_Z", "SAG_X"))
ap.add_argument("--box", type=int, default=48, help="edge of the zoom box in voxels (acceleration figures: 48)")
ap.add_argument("--box_rule", choices=("maxerr", "centre", "gap"), default="maxerr",
                help="gap (user, 2026-12-06: 'highlight the areas or slices on the error map where the differences are most "
                     "significant. Pay particular attention to the gap between this and gs-single'): the box where the error "
                     "of --gap_vs exceeds that of MC-GS by the most (box mean of the difference of the absolute errors, T1 "
                     "and T2 summed)")
ap.add_argument("--slice_rule", choices=("centroid", "gap"), default="centroid",
                help="gap: per plane the layer whose best gap box is the largest, among the layers whose tissue area is at "
                     "least half the largest of that plane")
ap.add_argument("--gap_vs", default="GS-single")
ap.add_argument("--mask_swap", nargs=2, default=None, metavar=("PLANE_A", "PLANE_B"),
                help="exchange the sampling-mask panels of two planes (user, 2026-12-06: 'Swap the mask in the first row "
                     "with the mask in the fifth row', i.e. Sagittal and Transverse of the pe_first order, both "
                     "contrasts). The mask beside a row is then NOT the k-space sampling of that row's plane; the "
                     "caption text and the record say so")
ap.add_argument("--mask_rot90", nargs="+", default=[], metavar="PLANE",
                help="rotate the sampling-mask panel in the rows of these planes by 90 degrees, counter-clockwise (user, "
                     "2026-12-06: 'Rotate the mask in the first 4 lines by 90 deg' = the Sagittal and Coronal rows of "
                     "the pe_first order); applied after --mask_swap")
ap.add_argument("--columns", nargs="+", default=None,
                help="draw only these method columns (user, 2026-12-06: 'Render a new image containing gt, zf, cs-sense, "
                     "j-sense, ssdu, 3d-inr, mc-inr, and ours'); MC-GS is always kept. Bold marks and ranks are then among "
                     "the drawn columns; the layers and boxes are chosen as for the full figure (all eleven columns)")
ap.add_argument("--box_inner", type=int, default=8, help="maxerr: the whole box lies at least this far inside the tissue outline")
ap.add_argument("--err_vmax", type=float, default=0.09)
ap.add_argument("--err_cmap", default="inferno")
ap.add_argument("--arrow_color", default="#FF1A1A")
ap.add_argument("--arrow_inner", type=int, default=28)
ap.add_argument("--arrow_margin", type=int, default=8)
ap.add_argument("--no_arrow", action="store_true")
ap.add_argument("--role", default="Generalization test, knee")
ap.add_argument("--caption", action="store_true", help="draw the caption text in the figure (default: title line only)")
ap.add_argument("--title_fs", type=float, default=22.0)
ap.add_argument("--png_dpi", type=int, default=200)
ap.add_argument("--pdf", action="store_true")
ap.add_argument("--pdf_dpi", type=int, default=600)
ap.add_argument("--tol_db", type=float, default=0.005)
ap.add_argument("--plane_order", choices=("brain", "pe_first"), default="brain",
                help="brain: transverse, coronal, sagittal (the order of the acceleration figures). pe_first (user, "
                     "2026-12-06): the plane that holds the two phase encodings first, so that the two-dimensional "
                     "sampling mask stands in the first rows as it does in the brain figures; for this knee set that "
                     "plane is the sagittal one (readout left-right), so the order is sagittal, coronal, transverse")
ap.add_argument("--draft", action="store_true", help="a look before the final run: nothing is copied to the server folder")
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
from scipy import ndimage as nd  # noqa: E402
from scipy.ndimage import binary_dilation, binary_erosion, binary_fill_holes, binary_opening, uniform_filter  # noqa: E402
from skimage.metrics import structural_similarity  # noqa: E402

import collect_gen as cg  # noqa: E402  (thread limits, scoring, file names)

os.nice(10)
SI, ED = args.subject, args.edition
SID = f"S{SI:02d}"
TAGS = cg.EDITIONS[ED]
OUT, RES = cg.OUT, cg.RES
REC = OUT / f"arms/topics/knee_s{SI:02d}_af12/recon"
TOPIC = Path(f"/data0/congcong/code/GS/Results_20260908/KNEE_UIH_T1T2_AF12_{SID}")
CONTRASTS = ("T1", "T2")
KEY = {"T1": ("T1", "T1"), "T2": ("FL", "FLAIR")}       # npz member suffix, comparator file suffix (T2 sits in the FLAIR slot)
MC = "MC-GS"
ORDER = ["Zero-filled", "CG-SENSE", "CS-SENSE", "Joint CS-SENSE", "SPIRiT", "ZS-SSDU", "3D-DIP", "3D-INR", "MC-INR"]
SHORT = {"Zero-filled": "ZF", "Joint CS-SENSE": "Joint SENSE", "SPIRiT": "L1-SPIRiT"}
# plane name, volume axis the layer is perpendicular to, layer as displayed (rows, columns), origin upper
PLANES = [("Transverse", 1, lambda v, i: v[:, i, :].T), ("Coronal", 2, lambda v, i: v[:, :, i].T), ("Sagittal", 0, lambda v, i: v[i])]
if args.plane_order == "pe_first":
    PLANES = [PLANES[2], PLANES[1], PLANES[0]]
METRICS = ("psnr", "ssim", "nmse")
MASK_OF = {p: p for p, _, _ in PLANES}                 # the plane whose mask is drawn beside each plane's rows
if args.mask_swap:
    a_, b_ = (next(p for p, _, _ in PLANES if p.lower() == t.lower()) for t in args.mask_swap)
    MASK_OF[a_], MASK_OF[b_] = b_, a_
PLANE_FN = {p: (ax, fn) for p, ax, fn in PLANES}
MASK_ROT = {next(p for p, _, _ in PLANES if p.lower() == t.lower()) for t in args.mask_rot90}
METRIC_COLOR = "#FFC23D"
ZC, ZLW = METRIC_COLOR, 2.2
log = lambda *a: print(*a, flush=True)
art = Path(os.environ.get("MCGS_ARTIFACT_DIR", "knee_af_record_out")).resolve()
art.mkdir(parents=True, exist_ok=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------- volumes (as fig_gen_11methods.py --methods af), checked against the cached scores ----------------
gt, gmax, head, vol = {}, {}, {}, {c: {} for c in CONTRASTS}
record = dict(subject=SID, edition=ED, af_nominal=12,
              format="t1flair_af_record_fig_20261120/fig_t1flair_af_record_format.py, v2 look (T1 / T2 in place of T1 / FLAIR)",
              volumes={c: {} for c in CONTRASTS}, rows=[])
PJ = cg.full_npz(SI, TAGS)
worst = 0.0
log("volume tissue PSNR (recomputed) | collect_gen.py score | source")
with np.load(PJ) as J:
    for c in CONTRASTS:
        key, fl = KEY[c]
        g = J[f"gt{key}"].astype(np.float64)
        sc = float(np.percentile(g, 99.9))
        ref = (g / sc).astype(np.float32)
        gt[c], gmax[c], head[c] = ref, float(ref.max()), cg.head_mask(ref)
        gh = ref[head[c]].astype(np.float64)
        srcs = []
        for name, pat in cg.ARMS:
            hit = sorted(REC.glob(f"{pat}_{fl}_complex.npy"))
            assert len(hit) == 1, (c, name, [h.name for h in hit])
            srcs.append((name, hit[0], None))
        srcs.sort(key=lambda s: ORDER.index(s[0]))
        srcs.append(("GS-single", RES / f"{cg.exp(SI, 'single_' + c, TAGS[c])}_volumes.npz", "rec"))
        srcs.append((MC, PJ, f"rec{key}"))
        for name, p, member in srcs:
            if member is None:
                v = np.abs(np.load(p)).astype(np.float32)
            elif p == PJ:
                v = (J[member].astype(np.float64) / sc).astype(np.float32)
            else:
                with np.load(p) as z:
                    v = (z[member].astype(np.float64) / sc).astype(np.float32)
            assert v.shape == ref.shape, (c, name, v.shape)
            lab = SHORT.get(name, name)
            vol[c][lab] = v
            e = v[head[c]].astype(np.float64) - gh
            mine = float(20 * np.log10(gmax[c]) - 10 * np.log10(float((e * e).mean())))
            logged = float(cg.cached(p, member, lambda: cg.score(v, ref, head[c]))["head_psnr"])
            worst = max(worst, abs(mine - logged))
            record["volumes"][c][lab] = dict(path=str(p), member=member, volume_tissue_psnr=mine, collect_gen_psnr=logged)
            log(f"  {c:<3} {lab:<12} {mine:8.3f} | {logged:8.3f} ({mine - logged:+.4f}) | {p.name}")
record["max_abs_diff_vs_collect_gen_psnr"] = worst
log(f"largest |difference| to the cached scores: {worst:.5f} dB")
assert worst <= args.tol_db, f"a volume does not reproduce its cached tissue PSNR ({worst:.4f} dB)"
LABELS = list(vol["T1"])
assert LABELS == list(vol["T2"]) and LABELS[-1] == MC and len(LABELS) == 11, LABELS
SHAPE = gt["T1"].shape
assert gt["T2"].shape == SHAPE

with h5py.File(TOPIC / "data/mask_af12_3d.h5", "r") as f:
    mask3 = np.array(f["mask"]) > 0
assert mask3.shape == SHAPE and np.all(mask3 == mask3[:1]), "expected a 3-D mask, readout (axis 0) fully sampled"
NPL, NSAMP = mask3.shape[1] * mask3.shape[2], int(mask3[0].sum())
dens = uniform_filter(mask3[0].astype(float), size=9, mode="constant")
kcen = (mask3.shape[0] // 2, *(int(v) for v in np.unravel_index(np.argmax(dens), dens.shape)))
DISK = np.hypot(*np.mgrid[-6:7, -6:7]) <= 6
BOX = args.box

if args.slices:
    sl_idx = {"Transverse": args.slices[0], "Coronal": args.slices[1], "Sagittal": args.slices[2]}
else:                                                   # centroid of the tissue (the sagittal layer of the earlier knee figures)
    cx, cy, cz = (int(round(v)) for v in nd.center_of_mass(gt["T1"] > 0.05))
    sl_idx = {"Transverse": cy, "Coronal": cz, "Sagittal": cx}
record["slices"] = {k.lower(): v for k, v in sl_idx.items()}
record["mask_panel_shows_plane"] = {k.lower(): v.lower() for k, v in MASK_OF.items()}
record["mask_panel_rotated_90_ccw_in_rows"] = sorted(p.lower() for p in MASK_ROT)


def head_region(m):
    """display region of the error maps: filled tissue without thin protrusions + 2-px rim (house rule)"""
    return binary_dilation(binary_fill_holes(binary_opening(binary_fill_holes(m), structure=DISK)), iterations=2)


def plane_metrics(rec, truth, mask, gm):
    t, v = truth.astype(np.float64), rec.astype(np.float64)
    _, smap = structural_similarity(t, v, data_range=gm, full=True, win_size=7)
    e = v[mask] - t[mask]
    return {"psnr": float(20 * np.log10(gm) - 10 * np.log10(float((e * e).mean()))),
            "ssim": float(smap[mask].mean()),
            "nmse": float((e * e).sum() / (t[mask] ** 2).sum())}


def boxsum(m):                                          # sum over every BOX x BOX window, index = upper left corner
    q = np.pad(np.cumsum(np.cumsum(m.astype(np.float64), 0), 1), ((1, 0), (1, 0)))
    return q[BOX:, BOX:] - q[:-BOX, BOX:] - q[BOX:, :-BOX] + q[:-BOX, :-BOX]


VS = next(lab for lab in LABELS if lab.lower() == args.gap_vs.lower())
ALL_LABELS = list(LABELS)
if args.columns:
    norm = lambda t: "".join(ch for ch in t.lower() if ch.isalnum())                      # noqa: E731
    want = {norm(t) for t in args.columns} | {norm(MC)}
    assert want <= {norm(lab) for lab in ALL_LABELS}, (sorted(want), ALL_LABELS)
    LABELS = [lab for lab in ALL_LABELS if norm(lab) in want]
    record["columns_drawn"], record["columns_not_drawn"] = LABELS, [lab for lab in ALL_LABELS if lab not in LABELS]
    log("columns drawn:", LABELS, "| not drawn:", record["columns_not_drawn"])


def gap_best(fn, idx):
    """best box of the layer by the gap rule: (box mean of |e_VS| - |e_MC|, T1 + T2; row0; col0; tissue area; candidates)"""
    g = sum((np.abs(fn(vol[c][VS], idx) - fn(gt[c], idx)) - np.abs(fn(vol[c][MC], idx) - fn(gt[c], idx))) / gmax[c] for c in CONTRASTS)
    outline = binary_fill_holes(fn(head["T1"], idx) | fn(head["T2"], idx))
    if min(outline.shape) < BOX or not outline.any():
        return None
    inside = boxsum(nd.distance_transform_edt(outline) >= args.box_inner) > BOX ** 2 - 0.5
    if not inside.any():
        return None
    mg = boxsum(g) / BOX ** 2
    r0, c0 = (int(v) for v in np.unravel_index(int(np.argmax(np.where(inside, mg, -np.inf))), mg.shape))
    return float(mg[r0, c0]), r0, c0, int(outline.sum()), int(inside.sum())


if args.slice_rule == "gap":
    assert not args.slices, "--slices and --slice_rule gap exclude each other"
    record["slice_rule"] = dict(rule=f"layer with the largest gap box against {VS}", per_plane={})
    for pname, axis, fn in PLANES:
        res = {i: gap_best(fn, i) for i in range(SHAPE[axis])}
        amax = max(r[3] for r in res.values() if r)
        ok = {i: r for i, r in res.items() if r and r[3] >= 0.5 * amax}
        pick = max(ok, key=lambda i: ok[i][0])
        cen = sl_idx[pname]
        record["slice_rule"]["per_plane"][pname.lower()] = dict(
            chosen=pick, gap=ok[pick][0], layers_searched=len(ok), centroid_layer=cen,
            gap_at_centroid_layer=res[cen][0] if res[cen] else None,
            gap_percentiles_over_layers_5_50_95=[float(v) for v in np.percentile([r[0] for r in ok.values()], [5, 50, 95])])
        log(f"layer {pname:<10}: {pick} (gap box {ok[pick][0]:.4f}; centroid layer {cen}: "
            f"{res[cen][0] if res[cen] else float('nan'):.4f}; median over {len(ok)} layers "
            f"{np.median([r[0] for r in ok.values()]):.4f})")
        sl_idx[pname] = pick
    record["slices"] = {k.lower(): v for k, v in sl_idx.items()}

# ---------------- rows; one zoom box per plane, shared by T1 and T2 ----------------
rows, record["zoom_box"] = [], dict(edge_voxels=BOX, rule=args.box_rule, box_inner=args.box_inner, per_plane={})
for pname, axis, fn in PLANES:
    idx = sl_idx[pname]
    assert 0 <= idx < SHAPE[axis], (pname, idx)
    g2 = {c: fn(gt[c], idx) for c in CONTRASTS}
    m2 = {c: fn(head[c], idx) for c in CONTRASTS}
    err = {c: {lab: np.abs(fn(vol[c][lab], idx) - g2[c]) / gmax[c] for lab in ALL_LABELS} for c in CONTRASTS}
    tot = sum(np.median([err[c][lab] for lab in ALL_LABELS if lab != "ZF"], axis=0) for c in CONTRASTS)
    outline = binary_fill_holes(m2["T1"] | m2["T2"])
    mean_e = boxsum(tot) / BOX ** 2
    r0c, c0c = (int(round(v)) for v in nd.center_of_mass(outline))
    r0c = min(max(r0c - BOX // 2, 0), outline.shape[0] - BOX)
    c0c = min(max(c0c - BOX // 2, 0), outline.shape[1] - BOX)
    if args.box_rule == "maxerr":
        inside = boxsum(nd.distance_transform_edt(outline) >= args.box_inner) > BOX ** 2 - 0.5
        assert inside.any(), f"{pname}: no {BOX}-voxel box lies {args.box_inner} voxels inside the tissue outline"
        r0, c0 = (int(v) for v in np.unravel_index(int(np.argmax(np.where(inside, mean_e, -1.0))), mean_e.shape))
        ncand = int(inside.sum())
    elif args.box_rule == "gap":
        _, r0, c0, _, ncand = gap_best(fn, idx)
    else:
        r0, c0, ncand = r0c, c0c, 1
    zoom = dict(x0=c0, y0=r0, w=BOX, h=BOX)
    bm = {c: {lab: float(err[c][lab][r0:r0 + BOX, c0:c0 + BOX].mean()) for lab in ALL_LABELS} for c in CONTRASTS}
    record["zoom_box"]["per_plane"][pname.lower()] = dict(
        layer_index=idx, row0=r0, col0=c0, candidates=ncand, box_mean_median_error_T1_plus_T2=float(mean_e[r0, c0]),
        same_quantity_in_the_centre_box=float(mean_e[r0c, c0c]), box_mean_error=bm,
        lowest_box_mean_error={c: min(bm[c], key=bm[c].get) for c in CONTRASTS},
        box_mean_error_gap_vs={c: dict(method=VS, gap=bm[c][VS] - bm[c][MC], mcgs_over_method=bm[c][MC] / bm[c][VS]) for c in CONTRASTS})
    log(f"box {pname:<10} layer {idx}: rows {r0}..{r0 + BOX - 1}, columns {c0}..{c0 + BOX - 1}; box mean of the median error "
        f"{mean_e[r0, c0]:.4f} (centre box {mean_e[r0c, c0c]:.4f}); lowest box-mean error: "
        + ", ".join(f"{c} {min(bm[c], key=bm[c].get)} ({bm[c][MC]:.4f} for MC-GS, {bm[c][VS]:.4f} for {VS})" for c in CONTRASTS))
    for c in CONTRASTS:
        num = {lab: plane_metrics(fn(vol[c][lab], idx), g2[c], m2[c], gmax[c]) for lab in LABELS}
        best = {m: (min if m == "nmse" else max)(LABELS, key=lambda lab: num[lab][m]) for m in METRICS}
        margin = {}
        for m in METRICS:
            opp = [num[lab][m] for lab in LABELS if lab != MC]
            margin[m] = (min(opp) - num[MC][m]) if m == "nmse" else (num[MC][m] - max(opp))
        rows.append(dict(pname=pname, axis=axis, fn=fn, idx=idx, c=c, g2=g2[c], m2=m2[c], emask=head_region(m2[c]), err=err[c],
                         num=num, best=best, margin=margin, zoom=zoom, vmax=float(np.quantile(g2[c], 0.999))))


def crop(img, z):
    return img[z["y0"]:z["y0"] + z["h"], z["x0"]:z["x0"] + z["w"]]


# ---------------- arrows: each panel's own largest error inside the box (rule of the acceleration figures, v2) ----------------
def candidates(r, inner):
    ok = np.ones(r["g2"].shape, bool) if inner <= 0 else binary_erosion(binary_fill_holes(r["m2"]), iterations=inner)
    cand = crop(ok, r["zoom"]).copy()
    mg = args.arrow_margin
    cand[:mg] = cand[-mg:] = False
    cand[:, :mg] = cand[:, -mg:] = False
    return cand


ARROW = not args.no_arrow
if ARROW:
    inner_used = next(a for a in list(range(args.arrow_inner, 0, -4)) + [0] if all(candidates(r, a).any() for r in rows))
    record["arrow_inner_requested"], record["arrow_inner_used"] = args.arrow_inner, inner_used
    log(f"arrows: inner distance {inner_used} voxels (requested {args.arrow_inner}), margin {args.arrow_margin} px")
    for r in rows:
        cand = candidates(r, inner_used)
        sm = {lab: uniform_filter(r["err"][lab] * r["emask"], size=7, mode="nearest") for lab in LABELS}

        def box_peak(x_):
            s_ = crop(x_, r["zoom"]).astype(np.float64).copy()
            s_[~cand] = -np.inf
            yy_, xx_ = np.unravel_index(np.argmax(s_), s_.shape)
            return (int(xx_), int(yy_)), float(s_[yy_, xx_])

        r["arrow_own"] = {lab: box_peak(sm[lab]) for lab in LABELS}
        r["arrow"], r["arrow_gap"] = box_peak(np.median([sm[lab] for lab in LABELS if lab != "ZF"], axis=0))
        r["arrow_candidates"] = (int(cand.sum()), int(cand.size))

# ---------------- figure (geometry of the acceleration-factor script) ----------------
ncol = len(LABELS) + 1
pw, gap, zgap = 2.6, 0.025, 0.02
CBTRIM, cbpad, cbw, cbroom = 0.10, 0.06, 0.13, 0.95
half = (pw - zgap) / 2
hs = [pw * r["g2"].shape[0] / r["g2"].shape[1] for r in rows]
ehs = [half * r["zoom"]["h"] / r["zoom"]["w"] for r in rows]
fw = ncol * pw + (ncol - 1) * gap + cbpad + cbw + cbroom

TITLE = (f"{args.role}: T1 + T2, acceleration factor 12, vd-Poisson mask   --   "
         + " / ".join(f"{p} {sl_idx[p]}" for p, _, _ in PLANES))
RECIPE = {"knee": "MC-GS and GS-single use the recipe tuned on subject S06 and then frozen",
          "knee2": "MC-GS uses the knee recipe of tuning loop 2, first frozen recipe (T1-guided directional TV on T2, floor 0)",
          "knee3": "MC-GS uses the second frozen recipe of tuning loop 2 (directional TV in both directions, floor 0)",
          "knee4": "MC-GS uses the knee recipe tuned further on subject S06 and then frozen (total-variation weight 0, "
                   "edge-coupling weight 0.0005, directional total variation in both directions with weight 0.01 each: "
                   "T2-guided on T1 with weight floor 0, T1-guided on T2 with weight floor -0.8); GS-single uses its best "
                   "settings on S06. The held-out subjects were scored once for each of three successive frozen recipes "
                   "of this tuning loop; every setting was chosen on S06"}[ED]
ROLE = "the subject on which the recipe was tuned" if SI == cg.DEV else ("a held-out subject" if SI in cg.HELD else "a knee subject")
CAP = [f"UIH 3D knee, subject {SID} ({ROLE}); {NPL} plane points / {NSAMP} sampled points, one mask for both contrasts",
       "slice PSNR / SSIM (7x7 window) / NMSE inside the tissue mask in each panel, the best of each row in bold",
       f"error |recon - reference| / max(reference), {args.err_cmap} [0, {args.err_vmax:g}], inside the tissue only",
       "row under each image row: left = the magnified box of the image, right = the same box of the error map; "
       "reference column: reference box | sampling mask in that plane (k-space)"
       + ("" if not args.mask_swap else
          f"; EXCEPT that the mask panels of the {args.mask_swap[0]} and {args.mask_swap[1]} rows are exchanged (requested "
          "layout): the two-dimensional pattern is the sampling of the phase-encode plane, which is the SAGITTAL plane of "
          "this scan, and the line pattern is the sampling seen on a transverse k-space plane (readout x one phase encoding)")
       + ("" if not MASK_ROT else "; the mask panels of the " + " and ".join(p for p, _, _ in PLANES if p in MASK_ROT)
          + " rows are drawn rotated by 90 degrees (requested layout), so their axes do not follow the image beside them"),
       (f"one {BOX}-voxel box per plane (the same for T1 and T2), placed where the error is largest: the mean over the box "
        f"of the median absolute error of the ten reconstructions other than ZF, T1 and T2 summed, with the whole box at "
        f"least {args.box_inner} voxels inside the tissue outline (chosen against the reference, for display only)"
        if args.box_rule == "maxerr" else
        f"one {BOX}-voxel box per plane (the same for T1 and T2), placed where the error of {VS} exceeds that of MC-GS by the "
        f"most: the mean over the box of |error of {VS}| - |error of MC-GS|, T1 and T2 summed, with the whole box at least "
        f"{args.box_inner} voxels inside the tissue outline"
        + ("; the layer of each plane is the one whose such box is the largest, among the layers whose tissue area is at "
           "least half the largest of that plane" if args.slice_rule == "gap" else "")
        + " (chosen against the reference to show where the two methods differ most; a display choice that favours MC-GS "
          "by construction, the volume scores are not affected)"
        if args.box_rule == "gap" else f"one {BOX}-voxel box per plane around the centroid of the tissue")
       + "; grey bar: fraction of each row's own window (slice P99.9)",
       "the T2 reference is the partial-Fourier zero-filled image; both scans leave the corners of k-space unacquired",
       "readout left-right; the two phase encodings (head-foot and anterior-posterior) span the sagittal plane, where the "
       "mask is a two-dimensional pattern; a transverse or coronal layer holds the readout and one phase encoding, so the "
       "mask is a set of lines there",
       RECIPE + "; the nine other methods use the settings frozen on the brain T1 + FLAIR tuning subject (T2 takes the FLAIR values)"]
if args.columns:
    CAP.append("columns drawn: " + ", ".join(LABELS) + "; not drawn: " + ", ".join(record["columns_not_drawn"])
               + "; bold marks are among the drawn columns; layers and boxes as in the figure with all eleven columns")
if ARROW:
    CAP.append("red arrow in the magnified image box: the largest error of that panel's own error box (7x7 local mean); "
               "reference panel: the largest median error of the drawn reconstructions other than ZF; at least "
               f"{inner_used} voxels inside the tissue outline and {args.arrow_margin} pixels inside the box")


def wrap(parts, width_in, fs):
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
top_in = cap_y + 0.10 + (args.title_fs * 1.2 + 4) / 72
if args.caption:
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


def label(a, text, bold=False, line=0, fs=12, hh=None, color="white"):
    dy = line * fs * 1.28 / 72 / hh if line else 0.0
    t = a.text(0.025, 0.975 - dy, text, transform=a.transAxes, ha="left", va="top", color=color, fontsize=fs,
               fontweight="bold" if bold else "normal")
    t.set_path_effects([pe.withStroke(linewidth=2.5, foreground="black")])


def outline_box(a, z):
    a.add_patch(Rectangle((z["x0"] - 0.5, z["y0"] - 0.5), z["w"], z["h"], fill=False, ec=ZC, lw=ZLW))


IMKW = dict(origin="upper", aspect="auto")


def arrow_at(a, pt, z):
    """an arrow whose head sits at pt (crop pixel x, y), the tail towards the centre of the box"""
    x, y = pt
    v, L = np.array([z["w"] / 2 - x, z["h"] / 2 - y], float), 13.0
    n = float(np.hypot(*v))
    v = v / n * L if n > 4 else np.array([L, L]) / 1.4
    a.annotate("", xy=(x, y), xytext=(x + v[0], y + v[1]),
               arrowprops=dict(arrowstyle="-|>", color=args.arrow_color, lw=1.8, mutation_scale=13, shrinkA=0, shrinkB=1))


y, im = top_in, None
for k, (r, h, eh) in enumerate(zip(rows, hs, ehs)):
    c, z = r["c"], r["zoom"]
    gkw = dict(cmap="gray", vmin=0, vmax=r["vmax"], **IMKW)
    for j in range(ncol):
        x = j * (pw + gap)
        a = axes_at(x, y, pw, h)
        bL = axes_at(x, y + h + gap, half, eh)
        bR = axes_at(x + half + zgap, y + h + gap, half, eh)
        if j == 0:
            a.imshow(r["g2"], **gkw)
            outline_box(a, z)
            label(a, r["pname"], bold=True, fs=13)
            label(a, c, bold=True, line=1, fs=13, hh=h)
            bL.imshow(crop(r["g2"], z), **gkw)
            if ARROW:
                arrow_at(bL, r["arrow"], z)
                bL.set_xlim(-0.5, z["w"] - 0.5); bL.set_ylim(z["h"] - 0.5, -0.5)
            zframe(bL)
            bR.set_facecolor("black")
            max_, mfn_ = PLANE_FN[MASK_OF[r["pname"]]]
            mk_ = mfn_(mask3, kcen[max_])
            bR.imshow(np.rot90(mk_) if r["pname"] in MASK_ROT else mk_, cmap="gray", vmin=0, vmax=1, interpolation="nearest", **IMKW)
            if k == 0:
                a.set_title("Reference", fontsize=args.title_fs, pad=4)
            continue
        lab = LABELS[j - 1]
        v = r["fn"](vol[c][lab], r["idx"])
        a.imshow(v, **gkw)
        outline_box(a, z)
        n = r["num"][lab]
        for i, (txt, met) in enumerate(((f"{n['psnr']:.2f} dB", "psnr"), (f"SSIM {n['ssim']:.4f}", "ssim"),
                                         (f"NMSE {n['nmse']:.5f}", "nmse"))):
            label(a, txt, bold=lab == r["best"][met], line=i, fs=10.5, hh=h, color=METRIC_COLOR)
        bL.imshow(crop(v, z), **gkw)
        im = bR.imshow(crop(r["err"][lab] * r["emask"], z), cmap=args.err_cmap, vmin=0.0, vmax=args.err_vmax, **IMKW)
        if ARROW:
            arrow_at(bL, r["arrow_own"][lab][0], z)
            bL.set_xlim(-0.5, z["w"] - 0.5); bL.set_ylim(z["h"] - 0.5, -0.5)
        zframe(bL); zframe(bR)
        if k == 0:
            a.set_title(lab if "SPIRiT" in lab else lab.upper(), fontsize=args.title_fs, pad=4)
    if k == 0:           # one grey bar in units of each row's own window, one error bar (same scale in every row)
        x_cb = (ncol * pw + (ncol - 1) * gap + cbpad) / fw
        e0 = y + h + gap + 0.04
        gsm = ScalarMappable(norm=Normalize(0, 1), cmap="gray")
        # error-bar ticks, the rule of the acceleration figures: the first of 4, 3, 5, 2 equal steps with at most 3 decimals
        n_et = next((n for n in (4, 3, 5, 2) if abs(round(args.err_vmax / n, 3) - args.err_vmax / n) < 1e-9), 4)
        for handle, t0, t1, tk, lab_ in ((gsm, y, y + h - CBTRIM, np.linspace(0, 1, 5), "intensity / row window"),
                                         (im, e0, y + h + gap + eh, np.arange(0, n_et + 1) * args.err_vmax / n_et, "|error| / max reference")):
            cax = fig.add_axes([x_cb, 1 - t1 / fh, cbw / fw, (t1 - t0) / fh])
            cb = fig.colorbar(handle, cax=cax, ticks=tk)
            cb.ax.tick_params(labelsize=9.5)
            cb.set_label(lab_, fontsize=10)
    y += h + eh + 2 * gap

fig.suptitle(TITLE, fontsize=13, fontweight="bold", y=1 - 0.10 / fh, va="top")
if args.caption:
    fig.text(0.5, 1 - cap_y / fh, "\n".join(cap_lines), ha="center", va="top", fontsize=11, linespacing=1.32)

stem = (f"knee_s{SI:02d}_t1t2_af12_three_planes_" + "_".join(str(sl_idx[p]) for p, _, _ in PLANES) + f"_afformat_{ED}"
        + ("_pefirst" if args.plane_order == "pe_first" else "") + (f"_cols{len(LABELS)}" if args.columns else "") + ("_maskswap" if args.mask_swap else "") + ("_maskrot" if MASK_ROT else "") + ("_slgap" if args.slice_rule == "gap" else "") + {"maxerr": "_boxmaxerr", "gap": "_boxgap", "centre": ""}[args.box_rule] + (f"_box{BOX}" if BOX != 48 else "")
        + f"_err{args.err_vmax:g}" + (f"_{args.err_cmap}" if args.err_cmap != "inferno" else "")
        + (f"_arrow_own_in{inner_used}" if ARROW else "") + ("" if args.caption else "_nocap"))
record.update(title=TITLE, caption_in_figure=bool(args.caption), caption=CAP,
              error_display=dict(vmax=args.err_vmax, cmap=args.err_cmap), png_dpi=args.png_dpi,
              pdf_image_dpi=args.pdf_dpi if args.pdf else None, mask=dict(plane_points=NPL, sampled_points=NSAMP))
(art / f"{stem}_caption.txt").write_text(TITLE + "\n\n" + "\n".join(CAP) + "\n")
if ARROW:
    record["arrows"] = [dict(plane=r["pname"], contrast=r["c"], reference_panel_crop_xy=r["arrow"], median_error=r["arrow_gap"],
                             per_panel={lab: dict(crop_xy=p_, local_mean_error=e_) for lab, (p_, e_) in r["arrow_own"].items()},
                             candidate_pixels=r["arrow_candidates"]) for r in rows]
fig.savefig(art / f"{stem}.png", dpi=args.png_dpi)
if args.pdf:
    fig.savefig(art / f"{stem}.pdf", dpi=args.pdf_dpi)
plt.close(fig)
from PIL import Image  # noqa: E402
Image.MAX_IMAGE_PIXELS = None
with Image.open(art / f"{stem}.png") as I:
    log("figure size (px):", I.size)
    I.convert("RGB").resize((2000, round(2000 * I.height / I.width)), Image.LANCZOS).save(art / f"{stem}_preview.jpg", quality=90)

log(f"\nMC-GS on each row (rank among the {len(LABELS)} columns; margin over the best other column):")
all_first, cells = True, 0
for r in rows:
    rank = {m: 1 + sorted(LABELS, key=lambda lab: r["num"][lab][m], reverse=m != "nmse").index(MC) for m in METRICS}
    ru = {m: (min if m == "nmse" else max)((lab for lab in LABELS if lab != MC), key=lambda lab: r["num"][lab][m]) for m in METRICS}
    all_first &= all(v == 1 for v in rank.values())
    cells += sum(v == 1 for v in rank.values())
    record["rows"].append(dict(plane=r["pname"], index=r["idx"], contrast=r["c"], numbers=r["num"], best=r["best"],
                               mcgs_rank=rank, mcgs_margin=r["margin"], best_other=ru, window=r["vmax"]))
    n = r["num"][MC]
    log(f"  {r['pname']:<10} {r['idx']:>3} {r['c']:<3}  PSNR {n['psnr']:.3f} dB #{rank['psnr']} ({r['margin']['psnr']:+.3f} vs {ru['psnr']})"
        f"  SSIM {n['ssim']:.4f} #{rank['ssim']} ({r['margin']['ssim']:+.4f} vs {ru['ssim']})"
        f"  NMSE {n['nmse']:.5f} #{rank['nmse']} ({r['margin']['nmse']:+.5f} vs {ru['nmse']})")
record["mcgs_first_on_every_row_and_metric"] = bool(all_first)
record["mcgs_first_cells_of_18"] = int(cells)
record["figure"] = f"{stem}.png"
(art / f"record_{stem}.json").write_text(json.dumps(record, indent=2))
log(f"MC-GS first in {cells} of 18 panel cells (6 rows x PSNR / SSIM / NMSE)")
outs = [f"{stem}.png", f"{stem}_preview.jpg", f"record_{stem}.json", f"{stem}_caption.txt"] + ([f"{stem}.pdf"] if args.pdf else [])
sums = {n: sha(art / n) for n in outs}
(art / f"SHA256SUMS_{stem}").write_text("".join(f"{sums[n]}  {n}\n" for n in outs))
if args.draft:
    log("draft: no server copy")
    log("AFFORMAT_DONE", stem)
    raise SystemExit(0)
dest = OUT / "gen/figures_afformat"
dest.mkdir(parents=True, exist_ok=True)
assert not any((dest / n).exists() for n in outs), f"{dest} already holds {stem}; nothing is overwritten"
for n in outs + [f"SHA256SUMS_{stem}"]:
    shutil.copy2(art / n, dest / n)
shutil.copy2(Path(__file__).resolve(), dest / f"{stem}_script.py")
log("server copy:", dest, "verified" if all(sha(dest / n) == sums[n] for n in outs) else "CHECKSUM MISMATCH")
for n in outs:
    log(f"  {os.path.getsize(art / n) / 2 ** 20:7.1f} MiB  {n}")
log("AFFORMAT_DONE", stem)
