#!/usr/bin/env python3
"""fig_gen_11methods.py -- (CPU) UIH knee generalisation study, AF12: reference and all methods of one subject
(11 at first; with the further comparison methods of recon_extra.py the column count and the file stem follow the
number of methods, the short names of the statistics figure are used and the type is set smaller).

The layout of uih_knee_t1t2_20261125/fig_knee_11methods.py (per contrast: the sagittal layer through the centroid of
the tissue mask, a magnified box of it, the absolute error against the reference; 183 mm, 600 dpi, grey [0, 1] after
division by the 99.9th percentile of the reference, error [0, 0.1] inferno), with two changes:
  * MC-GS and GS-single are taken from the chosen recipe (--edition knee = frozen on S06, brain = brain recipe,
    knee2 = knee tuning loop 2 frozen 2026-12-04, held-out subjects only; knee3 = knee2 + T2-guided directional TV
    on T1, patched trainer copy trainer_k2t1, held-out subjects only; knee4 = knee3 with the weight floor of the
    T1-guided directional TV on T2 at -0.8, S06 and held-out subjects);
  * arrows, by the rule for volunteer figures (user, 2026-11-26): only in the magnified image boxes, one per panel,
    at THAT panel's own largest error inside the box (7 x 7 local mean, at least --arrow_margin pixels inside the box,
    inside the tissue mask); in the reference panel at the largest median error of the reconstructions other than
    zero-filled. --no_arrow leaves them out.
Options added 2026-12-06 (user, on the S15 figure: "Change the colorbar range to [0, 0.13], and then use the zoom-in
function to display the largest area of the error map"); the defaults reproduce the earlier figures:
  --emax 0.13        error range [0, 0.13]; the file stem gets _err0.13
  --box_rule maxerr  the magnified box (one box, shared by T1 and T2, in the same sagittal layer) is put where the error
                     is largest: the box mean of the MEDIAN absolute error of the reconstructions other than
                     zero-filled, T1 + T2 summed, with the whole box at least --box_inner voxels inside the tissue
                     outline (the rule of the different-mask figure of 2026-12-03); the file stem gets _boxmaxerr.
                     Default "centre" = the box around the centroid of the tissue mask, as before.
The numbers under the method names are the scores of collect_gen.py (one function, one reference; cached).

  gpu.py run --cpu -- @python autoresearch/uih_knee_generalize_20261130/fig_gen_11methods.py 7 --edition knee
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
import numpy as np      # noqa: E402
import matplotlib       # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
from matplotlib.patches import Rectangle           # noqa: E402
from scipy import ndimage as nd                    # noqa: E402

import collect_gen as cg                            # noqa: E402  (sets the thread limits, scoring, file names)

ap = argparse.ArgumentParser()
ap.add_argument("subject", type=int)
ap.add_argument("--edition", choices=("knee", "brain", "knee2", "knee3", "knee4"), default="knee")
ap.add_argument("--box", type=int, default=56)
ap.add_argument("--emax", type=float, default=0.1)
ap.add_argument("--box_rule", choices=("centre", "maxerr"), default="centre")
ap.add_argument("--box_inner", type=int, default=8, help="maxerr: the whole box is at least this many voxels inside the tissue outline")
ap.add_argument("--no_arrow", action="store_true")
ap.add_argument("--arrow_margin", type=int, default=8)
ap.add_argument("--arrow_color", default="#00E5FF")
ap.add_argument("--methods", choices=("all", "af"), default="all",
                help="af = only the methods of the acceleration-factor study (ZF, nine comparison methods, MC-GS), with "
                     "its names; the file stem gets _afaligned (user, 2026-12-02: align with that study)")
a = ap.parse_args()
SI, ED, BOX, EMAX = a.subject, a.edition, a.box, a.emax
TAGS = cg.EDITIONS[ED]
OUT, RES = cg.OUT, cg.RES
REC = OUT / f"arms/topics/knee_s{SI:02d}_af12/recon"
ART = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
# column order (grouped by family) and the short names of the statistics figure
ORDER_OTHERS = ["Zero-filled", "CG-SENSE", "CS-SENSE", "L1-wavelet SENSE", "Joint CS-SENSE", "Multi-contrast LLR", "SPIRiT",
                "PnP-BM4D", "ZS-SSDU", "3D-DIP", "3D-INR", "MC-INR"]
assert set(n for n, _ in cg.ARMS) | set(cg.EXTRA) <= set(ORDER_OTHERS), "a comparison method has no column"
EXTRA = {} if a.methods == "af" else cg.EXTRA           # the further methods are not in the acceleration-factor study
NMETH = len([n for n in ORDER_OTHERS if n in dict(cg.ARMS) or n in EXTRA]) + 2
STEM = (f"knee_s{SI:02d}_t1t2_af12_{NMETH}methods_{ED}" + ("_afaligned" if a.methods == "af" else "")
        + ("_boxmaxerr" if a.box_rule == "maxerr" else "") + ("" if a.no_arrow else "_ownarrow")
        + ("" if EMAX == 0.1 else f"_err{EMAX:g}"))
SHORT = {"Zero-filled": "ZF", "Joint CS-SENSE": "Joint SENSE", "SPIRiT": "L1-SPIRiT", "L1-wavelet SENSE": "L1-Wavelet",
         "Multi-contrast LLR": "MC-LLR"} if (NMETH > 11 or a.methods == "af") else {}
plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
                     "font.size": 5.5, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "figure.facecolor": "white", "savefig.facecolor": "white"})


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def box_peak(err, tissue, y0, z0):
    """(row, column) inside the box of the largest 7 x 7 local mean of err, at least arrow_margin pixels inside the box"""
    sm = nd.uniform_filter(err.astype(np.float64), 7, mode="nearest")[y0:y0 + BOX, z0:z0 + BOX]
    ok = np.zeros((BOX, BOX), bool)
    m = a.arrow_margin
    ok[m:BOX - m, m:BOX - m] = tissue[y0 + m:y0 + BOX - m, z0 + m:z0 + BOX - m]
    assert ok.any(), "no candidate point for the arrow inside the box"
    sm = np.where(ok, sm, -1.0)
    r, c = np.unravel_index(int(np.argmax(sm)), sm.shape)
    return int(r), int(c), float(sm[r, c])


def arrow_at(ax, r, c):
    """arrow whose head sits at box pixel (row r, column c); the tail points away from it towards the box centre"""
    v = np.array([BOX / 2 - c, BOX / 2 - r], float)
    v = v / np.linalg.norm(v) if np.linalg.norm(v) > 1e-6 else np.array([0.7071, 0.7071])
    tail = np.array([c, r], float) + v * 0.30 * BOX
    ax.annotate("", xy=(c, r), xytext=tuple(tail), xycoords="data", textcoords="data",
                arrowprops=dict(arrowstyle="-|>", color=a.arrow_color, lw=0.7, mutation_scale=5, shrinkA=0, shrinkB=0))


def main():
    j = np.load(cg.full_npz(SI, TAGS))
    info = {"subject": "S%02d" % SI, "edition": ED, "error_max": EMAX, "box": BOX, "scores": {}, "arrows": {}}
    D = {}
    for c, key, fl in (("T1", "T1", "T1"), ("T2", "FL", "FLAIR")):
        gt = j[f"gt{key}"].astype(np.float64)
        sc = np.percentile(gt, 99.9)
        gt = gt / sc
        ref = gt.astype(np.float32)
        head = cg.head_mask(ref)
        found, sco = {}, {}
        for name, pat in cg.ARMS:
            hit = sorted(REC.glob(f"{pat}_{fl}_complex.npy"))
            assert len(hit) <= 1, (name, [h.name for h in hit])
            found[name] = hit[0] if hit else None
        for name, sel in EXTRA.items():                     # the further comparison methods (recon_extra.py)
            p = cg.EXTRA_DIR / f"knee_s{SI:02d}_af12/recon/{sel['method']}{sel[c]}_{fl}_complex.npy"
            found[name] = p if p.exists() else None
        vols = []
        for name in [n for n in ORDER_OTHERS if n in found]:
            p = found[name]
            v = np.abs(np.load(p)) if p is not None else None
            vols.append((name, v))
            if p is not None:
                sco[name] = cg.cached(p, None, lambda: cg.score(v, ref, head))
        ps = RES / f"{cg.exp(SI, 'single_' + c, TAGS[c])}_volumes.npz"
        pj = cg.full_npz(SI, TAGS)
        for name, p, member in (("GS-single", ps, "rec"), ("MC-GS", pj, f"rec{key}")):
            v = np.load(p)[member].astype(np.float64) / sc
            vols.append((name, v))
            sco[name] = cg.cached(p, member, lambda: cg.score(v, ref, head))
        info["scores"][c] = {n: {"psnr": s["head_psnr"], "ssim": s["head_ssim"]} for n, s in sco.items()}
        D[c] = dict(gt=gt, vols=vols, head=head)
    mask = D["T1"]["gt"] > 0.05
    xs = int(round(nd.center_of_mass(mask)[0]))
    cy, cz = (int(round(v)) for v in nd.center_of_mass(mask[xs]))
    nx, ny, nz = mask.shape
    y0, z0 = min(max(cy - BOX // 2, 0), ny - BOX), min(max(cz - BOX // 2, 0), nz - BOX)
    info["layer"] = {"sagittal_x": xs, "box_y0": y0, "box_z0": z0}
    if a.box_rule == "maxerr":
        centre_box = (y0, z0)
        med2 = {c: np.median([np.abs(np.asarray(v[xs]) - D[c]["gt"][xs]) for n, v in D[c]["vols"]
                              if v is not None and n != "Zero-filled"], axis=0) for c in D}
        tot = med2["T1"] + med2["T2"]
        outline = nd.binary_fill_holes(D["T1"]["head"][xs] | D["T2"]["head"][xs])
        deep = nd.distance_transform_edt(outline) >= a.box_inner

        def boxsum(m):                                      # sum over every BOX x BOX window, index = upper left corner
            q = np.pad(np.cumsum(np.cumsum(m.astype(np.float64), 0), 1), ((1, 0), (1, 0)))
            return q[BOX:, BOX:] - q[:-BOX, BOX:] - q[BOX:, :-BOX] + q[:-BOX, :-BOX]

        mean_e, inside = boxsum(tot) / BOX ** 2, boxsum(deep) > BOX ** 2 - 0.5
        assert inside.any(), f"no {BOX}-voxel box lies {a.box_inner} voxels inside the tissue outline; lower --box_inner"
        y0, z0 = (int(v) for v in np.unravel_index(int(np.argmax(np.where(inside, mean_e, -1.0))), mean_e.shape))
        bm = {c: {n: float(np.abs(np.asarray(v[xs]) - D[c]["gt"][xs])[y0:y0 + BOX, z0:z0 + BOX].mean())
                  for n, v in D[c]["vols"] if v is not None} for c in D}
        info["layer"] = {"sagittal_x": xs, "box_y0": y0, "box_z0": z0}
        info["box_rule"] = {"rule": "maxerr", "box_inner": a.box_inner, "candidates": int(inside.sum()),
                            "box_mean_median_error_T1_plus_T2": float(mean_e[y0, z0]),
                            "same_quantity_in_the_centre_box": float(mean_e[centre_box]), "centre_box": list(centre_box),
                            "box_mean_error": bm,
                            "lowest_box_mean_error": {c: min(bm[c], key=bm[c].get) for c in bm}}
        print("box rule maxerr:", json.dumps(info["box_rule"]))

    ncol = 1 + len(D["T1"]["vols"])                         # reference + every method
    FS_NAME, FS_NUM = (5.3, 4.8) if ncol <= 12 else (4.6, 4.2)
    W = 183 / 25.4
    L, R, G, HT, GAP = 0.16, 0.36, 0.02, 0.30, 0.10
    pw = (W - L - R - (ncol - 1) * G) / ncol
    h1, h2 = pw * ny / nz, pw
    blk = HT + 2 * h1 + h2 + 2 * G
    H = 2 * blk + GAP + 0.02
    fig = plt.figure(figsize=(W, H))
    him = her = None

    def axes(ci, top, h):
        ax = fig.add_axes([(L + ci * (pw + G)) / W, 1 - (top + h) / H, pw / W, h / H])
        ax.set_axis_off()
        return ax

    for bi, c in enumerate(("T1", "T2")):
        top = bi * (blk + GAP)
        gt = D[c]["gt"]
        tissue = D[c]["head"][xs]
        sco = info["scores"][c]
        best = {k: max(sco, key=lambda n: sco[n][k]) for k in ("psnr", "ssim")} if sco else {}
        errs = {name: np.abs(np.asarray(v[xs]) - gt[xs]) for name, v in D[c]["vols"] if v is not None}
        med = np.median([e for n, e in errs.items() if n != "Zero-filled"], axis=0)
        info["arrows"][c] = {}
        fig.text(0.01 / W, 1 - (top + 0.02) / H, "ab"[bi], fontsize=8, fontweight="bold", ha="left", va="top")
        fig.text(0.09 / W, 1 - (top + HT + h1 / 2) / H, c, rotation=90, ha="center", va="center", fontsize=6.5)
        for ci, (name, v) in enumerate([("Reference", gt)] + D[c]["vols"]):
            xc = (L + ci * (pw + G) + pw / 2) / W
            fig.text(xc, 1 - (top + 0.13) / H, SHORT.get(name, name), ha="center", va="bottom", fontsize=FS_NAME)
            if name in sco:
                for k, yy, fmt in (("psnr", 0.20, "%.2f dB"), ("ssim", 0.27, "%.4f")):
                    fig.text(xc, 1 - (top + yy) / H, fmt % sco[name][k], ha="center", va="bottom", fontsize=FS_NUM,
                             fontweight="bold" if best[k] == name else "normal")
            if v is None:
                continue
            sl = np.asarray(v[xs])
            ax = axes(ci, top + HT, h1)
            him = ax.imshow(sl, cmap="gray", vmin=0, vmax=1, interpolation="nearest", aspect="auto")
            ax.add_patch(Rectangle((z0 - 0.5, y0 - 0.5), BOX, BOX, fill=False, ec="#E64B35", lw=0.4))
            ax = axes(ci, top + HT + h1 + G, h2)
            ax.imshow(sl[y0:y0 + BOX, z0:z0 + BOX], cmap="gray", vmin=0, vmax=1, interpolation="nearest", aspect="auto")
            if not a.no_arrow:
                r_, c_, e_ = box_peak(med if ci == 0 else errs[name], tissue, y0, z0)
                arrow_at(ax, r_, c_)
                ax.set_xlim(-0.5, BOX - 0.5)
                ax.set_ylim(BOX - 0.5, -0.5)
                info["arrows"][c][name] = {"box_row": r_, "box_col": c_, "local_mean_error": e_}
            if ci:
                ax = axes(ci, top + HT + h1 + h2 + 2 * G, h1)
                her = ax.imshow(errs[name], cmap="inferno", vmin=0, vmax=EMAX, interpolation="nearest", aspect="auto")
        xb = (L + ncol * pw + (ncol - 1) * G + 0.04) / W
        cax = fig.add_axes([xb, 1 - (top + HT + h1) / H, 0.04 / W, h1 / H])
        cb1 = fig.colorbar(him, cax=cax)
        cax = fig.add_axes([xb, 1 - (top + blk) / H, 0.04 / W, h1 / H])
        cb2 = fig.colorbar(her, cax=cax)
        cb2.set_label("Absolute error", fontsize=5, labelpad=1)
        if EMAX != 0.1:                                     # show the upper end of a range that is not the default
            cb2.set_ticks([float(t) for t in np.arange(0, EMAX - 0.02, 0.05)] + [EMAX])
        for b in (cb1, cb2):
            b.outline.set_linewidth(0.3)
            b.ax.tick_params(labelsize=4.5, width=0.3, length=1.2, pad=1)

    fig.savefig(ART / f"{STEM}.png", dpi=600)
    fig.savefig(ART / f"{STEM}.pdf")
    plt.close(fig)
    missing = sorted({n for c in D for n, v in D[c]["vols"] if v is None})
    recipe = {"knee": "MC-GS and GS-single use the recipe that was tuned on subject S06 and then frozen (brain recipe "
                      "with the total-variation weight at 0 and the edge-coupling weight at 0.0005; GS-single: "
                      "total-variation weight 0.00875 for T1 and 0 for T2)",
              "brain": "MC-GS and GS-single use the brain T1 + T2 recipe unchanged; nothing was tuned on the knee",
              "knee2": "MC-GS uses the knee recipe tuned further on subject S06 and then frozen (total-variation weight 0, "
                       "edge-coupling weight 0.0005, T1-guided directional total variation on T2 with weight 0.01 and "
                       "weight floor 0); GS-single uses its best settings on S06 (total-variation weight 0.00875 for T1 "
                       "and 0 for T2)",
              "knee3": "MC-GS uses the knee recipe tuned further on subject S06 and then frozen (total-variation weight 0, "
                       "edge-coupling weight 0.0005, directional total variation in both directions, T1-guided on T2 and "
                       "T2-guided on T1, each with weight 0.01 and weight floor 0); GS-single uses its best settings on S06 "
                       "(total-variation weight 0.00875 for T1 and 0 for T2)",
              "knee4": "MC-GS uses the knee recipe tuned further on subject S06 and then frozen (total-variation weight 0, "
                       "edge-coupling weight 0.0005, directional total variation in both directions with weight 0.01 each: "
                       "T2-guided on T1 with weight floor 0, and T1-guided on T2 with weight floor -0.8, which rewards a T2 edge at "
                       "a strong T1 edge); GS-single uses its best settings on S06 (total-variation weight 0.00875 for T1 and 0 "
                       "for T2). The held-out subjects were scored once for each of three successive frozen recipes of this "
                       "tuning loop; every setting was chosen on S06"}[ED]
    role = "the subject on which that recipe was tuned" if (SI == cg.DEV and ED in ("knee", "knee2", "knee3", "knee4")) else \
        ("a held-out subject" if SI in cg.HELD else "the first knee subject")
    n_rec = len(D["T1"]["vols"])
    new = [SHORT.get(n, n) for n in ("L1-wavelet SENSE", "Multi-contrast LLR", "PnP-BM4D") if n in EXTRA]
    legend = (
        f"UIH 3D knee, subject S{SI:02d} ({role}), T1 (a) and T2 (b), retrospective 12-fold undersampling "
        f"(variable-density Poisson, 24 x 24 centre block, one mask for both contrasts): reference, zero-filled (ZF, not "
        f"counted as a comparison method), {n_rec - 2} comparison methods and MC-GS. Rows "
        f"per contrast: sagittal layer at readout index {xs} of {nx}; the {BOX}-voxel box (red) magnified"
        + (f" (placed where the error is largest: the mean over the box of the median absolute error of the {n_rec - 1} "
           f"reconstructions other than zero-filled, T1 and T2 summed, with the whole box at least {a.box_inner} voxels "
           f"inside the tissue outline)" if a.box_rule == "maxerr" else "") + "; absolute "
        f"error against the reference, [0, {EMAX}], inferno. Images divided by the 99.9th percentile of the reference, "
        f"grey scale [0, 1]. Numbers: PSNR and SSIM inside the tissue mask over the whole volume, all methods scored by "
        f"one function against the same reference; best in bold. "
        + ("" if a.no_arrow else
           f"Arrows (magnified boxes only): the largest error of that panel inside the box (7 x 7 local mean, at least "
           f"{a.arrow_margin} pixels from the box edge, inside the tissue mask); in the reference panel, the largest "
           f"median error of the {n_rec - 1} reconstructions other than zero-filled. ")
        + f"{recipe}. CG-SENSE, CS-SENSE (total variation), Joint SENSE, L1-SPIRiT, ZS-SSDU, 3D-DIP, 3D-INR and MC-INR use "
        f"the settings frozen on the brain T1 + FLAIR tuning subject (T2 takes the FLAIR values)"
        + (f"; {', '.join(new)} use the settings chosen on S06 and then frozen" if new else "")
        + ("; the method set and names are those of the acceleration-factor study (T1 + FLAIR, AF12 to AF24)"
           if a.methods == "af" else "")
        + ". The non-Gaussian methods were not told which k-space lines are unacquired. The T2 reference is the "
        f"partial-Fourier zero-filled image. One seed."
        + (f" Not run: {', '.join(missing)}." if missing else "") + "\n")
    (ART / f"{STEM}_legend.txt").write_text(legend)
    json.dump(info, open(ART / f"{STEM}_params.json", "w"), indent=1)
    names = [STEM + s for s in (".png", ".pdf", "_legend.txt", "_params.json")]
    sums = {n: sha256(ART / n) for n in names}
    (ART / f"SHA256SUMS_{STEM}").write_text("".join(f"{sums[n]}  {n}\n" for n in names))
    dest = OUT / "gen/figures"
    dest.mkdir(parents=True, exist_ok=True)
    assert not any((dest / n).exists() for n in names), f"{dest} already holds {STEM}; nothing is overwritten"
    for n in names + [f"SHA256SUMS_{STEM}"]:
        shutil.copy2(ART / n, dest / n)
    print("server copy:", dest, "verified" if all(sha256(dest / n) == sums[n] for n in names) else "CHECKSUM MISMATCH")
    print("missing:", missing)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
