#!/usr/bin/env python3
"""lesion_subtraction.py -- (CPU) lesion fidelity and the subtraction image (enhanced - plain) of every method at AF12.

Question: does a reconstruction keep the lesion and its enhancement, and does a JOINT model carry signal from one scan
into the other? Nothing is reconstructed or rescored here; the saved volumes of the tables are read.

Subjects: the test subjects (topic_af12 of this study) and "record" (the AF12 record topic; MC-GS was tuned on it, so
it is a development case, listed apart). Volumes: the ones of the subject's table (swept arms at their best lambda /
kernel by head PSNR per scan; 3D-DIP / 3D-INR = output-support versions; MC-GS = tuned final config; the registered
recipe is kept as an extra row). Gate: the head PSNR recomputed here must equal the table value of every volume.

Gauges. The scorer's gauge is |volume| / scale_<scan> (one scale per scan); metrics of ONE scan use it unchanged
(PSNR peak = max of the truth, SSIM = the scorer's map: 7^3 window, data_range = that max). The SUBTRACTION needs one
gauge for both scans: each scan is divided by its reference level (75th percentile of the truth in the inner region,
as lesion_find.py), the same factor for the truth and for every method, so
    D_method = post_method / ref_post - pre_method / ref_pre,   D_truth likewise;  unit = the bright-tissue level.
Regions (all from the truth; evaluation only): head H = scorer head mask of both scans; lesion L (lesion_roi.npz, or
the record study's lesion core); lesion region LR = L and the 8 voxels around it, inside H; strongly enhancing set
E = H and gaussian(D_truth, 1) > 0.5 (vessels, sinuses, enhancing tumour).
Numbers per method:
  LR PSNR / SSIM / NMSE of the plain scan and of the enhanced scan
  D-RMSE over LR and over H (x100 = percent of the bright-tissue level), correlation of D with the truth D over H
  mean D in L, truth and method (does a non-enhancing lesion stay non-enhancing, does an enhancing one keep its gain)
  on E: leak_pre  = mean(pre error)  / mean(D_truth)   > 0: enhancement appears in the plain scan
        leak_post = mean(post error) / mean(D_truth)   < 0: enhancement is lost in the enhanced scan
        recovery  = mean(D_method) / mean(D_truth) = 1 + leak_post - leak_pre
  GS-single reconstructs the two scans separately and is the no-coupling control for MC-GS.
  gpu.py run --cpu -- @python autoresearch/ce_prepost_testset_20261124/lesion_subtraction.py --subjects record,A,B
Writes lesion_<subject>.json / .md and sub_<subject>.png (+ .pdf, 600 dpi) to <OUT>/lesion_analysis/ and the artifact
dir. No clock value is read or written.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy import ndimage as ndi
from skimage.metrics import structural_similarity

OUT = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_ce_prepost_testset_20261124")
ART = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
A12 = Path("/data0/congcong/code/GS/Results_20260908/CE_retro_cssense_af12")
A12_CMP = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_ce_af12_cmp_20261113/recon")
A12_TUNED = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_framework_ablation_20261110/trainer/results_arc/ta12_x1combo3_vol_volumes.npz")
A12_ROI = Path("/data0/congcong/code/GS/Results_20260908/CE_pre_post_contrast/lesion_candidates/enhance_rois_cssense.npz")
SCANS = ("pre", "post")
ORDER = ["ZF", "CG-SENSE", "CS-SENSE", "Joint SENSE", "L1-SPIRiT", "ZS-SSDU", "3D-DIP", "3D-INR", "MC-INR", "GS-single", "MC-GS"]
EXTRA = "MC-GS (registered)"
KEY = {"ZF": "zf", "CG-SENSE": "cgsense", "CS-SENSE": "cssense_o200", "Joint SENSE": "jcssense", "L1-SPIRiT": "spirit",
       "ZS-SSDU": "zsssdu", "3D-DIP": "dip", "3D-INR": "inr", "MC-INR": "mcinr", "GS-single": "gs_single"}
ap = argparse.ArgumentParser()
ap.add_argument("--subjects", required=True)
ap.add_argument("--erode", type=int, default=14)
ap.add_argument("--ring", type=int, default=8)
ap.add_argument("--ethr", type=float, default=0.5)
ap.add_argument("--box", type=int, default=64)
ap.add_argument("--gate_tol", type=float, default=0.01, help="dB, recomputed head PSNR against the table")
ap.add_argument("--no_fig", action="store_true")
a = ap.parse_args()
log = lambda *x: print(*x, flush=True)


def ball(r):
    g = np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1]
    return (g ** 2).sum(0) <= r * r


def inner_region(head, erode):
    er = ndi.binary_erosion(head, iterations=erode)
    lab, n = ndi.label(er)
    return lab == (1 + int(np.argmax(ndi.sum(er, lab, range(1, n + 1))))) if n else er


def load_mag(spec):
    if isinstance(spec, tuple):
        with np.load(spec[0], allow_pickle=False) as z:
            return np.abs(z[spec[1]]).astype(np.float32)
    return np.abs(np.load(spec)).astype(np.float32)


def setup_test(subj):
    T = OUT / "subjects" / subj / "topic_af12"
    R, S = T / "recon", OUT / "subjects" / subj / "cmp_support/recon"
    tp = OUT / "subjects" / subj / "tables" / f"table_{subj}.json"
    rp = OUT / "subjects" / subj / "lesion/lesion_roi.npz"
    if not tp.exists() or not rp.exists():
        return None, f"no {'table' if not tp.exists() else 'lesion region'} yet"
    row = {(r["method"], r["contrast"]): r for r in json.load(open(tp))["rows"]}
    P, want = {}, {}
    for c in SCANS:
        g = lambda k: row.get((k, c))
        if any(g(k) is None for k in list(KEY.values()) + ["gs_joint", "gs_joint_reg"]):
            return None, "table incomplete"
        P[c] = {"ZF": R / f"zf_{c}_complex.npy", "CG-SENSE": R / f"cgsense_{c}_complex.npy",
                "CS-SENSE": R / f"cssense_o200_lam{float(g('cssense_o200')['lam']):g}_{c}_complex.npy",
                "Joint SENSE": R / f"jcssense_o200_lam{float(g('jcssense')['lam']):g}_{c}_complex.npy",
                "L1-SPIRiT": R / f"spirit_ks{int(g('spirit')['ksize'])}_lam{float(g('spirit')['lam']):g}_{c}_complex.npy",
                "ZS-SSDU": R / f"zsssdu_{c}_complex.npy", "3D-DIP": S / f"dip_sup_b96_tv0.03_{c}_complex.npy",
                "3D-INR": S / f"inr_i10_n512_sup6_tv0.03_{c}_complex.npy", "MC-INR": R / f"mcinr_{c}_complex.npy",
                "GS-single": R / f"gs_single_{c}_mag.npy", "MC-GS": R / f"gs_joint_tuned_{c}_mag.npy", EXTRA: R / f"gs_joint_{c}_mag.npy"}
        want[c] = {lab: float(g(KEY[lab])["head_psnr"]) for lab in KEY}
        want[c]["MC-GS"], want[c][EXTRA] = float(g("gs_joint")["head_psnr"]), float(g("gs_joint_reg")["head_psnr"])
    with np.load(rp, allow_pickle=False) as z:
        les, seed, kind = z["lesion"].astype(bool), [int(v) for v in z["seed"]], str(z["kind"])
    return dict(topic=T, paths=P, want=want, lesion=les, seed=seed, kind=kind, centre=None, dev=False), ""


def setup_record():
    R = A12 / "recon"
    summ = json.load(open(A12 / "logs/summary.json"))
    P, want = {}, {}
    for c in SCANS:
        sel = {r["method"]: r for r in summ if r["contrast"] == c}
        P[c] = {"ZF": R / f"zf_{c}_complex.npy", "CG-SENSE": R / f"cgsense_{c}_complex.npy",
                "CS-SENSE": R / f"cssense_o200_lam{sel['cssense_o200']['lam']:g}_{c}_complex.npy",
                "Joint SENSE": R / f"jcssense_o200_lam{sel['jcssense']['lam']:g}_{c}_complex.npy",
                "L1-SPIRiT": R / f"spirit_ks{sel['spirit']['ksize']}_lam{sel['spirit']['lam']:g}_{c}_complex.npy",
                "ZS-SSDU": R / f"zsssdu_{c}_complex.npy", "3D-DIP": A12_CMP / f"dip_sup_b96_tv0.03_{c}_complex.npy",
                "3D-INR": A12_CMP / f"inr_i10_n512_sup6_tv0.03_{c}_complex.npy", "MC-INR": R / f"mcinr_{c}_complex.npy",
                "GS-single": R / f"gs_single_{c}_mag.npy", "MC-GS": (A12_TUNED, {"pre": "recT1", "post": "recFL"}[c]),
                EXTRA: R / f"gs_joint_{c}_mag.npy"}
        want[c] = {lab: float(sel[KEY[lab]]["head_psnr"]) for lab in KEY if lab not in ("3D-DIP", "3D-INR") and KEY[lab] in sel}
        if "gs_joint" in sel:
            want[c][EXTRA] = float(sel["gs_joint"]["head_psnr"])
    with np.load(A12_ROI, allow_pickle=False) as z:
        names = [str(n) for n in z["names"]]
        les = z[f"roi{names.index('病灶核心')}"] > 0
    return dict(topic=A12, paths=P, want=want, lesion=les, seed=[201, 131, 48], kind="t1dark (record study's lesion core)",
                centre=[201, 131, 48], dev=True), ""


def show(x):
    return np.rot90(x.T, 1)


def analyse(subj):
    S, why = setup_record() if subj == "record" else setup_test(subj)
    if S is None:
        log(f"SKIP {subj}: {why}")
        return None
    miss = [str(p) for c in SCANS for p in S["paths"][c].values() if not Path(p[0] if isinstance(p, tuple) else p).exists()]
    if miss:
        log(f"SKIP {subj}: missing volumes {miss[:4]}")
        return None
    sys.path.insert(0, str(S["topic"] / "scripts"))
    from diag_artefact.headonly import head_mask, head_psnr
    with np.load(S["topic"] / "sim/gt.npz") as g:
        sc = {c: float(g[f"scale_{c}"]) for c in SCANS}
        gt = {c: (np.abs(np.asarray(g[c])) / sc[c]).astype(np.float32) for c in SCANS}       # the scorer's gauge
    head = {c: head_mask(gt[c]).astype(bool) for c in SCANS}
    gmax = {c: float(gt[c].max()) for c in SCANS}
    inner = inner_region(head["pre"], a.erode)
    f = {c: 1.0 / float(np.percentile(gt[c][inner], 75)) for c in SCANS}                      # scorer gauge -> reference gauge
    les = S["lesion"]
    assert les.shape == gt["pre"].shape, (les.shape, gt["pre"].shape)
    H = head["pre"] & head["post"]
    ring = ndi.binary_dilation(les, structure=ball(a.ring)) & ~les
    LR = (les | ring) & H
    L = les & H
    Dt = gt["post"] * f["post"] - gt["pre"] * f["pre"]
    E = H & (ndi.gaussian_filter(Dt, 1.0) > a.ethr)
    idx = np.argwhere(LR)
    bb = tuple(slice(max(0, int(idx[:, k].min()) - 8), min(n, int(idx[:, k].max()) + 9)) for k, n in enumerate(LR.shape))
    cen = S["centre"] or [int(round(v)) for v in np.argwhere(L).mean(0)]
    geo = dict(lesion_voxels=int(L.sum()), lesion_region_voxels=int(LR.sum()), enhancing_set_voxels=int(E.sum()),
               enhancing_in_lesion_region=int((E & LR).sum()), head_voxels=int(H.sum()), centre=cen, kind=S["kind"],
               scale=sc, ref_factor=f, truth_D_mean_lesion=float(Dt[L].mean()), truth_D_mean_E=float(Dt[E].mean()),
               truth_pre_mean_lesion=float((gt["pre"] * f["pre"])[L].mean()), truth_post_mean_lesion=float((gt["post"] * f["post"])[L].mean()))
    log(f"{subj}: {json.dumps(geo)}")
    rows, keep, gate = {}, {}, {}
    for lab in ORDER + [EXTRA]:
        v = {c: load_mag(S["paths"][c][lab]) for c in SCANS}
        r = {}
        for c in SCANS:
            assert v[c].shape == gt[c].shape, (lab, c, v[c].shape)
            hp = head_psnr(v[c], gt[c], head[c], gmax[c])
            w = S["want"][c].get(lab)
            gate[f"{lab}:{c}"] = dict(recomputed=hp, table=w, ok=(w is None or abs(hp - w) <= a.gate_tol))
            d = v[c][LR].astype(np.float64) - gt[c][LR]
            r[f"lr_psnr_{c}"] = float(20 * np.log10(gmax[c]) - 10 * np.log10(np.mean(d ** 2)))
            r[f"lr_nmse_{c}"] = float(np.sum(d ** 2) / np.sum(gt[c][LR].astype(np.float64) ** 2))
            _, smap = structural_similarity(v[c][bb], gt[c][bb], data_range=gmax[c], full=True)
            r[f"lr_ssim_{c}"] = float(smap[LR[bb]].mean())
            r[f"head_psnr_{c}"] = hp
        Dm = v["post"] * f["post"] - v["pre"] * f["pre"]
        dd = (Dm - Dt).astype(np.float64)
        epre, epost = (v["pre"] - gt["pre"]).astype(np.float64) * f["pre"], (v["post"] - gt["post"]).astype(np.float64) * f["post"]
        mE = float(Dt[E].mean())
        r.update(d_rmse_lr=float(np.sqrt(np.mean(dd[LR] ** 2))), d_rmse_head=float(np.sqrt(np.mean(dd[H] ** 2))),
                 d_corr_head=float(np.corrcoef(Dm[H], Dt[H])[0, 1]), d_corr_lr=float(np.corrcoef(Dm[LR], Dt[LR])[0, 1]),
                 err_corr_head=float(np.corrcoef(epre[H], epost[H])[0, 1]),
                 d_mean_lesion=float(Dm[L].mean()), d_mean_lesion_truth=float(Dt[L].mean()),
                 leak_pre=float(epre[E].mean() / mE), leak_post=float(epost[E].mean() / mE), recovery=float(Dm[E].mean() / mE),
                 pre_mean_lesion=float((v["pre"] * f["pre"])[L].mean()), post_mean_lesion=float((v["post"] * f["post"])[L].mean()))
        rows[lab] = r
        z = cen[0]
        keep[lab] = dict(pre=(v["pre"][z] * f["pre"]).copy(), post=(v["post"][z] * f["post"]).copy(), D=Dm[z].copy())
        log(f"  {lab:20s} head {r['head_psnr_pre']:.3f} / {r['head_psnr_post']:.3f}  LR {r['lr_psnr_pre']:.3f} / {r['lr_psnr_post']:.3f}  "
            f"D-RMSE LR {100 * r['d_rmse_lr']:.2f} head {100 * r['d_rmse_head']:.2f}  recovery {r['recovery']:.3f} leak {r['leak_pre']:+.3f} / {r['leak_post']:+.3f}")
    bad = {k: g for k, g in gate.items() if not g["ok"]}
    assert not bad, f"{subj}: GAUGE MISMATCH {bad}"
    log(f"  gate: {sum(g['table'] is not None for g in gate.values())} volumes equal their table head PSNR within {a.gate_tol} dB; "
        f"no table value for {[k for k, g in gate.items() if g['table'] is None]}")
    res = dict(subject=subj, development_case=S["dev"], geometry=geo, rows=rows, gate=gate,
               volumes={c: {lab: str(p) for lab, p in S["paths"][c].items()} for c in SCANS})
    # ---------- table ----------
    cols = [("lr_psnr_pre", "LR PSNR plain (dB)", ".2f", 1, False), ("lr_psnr_post", "LR PSNR enh. (dB)", ".2f", 1, False),
            ("lr_ssim_pre", "LR SSIM plain", ".4f", 1, False), ("lr_ssim_post", "LR SSIM enh.", ".4f", 1, False),
            ("lr_nmse_pre", "LR NMSE plain", ".5f", 1, True), ("lr_nmse_post", "LR NMSE enh.", ".5f", 1, True),
            ("d_rmse_lr", "D-RMSE LR (%)", ".2f", 100, True), ("d_rmse_head", "D-RMSE head (%)", ".2f", 100, True),
            ("d_corr_head", "D corr. head", ".4f", 1, False), ("d_mean_lesion", "mean D in lesion (%)", ".2f", 100, None),
            ("recovery", "recovery on E (%)", ".1f", 100, None), ("leak_pre", "leak into plain (%)", "+.1f", 100, None),
            ("leak_post", "loss in enh. (%)", "+.1f", 100, None)]
    md = [f"## {subj}{' (development case: MC-GS was tuned on it)' if S['dev'] else ''} -- lesion: {S['kind']}", "",
          f"lesion {geo['lesion_voxels']} voxels, lesion region LR {geo['lesion_region_voxels']}, enhancing set E {geo['enhancing_set_voxels']} "
          f"({geo['enhancing_in_lesion_region']} of them in LR); truth mean D in the lesion {100 * geo['truth_D_mean_lesion']:.2f} %, on E "
          f"{100 * geo['truth_D_mean_E']:.1f} % of the bright-tissue level", "",
          "| method | " + " | ".join(c[1] for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for lab in ORDER + [EXTRA]:
        cells = []
        for k, _, fm, mul, lower in cols:
            t = f"{mul * rows[lab][k]:{fm}}"
            if lower is not None:
                best = (min if lower else max)(ORDER, key=lambda m: rows[m][k])
                t = f"**{t}**" if best == lab else t
            cells.append(t)
        md.append(f"| {lab} | " + " | ".join(cells) + " |")
    md += ["", f"truth: mean D in the lesion {100 * geo['truth_D_mean_lesion']:.2f} %; recovery 100 %, leak 0 %. Bold = best of the eleven (the extra row is not ranked)."]
    text = "\n".join(md) + "\n"
    for d in (OUT / "lesion_analysis", ART):
        d.mkdir(parents=True, exist_ok=True)
        (d / f"lesion_{subj}.md").write_text(text)
        json.dump(res, open(d / f"lesion_{subj}.json", "w"), indent=1)
    log(text)
    if not a.no_fig:
        figure(subj, S, gt, f, les, cen, keep, rows, Dt)
    sys.path.pop(0)
    for k in [k for k in sys.modules if k.startswith("diag_artefact")]:
        del sys.modules[k]
    return res


def figure(subj, S, gt, f, les, cen, keep, rows, Dt):
    """one transverse plane through the lesion: truth + eleven methods; rows = plain, enhanced, subtraction, its error"""
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 5.5,
                         "pdf.fonttype": 42, "axes.linewidth": 0.4})
    z, cy, cx = cen
    ny, nx = gt["pre"].shape[1:]
    bx = min(a.box, ny, nx)
    y0, x0 = int(np.clip(cy - bx // 2, 0, ny - bx)), int(np.clip(cx - bx // 2, 0, nx - bx))
    cr = (slice(y0, y0 + bx), slice(x0, x0 + bx))
    tr = dict(pre=gt["pre"][z] * f["pre"], post=gt["post"][z] * f["post"], D=Dt[z])
    # windows: one per row, from the truth in the box (an enhancing mass would saturate a window shared with the plain scan)
    wtop = {c: float(np.clip(np.percentile(tr[c][cr], 99.7), 1.0, 5.0)) for c in SCANS}
    dtop = float(np.clip(np.percentile(tr["D"][cr], 99.7), 0.6, 5.0))
    stroke = [pe.withStroke(linewidth=0.9, foreground="black")]
    etop = 0.3
    labs = ["Truth"] + ORDER
    W = 183 / 25.4
    lm, rm, tm, bm, gap = 5.0 / 25.4, 8.0 / 25.4, 3.6 / 25.4, 0.8 / 25.4, 0.35 / 25.4
    pw = (W - lm - rm - gap * (len(labs) - 1)) / len(labs)
    Hh = tm + bm + 4 * pw + 3 * gap
    fig = plt.figure(figsize=(W, Hh))
    rown = ["Plain scan", "Enhanced", "Subtraction", "Sub. error"]
    for j, lab in enumerate(labs):
        src = tr if lab == "Truth" else keep[lab]
        for r in range(4):
            ax = fig.add_axes([(lm + j * (pw + gap)) / W, (bm + (3 - r) * (pw + gap)) / Hh, pw / W, pw / Hh])
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r < 2:
                ax.imshow(show(src[SCANS[r]][cr]), cmap="gray", vmin=0, vmax=wtop[SCANS[r]], origin="lower", interpolation="nearest")
            elif r == 2:
                ax.imshow(show(src["D"][cr]), cmap="gray", vmin=-0.3, vmax=dtop, origin="lower", interpolation="nearest")
            elif lab == "Truth":                    # context: the whole plane of the enhanced truth with the box
                ax.imshow(show(tr["post"]), cmap="gray", vmin=0, vmax=min(wtop["post"], 2.0), origin="lower", interpolation="nearest")
                bm_ = np.zeros((ny, nx), bool); bm_[cr] = True
                rr, cc = np.nonzero(show(bm_))
                ax.add_patch(Rectangle((cc.min() - 0.5, rr.min() - 0.5), bx, bx, fill=False, ec="#FFC23D", lw=0.5))
            else:
                im_e = ax.imshow(show(np.abs(src["D"] - tr["D"])[cr]), cmap="inferno", vmin=0, vmax=etop, origin="lower", interpolation="nearest")
            if lab == "Truth" and r < 3:
                ax.contour(show(les[z][cr]).astype(float), levels=[0.5], colors="#00E5FF", linewidths=0.35)
            if lab != "Truth":
                t = {0: f"{rows[lab]['lr_psnr_pre']:.2f}", 1: f"{rows[lab]['lr_psnr_post']:.2f}", 2: f"{100 * rows[lab]['d_mean_lesion']:.1f}",
                     3: f"{100 * rows[lab]['d_rmse_lr']:.2f}"}[r]
                k = {0: "lr_psnr_pre", 1: "lr_psnr_post", 3: "d_rmse_lr"}.get(r)
                best = k is not None and (min if r == 3 else max)(ORDER, key=lambda m: rows[m][k]) == lab
                ax.text(0.04, 0.96, t, transform=ax.transAxes, ha="left", va="top", fontsize=5, color="#FFC23D",
                        fontweight="bold" if best else "normal", path_effects=stroke)
            elif r == 2:
                ax.text(0.04, 0.96, f"{100 * rows[ORDER[0]]['d_mean_lesion_truth']:.1f}", transform=ax.transAxes, ha="left", va="top",
                        fontsize=5, color="#FFC23D", path_effects=stroke)
            if r == 0:
                ax.set_title(lab, fontsize=5.5, pad=1.5)
            if j == 0:
                ax.text(-0.06, 0.5, rown[r], transform=ax.transAxes, rotation=90, ha="right", va="center", fontsize=5.5)
    cax = fig.add_axes([(W - rm + 1.2 / 25.4) / W, bm / Hh, 1.2 / 25.4 / W, pw / Hh])
    cb = fig.colorbar(im_e, cax=cax)
    cb.set_ticks([0, etop]); cb.ax.tick_params(labelsize=5, length=1.5, width=0.4, pad=1)
    cb.outline.set_linewidth(0.4)
    for d in (OUT / "lesion_analysis", ART):
        fig.savefig(d / f"sub_{subj}.png", dpi=600)
        fig.savefig(d / f"sub_{subj}.pdf", dpi=600)
    plt.close(fig)
    json.dump(dict(subject=subj, plane=dict(axis="transverse", index=z), box=dict(y0=y0, x0=x0, size=bx), window=dict(plain=[0, wtop["pre"]], enhanced=[0, wtop["post"]], D=[-0.3, dtop], error=[0, etop]),
                   unit="bright-tissue level (75th percentile of the truth in the inner region)",
                   numbers=dict(row1="lesion-region PSNR, plain scan (dB)", row2="lesion-region PSNR, enhanced (dB)",
                                row3="mean D in the lesion (percent)", row4="D-RMSE in the lesion region (percent)")),
              open(ART / f"sub_{subj}_record.json", "w"), indent=1)
    (OUT / "lesion_analysis" / f"sub_{subj}_record.json").write_text((ART / f"sub_{subj}_record.json").read_text())


done = {}
for s in a.subjects.split(","):
    r = analyse(s)
    if r is not None:
        done[s] = r
# ---------- cross-subject summary: MC-GS against GS-single (no coupling) and the best of the other nine ----------
lines = ["## Summary: MC-GS vs GS-single (no-coupling control) and the best of the other nine", "",
         "| subject | lesion | quantity | MC-GS | GS-single | best other | MC-GS rank of 11 |", "|---|---|---|---|---|---|---|"]
Q = [("lr_psnr_pre", "LR PSNR plain (dB)", ".2f", 1, False), ("lr_psnr_post", "LR PSNR enh. (dB)", ".2f", 1, False),
     ("lr_ssim_pre", "LR SSIM plain", ".4f", 1, False), ("lr_ssim_post", "LR SSIM enh.", ".4f", 1, False),
     ("d_rmse_lr", "D-RMSE LR (%)", ".2f", 100, True), ("d_rmse_head", "D-RMSE head (%)", ".2f", 100, True)]
summ = {}
for s, r in done.items():
    rows = r["rows"]
    summ[s] = {}
    for k, name, fm, mul, lower in Q:
        others = [m for m in ORDER if m not in ("MC-GS", "GS-single")]
        bo = (min if lower else max)(others, key=lambda m: rows[m][k])
        rank = 1 + sum((rows[m][k] < rows["MC-GS"][k]) if lower else (rows[m][k] > rows["MC-GS"][k]) for m in ORDER if m != "MC-GS")
        summ[s][k] = dict(mcgs=rows["MC-GS"][k], gs_single=rows["GS-single"][k], best_other=bo, best_other_value=rows[bo][k], rank=rank)
        lines.append(f"| {s}{' (dev)' if r['development_case'] else ''} | {r['geometry']['kind'].split(' (')[0]} | {name} | {mul * rows['MC-GS'][k]:{fm}} | "
                     f"{mul * rows['GS-single'][k]:{fm}} | {bo} {mul * rows[bo][k]:{fm}} | {rank} |")
    for k, name in (("recovery", "recovery on E (%)"), ("leak_pre", "leak into plain (%)"), ("leak_post", "loss in enh. (%)"), ("d_mean_lesion", "mean D in lesion (%)")):
        tv = {"recovery": 100.0, "leak_pre": 0.0, "leak_post": 0.0, "d_mean_lesion": 100 * rows["MC-GS"]["d_mean_lesion_truth"]}[k]
        lines.append(f"| {s}{' (dev)' if r['development_case'] else ''} | {r['geometry']['kind'].split(' (')[0]} | {name}; truth {tv:.1f} | {100 * rows['MC-GS'][k]:.1f} | "
                     f"{100 * rows['GS-single'][k]:.1f} | - | - |")
text = "\n".join(lines) + "\n"
for d in (OUT / "lesion_analysis", ART):
    d.mkdir(parents=True, exist_ok=True)
    (d / "lesion_summary.md").write_text(text)
    json.dump(summ, open(d / "lesion_summary.json", "w"), indent=1)
print(text)
