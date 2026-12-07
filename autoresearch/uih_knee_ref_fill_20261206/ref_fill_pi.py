#!/usr/bin/env python3
"""ref_fill_pi.py -- (CPU) experiment: complete the knee "Reference" by parallel imaging, the four corners included.

User, 2026-12-06: "First, let's conduct an experiment. We need to complete the filling of the above data 'Reference'
through parallel imaging, including the four corners."

The UIH knee scans leave part of the phase-encode plane unacquired: T1 the four corners outside an ellipse, T2 the
corners plus a one-sided partial-Fourier band (audit 2026-11-25). The reference of the knee figures is the coil
combination of the zero-filled k-space, sum_c conj(S_c) ifft(y_c) (the trainer's gt). This script

  fill      solves the SENSE problem  min_x || P F S x - y ||^2  (P = acquired support, S = the topic's ESPIRiT maps,
            conjugate gradients on the normal equations from zero, no regulariser), keeps every acquired sample and
            puts F S x on the positions that were not acquired; the new reference is the same coil combination of the
            completed k-space.
  hold-out  measures what such a fill is worth on samples whose true value is known:
              ring   hide the outer `--ring` samples of the acquired region (all round the ellipse; on T2 also along
                     the partial-Fourier edge), fill them the same way, compare with the measured samples;
              pf     on T1, acquire only what T2 acquired (T1 has the partial-Fourier band measured), fill, compare.
            Per distance from the retained data: explained share 1 - |pred - true|^2 / |true|^2 (0 = no better than
            zero filling), next to the share the same model explains when it is GIVEN these samples (model + noise
            ceiling, from the fill solve). The iteration count of the fill is the checkpoint with the lowest ring
            error of that contrast.
Nothing of the topic is changed; outputs go to a new server folder (never overwritten) and a small set of artifacts.
No clock value is read or written; no personal name is printed.

  gpu.py run --cpu -- @python autoresearch/uih_knee_ref_fill_20261206/ref_fill_pi.py 15
"""
import argparse
import hashlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import scipy.fft as sfft
from scipy import ndimage as nd

ap = argparse.ArgumentParser()
ap.add_argument("subject", type=int)
ap.add_argument("--iters", type=int, nargs="+", default=[10, 30, 100], help="CG checkpoints; the last is the maximum")
ap.add_argument("--lams", type=float, nargs="*", default=[], help="second round: Tikhonov weights lam of  min ||P F S x - y||^2 + "
                "lam ||x||^2  (the operator norm is at most 1), each run to --lam_iters iterations; the hold-out picks the "
                "weight. Without it: lam = 0 at the --iters checkpoints (first round, 2026-12-06: worse than zero filling)")
ap.add_argument("--lam_iters", type=int, default=60)
ap.add_argument("--ring", type=int, default=12, help="width of the hidden ring of the hold-out, in k-space samples")
ap.add_argument("--tag", default="", help="suffix of the server folder (a rerun never overwrites)")
ap.add_argument("--volumes", default="trainer_k2t1/results_arc/knee_s{si:02d}_k2s1fz_frozen_full_volumes.npz",
                help="trainer volumes whose gtT1 / gtFL are the references of the figures (identity check only)")
args = ap.parse_args()
SI = args.subject
CP = sorted(args.iters)
RUNS = [(lam, [args.lam_iters]) for lam in args.lams] if args.lams else [(0.0, CP)]      # (weight, checkpoints) per CG run
key = lambda lam, it: f"lam{lam:g}_it{it}"                                                # noqa: E731
TOPIC = Path(f"/data0/congcong/code/GS/Results_20260908/KNEE_UIH_T1T2_AF12_S{SI:02d}")
KNEE = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_uih_knee_t1t2_20261125")
DEST = Path(f"/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_uih_knee_ref_fill_20261206/S{SI:02d}{args.tag}")
ART = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
log = lambda *a: print(*a, flush=True)
FW, CT = 4, 6                                              # FFT workers per coil, coils in parallel
EX = ThreadPoolExecutor(CT)
AX3 = (1, 2, 3)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def esum(a):                                               # energy per PE line, summed along the readout (axis 0)
    return (a.real.astype(np.float64) ** 2 + a.imag.astype(np.float64) ** 2).sum(0)


def dot(a, b):
    return float(np.sum(a.real.astype(np.float64) * b.real + a.imag.astype(np.float64) * b.imag))


# Everything below works on arrays shifted once with ifftshift (k-space centre and image centre at index 0), so that
# the plain FFT is the centred one of the topic; results are shifted back before they are stored or drawn.
def adjoint(S, Pu, yu):
    def one(c):
        return np.conj(S[c]) * sfft.ifftn(yu[c] * Pu, norm="ortho", workers=FW)
    out = np.zeros(S.shape[1:], np.complex64)
    for r in EX.map(one, range(S.shape[0])):
        out += r
    return out


def normal(S, Pu, x):
    def one(c):
        k = sfft.fftn(S[c] * x, norm="ortho", workers=FW)
        k *= Pu
        return np.conj(S[c]) * sfft.ifftn(k, norm="ortho", workers=FW)
    out = np.zeros_like(x)
    for r in EX.map(one, range(S.shape[0])):
        out += r
    return out


def look(S, Pu, yu, x, fill_u=None):
    """For the SENSE image x: per PE line the energy of the predicted k-space and of (prediction - yu); with fill_u
    (PE map) also the coil combination of  P y + fill (1 - P) F S x."""
    def one(c):
        k = sfft.fftn(S[c] * x, norm="ortho", workers=FW)
        ep, ee, im = esum(k), esum(k - yu[c]), None
        if fill_u is not None:
            k = np.where(Pu, yu[c], k * fill_u)
            im = np.conj(S[c]) * sfft.ifftn(k, norm="ortho", workers=FW)
        return ep, ee, im
    ep = np.zeros(Pu.shape)
    ee = np.zeros(Pu.shape)
    img = np.zeros(S.shape[1:], np.complex64) if fill_u is not None else None
    for a, b, im in EX.map(one, range(S.shape[0])):
        ep += a
        ee += b
        if im is not None:
            img += im
    return ep, ee, img


def cg(S, Pu, yu, lam, checkpoints, on_cp):
    b = adjoint(S, Pu, yu)
    x = np.zeros_like(b)
    r = b.copy()
    p = r.copy()
    rs = dot(r, r)
    rs0 = rs
    for it in range(1, max(checkpoints) + 1):
        Ap = normal(S, Pu, p)
        if lam:
            Ap += np.complex64(lam) * p
        al = rs / dot(p, Ap)
        x += np.complex64(al) * p
        r -= np.complex64(al) * Ap
        rn = dot(r, r)
        p = r + np.complex64(rn / rs) * p
        rs = rn
        if it in checkpoints:
            on_cp(key(lam, it), x, float(np.sqrt(rs / rs0)))


def psnr(a, b, m, peak):
    return float(10 * np.log10(peak ** 2 / np.mean((np.abs(a)[m] - np.abs(b)[m]) ** 2)))


def by_distance(d, sel, *maps):
    """Sums of the PE-line maps over the positions `sel`, per integer distance d = 1, 2, ..."""
    di = np.ceil(d - 1e-6).astype(int)
    out = []
    for n in range(1, int(di[sel].max()) + 1 if sel.any() else 1):
        s = sel & (di == n)
        if s.any():
            out.append((n, int(s.sum())) + tuple(float(m[s].sum()) for m in maps))
    return out


def main():
    assert not DEST.exists(), f"{DEST} exists; use --tag for a rerun"
    sup = {t: np.load(TOPIC / f"data/support_{t}.npy").astype(bool) for t in ("T1", "T2")}        # (Y, Z), centred
    z = np.load(KNEE / args.volumes.format(si=SI))
    R = {"subject": f"S{SI:02d}", "topic": str(TOPIC), "model": "min_x ||P F S x - y||^2, CG from zero, no regulariser; "
         "filled k-space = P y + (1 - P) F S x; reference = |sum_c conj(S_c) ifft(k_c)|", "runs_lam_checkpoints": RUNS,
         "ring_width": args.ring, "contrasts": {}}
    keep = {}
    for tag, gkey in (("T1", "gtT1"), ("T2", "gtFL")):
        with h5py.File(TOPIC / f"data/ksp_{tag}.h5", "r") as f:
            y = f["kspace"][()].astype(np.complex64)                                              # (C, X, Y, Z)
        with h5py.File(TOPIC / f"data/csm_espirit_{tag}.h5", "r") as f:
            S = f["map"][()].astype(np.complex64)
        P = sup[tag]
        assert np.array_equal(np.abs(y).max(axis=(0, 1)) > 0, P), "the topic's k-space is not zero exactly off its support"
        yu = sfft.ifftshift(y, axes=AX3)
        del y
        S = sfft.ifftshift(S, axes=AX3)
        ush = lambda m: sfft.ifftshift(m)                   # PE map -> shifted;  noqa: E731
        csh = lambda m: sfft.fftshift(m)                    # back to centred;    noqa: E731
        C = {"grid_xyz": list(S.shape[1:]), "coils": int(S.shape[0]), "acquired_share": float(P.mean())}
        E_meas = csh(sum(esum(yu[c]) for c in range(S.shape[0])))                                  # (Y, Z), centred
        ref_old = sfft.fftshift(adjoint(S, ush(np.ones_like(P)), yu))
        g = z[gkey].astype(np.float64)
        a = np.abs(ref_old).astype(np.float64)
        sc = float((a * g).sum() / (a * a).sum())
        C["old_reference_vs_figure_reference"] = {"corr": float(np.corrcoef(a.ravel(), g.ravel())[0, 1]), "scale": sc,
                                                   "max_abs_diff_rel_peak": float(np.abs(sc * a - g).max() / g.max())}
        log(f"[{tag}] acquired share {C['acquired_share']:.4f}; zero-filled coil combination against the figures' reference: "
            + json.dumps(C["old_reference_vs_figure_reference"]))
        assert C["old_reference_vs_figure_reference"]["corr"] > 0.995, "this is not the reference of the figures"
        peak = float(a.max())
        tissue = a > 0.05 * np.quantile(a, 0.999)

        # ---- hold-out tests (truth = measured samples) ----
        tests = {"ring": P & (nd.distance_transform_edt(P) > args.ring)}
        if tag == "T1":
            tests["pf"] = P & sup["T2"]
        C["holdout"] = {}
        hold_maps = {}
        for name, Ph in tests.items():
            H = P & ~Ph
            d = nd.distance_transform_edt(~Ph)
            zf = sfft.fftshift(adjoint(S, ush(Ph), yu))
            rec = {"hidden_lines": int(H.sum()), "hidden_energy_share": float(E_meas[H].sum() / E_meas.sum()),
                   "image_psnr_hidden_zero_filled": psnr(zf, ref_old, tissue, peak), "by_checkpoint": {}}
            hold_maps[name] = {"H": H, "d": d}

            def on_cp(it, x, res, rec=rec, H=H, d=d, Ph=Ph, name=name):
                ep, ee, img = look(S, ush(Ph), yu, x, fill_u=ush(H).astype(np.float32))
                ep, ee = csh(ep), csh(ee)
                rows = by_distance(d, H, E_meas, ee, ep)
                tot = float(ee[H].sum() / E_meas[H].sum())
                rec["by_checkpoint"][it] = {
                    "cg_residual": res, "rel_err_hidden": tot, "explained_hidden": 1 - tot,
                    "energy_ratio_hidden": float(ep[H].sum() / E_meas[H].sum()),
                    "image_psnr_filled": psnr(sfft.fftshift(img), ref_old, tissue, peak),
                    "by_distance": [{"d": n, "lines": k, "explained": 1 - e / t, "energy_ratio": p / t} for n, k, t, e, p in rows]}
                log(f"[{tag}] hold-out {name}, {it}: explained share of the hidden samples {1 - tot:+.4f}, "
                    f"energy ratio {rec['by_checkpoint'][it]['energy_ratio_hidden']:.4f}; image PSNR "
                    f"{rec['by_checkpoint'][it]['image_psnr_filled']:.2f} dB (hidden samples zero-filled "
                    f"{rec['image_psnr_hidden_zero_filled']:.2f} dB); by distance 1.. : "
                    + " ".join(f"{1 - e / t:+.2f}" for n, k, t, e, p in rows))
            for lam, cps in RUNS:
                cg(S, ush(Ph), yu, lam, cps, on_cp)
            best = min(rec["by_checkpoint"], key=lambda k: rec["by_checkpoint"][k]["rel_err_hidden"])
            rec["best_checkpoint"] = best
            C["holdout"][name] = rec
        it_fill = C["holdout"]["ring"]["best_checkpoint"]
        C["fill_iterations"] = it_fill
        lam_fill, n_fill = next((lam, it) for lam, cps in RUNS for it in cps if key(lam, it) == it_fill)
        log(f"[{tag}] fill uses {it_fill} (lowest ring error)")

        # ---- the fill ----
        got = {}

        def on_fill(it, x, res):
            if it == it_fill:
                ep, ee, img = look(S, ush(P), yu, x, fill_u=ush(np.ones(P.shape, np.float32)))
                got.update(ep=csh(ep), ee=csh(ee), ref=sfft.fftshift(img), x=sfft.fftshift(x), res=res)
        cg(S, ush(P), yu, lam_fill, [n_fill], on_fill)
        ep, ee, ref_new = got["ep"], got["ee"], got["ref"]
        U = ~P
        d_out = nd.distance_transform_edt(U)                # unacquired: distance to the acquired region
        d_in = nd.distance_transform_edt(P)                 # acquired: distance to the unacquired region
        dc = np.unravel_index(int(np.argmax(E_meas)), E_meas.shape)
        yy, zz = np.indices(P.shape)
        my, mz = 2 * dc[0] - yy, 2 * dc[1] - zz             # the conjugate-symmetric position of every PE line
        inb = (my >= 0) & (my < P.shape[0]) & (mz >= 0) & (mz < P.shape[1])
        E_mir = np.zeros_like(E_meas)
        E_mir[inb] = E_meas[my[inb], mz[inb]]
        mir_ok = np.zeros_like(P)
        mir_ok[inb] = P[my[inb], mz[inb]]
        band = U & mir_ok                                   # unacquired lines whose mirror line was acquired
        edge = float(E_meas[P & (d_in <= 2)].mean())        # mean line energy of the outermost two acquired samples
        diff = np.abs(np.abs(ref_new) - np.abs(ref_old))
        C["fill"] = {
            "cg_residual": got["res"], "fit_rel_err_acquired": float(ee[P].sum() / E_meas[P].sum()),
            "unacquired_lines": int(U.sum()), "unacquired_distance_median_max": [float(np.median(d_out[U])), float(d_out[U].max())],
            "filled_energy_over_measured_total": float(ep[U].sum() / E_meas.sum()),
            "filled_energy_share_within_distance": {str(n): float(ep[U & (d_out <= n)].sum() / ep[U].sum()) for n in (1, 2, 3, 5, 10)},
            "filled_line_energy_over_edge_line_energy_by_distance":
                [{"d": n, "lines": k, "ratio": p / k / edge} for n, k, p in by_distance(d_out, U, ep)],
            "mirror_acquired_lines": int(band.sum()),
            "filled_over_mirror_energy": float(ep[band].sum() / E_mir[band].sum()) if band.any() else None,
            "filled_over_mirror_energy_by_distance":
                [{"d": n, "lines": k, "ratio": p / m} for n, k, p, m in by_distance(d_out, band, ep, E_mir)],
            "image_change": {"psnr_new_vs_old": psnr(ref_new, ref_old, tissue, peak),
                             "nrmse_tissue": float(np.sqrt((diff[tissue] ** 2).sum() / (np.abs(ref_old)[tissue] ** 2).sum())),
                             "max_abs_diff_rel_peak": float(diff.max() / peak),
                             "p99.9_abs_diff_rel_peak_tissue": float(np.quantile(diff[tissue], 0.999) / peak)}}
        # ceiling of the hold-out: the share of the same samples the model explains when it is given them
        for name, hm in hold_maps.items():
            rows = by_distance(hm["d"], hm["H"], E_meas, ee)
            C["holdout"][name]["explained_when_given_by_distance"] = [{"d": n, "explained": 1 - e / t} for n, k, t, e in rows]
            C["holdout"][name]["explained_when_given"] = float(1 - ee[hm["H"]].sum() / E_meas[hm["H"]].sum())
        f_ = C["fill"]
        log(f"[{tag}] fill: {f_['unacquired_lines']} unacquired PE lines, distance to acquired data median / max "
            f"{f_['unacquired_distance_median_max']}; filled energy = {f_['filled_energy_over_measured_total']:.3e} of the measured "
            f"total; share of it within 1 / 2 / 3 / 5 / 10 samples of the data: "
            + " / ".join(f"{v:.3f}" for v in f_["filled_energy_share_within_distance"].values())
            + (f"; lines whose mirror was acquired: filled / mirror energy {f_['filled_over_mirror_energy']:.4f}" if band.any() else "")
            + f"; reference new against old: {json.dumps(f_['image_change'])}")
        R["contrasts"][tag] = C
        keep[tag] = dict(P=P, E_meas=E_meas, ep=ep, d_out=d_out, d_in=d_in, E_mir=E_mir, band=band, edge=edge,
                         ref_old=ref_old, ref_new=ref_new, x=got["x"], peak=peak, tissue=tissue)
        del yu, S

    # ---- picture (183 mm, sans 6-7 pt, no title) ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 6, "axes.linewidth": 0.5, "lines.linewidth": 0.9,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5, "legend.frameon": False})
    NPG = ["#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F"]
    fig = plt.figure(figsize=(183 / 25.4, 175 / 25.4))
    gs = fig.add_gridspec(3, 12, height_ratios=[1, 1, 1.3], hspace=0.5, wspace=2.6, left=0.045, right=0.99, top=0.955, bottom=0.015)
    letters = iter("abcdefghijklmnop")

    def lab(a, ttl=""):
        a.text(0.0, 1.03, next(letters), transform=a.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")
        a.text(0.09, 1.035, ttl, transform=a.transAxes, fontsize=6, va="bottom", ha="left")
    for r, tag in enumerate(("T1", "T2")):
        K, C = keep[tag], R["contrasts"][tag]
        full = np.where(K["P"], K["E_meas"], K["ep"])
        vmax = np.log10(K["E_meas"].max())
        for j, (m, ttl) in enumerate(((K["E_meas"], f"{tag} k-space, measured"), (full, f"{tag} k-space, after the fill"))):
            a = fig.add_subplot(gs[r, 3 * j:3 * j + 3])
            a.imshow(np.log10(np.maximum(m, 1e-300)) - vmax, cmap="gray", vmin=-7, vmax=-1, aspect="equal", interpolation="nearest")
            a.set_xticks([]); a.set_yticks([])
            lab(a, ttl)
        a = fig.add_subplot(gs[r, 6:9])
        di, do = np.ceil(K["d_in"] - 1e-6).astype(int), np.ceil(K["d_out"] - 1e-6).astype(int)
        xs = list(range(1, 16))
        a.semilogy([-n for n in xs], [K["E_meas"][K["P"] & (di == n)].mean() / K["edge"] for n in xs], "o-", ms=2, color=NPG[3], label="measured")
        xo = [n for n in range(1, int(do[~K["P"]].max()) + 1) if (~K["P"] & (do == n)).any()]
        a.semilogy(xo, [K["ep"][~K["P"] & (do == n)].mean() / K["edge"] for n in xo], "o-", ms=2, color=NPG[0], label="filled")
        xm = [n for n in xo if (K["band"] & (do == n)).any()]
        if xm:
            a.semilogy(xm, [K["E_mir"][K["band"] & (do == n)].mean() / K["edge"] for n in xm], "--", color=NPG[2], label="measured at the mirror line")
        a.axvline(0, color="0.6", lw=0.5)
        a.set_xlabel("distance from the acquired edge (samples)", fontsize=6, labelpad=1)
        a.set_ylabel("line energy / edge line energy", fontsize=6, labelpad=1)
        a.set_ylim(1e-4, 60)
        a.legend(fontsize=5, loc="lower left", handlelength=1.6)
        lab(a, f"{tag}: energy per line")
        a = fig.add_subplot(gs[r, 9:12])
        for k, (name, ttl) in enumerate((("ring", "ring"), ("pf", "PF band"))):
            if name not in C["holdout"]:
                continue
            h = C["holdout"][name]
            rows = h["by_checkpoint"][h["best_checkpoint"]]["by_distance"]
            a.plot([q["d"] for q in rows], [q["explained"] for q in rows], "o-", ms=2, color=NPG[k], label=f"{ttl}: filled")
            g2 = h["explained_when_given_by_distance"]
            a.plot([q["d"] for q in g2], [q["explained"] for q in g2], ":", color=NPG[k], label=f"{ttl}: when given")
        a.axhline(0, color="0.6", lw=0.5)
        a.set_ylim(-1.0, 1.02)
        a.set_xlabel("distance from the kept data (samples)", fontsize=6, labelpad=1)
        a.set_ylabel("explained share", fontsize=6, labelpad=1)
        a.legend(fontsize=5, loc="lower left", handlelength=1.6, ncol=2, columnspacing=0.8)
        lab(a, f"{tag}: hidden measured samples")
    cx = int(round(nd.center_of_mass(keep["T1"]["tissue"])[0]))
    R["sagittal_layer_x"] = cx
    for j, tag in enumerate(("T1", "T2")):
        K = keep[tag]
        w = float(np.quantile(np.abs(K["ref_old"][cx]), 0.999))
        dv = np.abs(np.abs(K["ref_new"][cx]) - np.abs(K["ref_old"][cx])) / K["peak"]
        em = float(f"{max(R['contrasts'][tag]['fill']['image_change']['p99.9_abs_diff_rel_peak_tissue'], 1e-6):.1g}")
        R["contrasts"][tag]["fill"]["difference_display_max"] = em
        for i, (m, ttl, kw) in enumerate(((np.abs(K["ref_old"][cx]) / w, f"{tag} reference, current", dict(cmap="gray", vmin=0, vmax=1)),
                                          (np.abs(K["ref_new"][cx]) / w, f"{tag} reference, filled", dict(cmap="gray", vmin=0, vmax=1)),
                                          (dv, f"|difference|, 0 to {em:g}", dict(cmap="inferno", vmin=0, vmax=em)))):
            a = fig.add_subplot(gs[2, 6 * j + 2 * i:6 * j + 2 * i + 2])
            a.imshow(m, aspect="auto", origin="upper", **kw)
            a.set_xticks([]); a.set_yticks([])
            lab(a, ttl)
    stem = f"knee_s{SI:02d}_reference_fill_parallel_imaging{args.tag}"
    fig.savefig(ART / f"{stem}.png", dpi=600)
    (ART / f"{stem}.json").write_text(json.dumps(R, indent=1))

    DEST.mkdir(parents=True)
    for tag in ("T1", "T2"):
        np.save(DEST / f"reference_filled_{tag}_complex.npy", keep[tag]["ref_new"].astype(np.complex64))
        np.save(DEST / f"sense_image_{tag}_complex.npy", keep[tag]["x"].astype(np.complex64))
    for f in (f"{stem}.png", f"{stem}.json"):
        shutil.copy2(ART / f, DEST / f)
    shutil.copy2(__file__, DEST / "ref_fill_pi.py")
    sums = "".join(f"{sha(p)}  {p.name}\n" for p in sorted(DEST.iterdir()))
    (DEST / "SHA256SUMS").write_text(sums)
    (ART / f"SHA256SUMS_{stem}").write_text(sums)
    log("server copy:", DEST)
    log("REF_FILL_DONE", stem)


if __name__ == "__main__":
    main()
