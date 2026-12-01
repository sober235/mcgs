#!/usr/bin/env python3
"""Follow-up of the third version (amax, CPU; reads only, no training): why does the truth arm (On) recover only
about half of the T2W loss?

    nceil.py [--conds Nc DNc] [--grids 5 7 9 13 17] [--extra COND:ARM:TAG ...] [--skip levels|geometry|where ...]

Three analyses of finished runs:

 levels    Head PSNR of every run's T2W image in three gauges: the render alone ("raw"), the render with the kept
           lines of the reference state inserted (the criterion's image of a run with states), and with all sampled
           lines inserted (the scorer's image). For the two runs without motion the same hard data consistency is
           recomputed with only the lines a condition's truth arm keeps: the level a perfect motion model can reach
           in the criterion's gauge. "clean" inserts, on all sampled lines, the data without motion: what the run's
           render would score if every line could be inserted.
 geometry  What a transform model leaves of the second state's inconsistency. With the reference image m and the
           true transform T, the second state's data are those of m o T^-1. A model with transform T' that moves
           Gaussian centres only predicts (m / det(I + grad u')) o T'^-1 (the density of the centres changes with
           the field's divergence). E = || prediction - truth ||^2 is given as a share of E0 (no correction), for the
           transforms the runs ended with and for the true field fitted to control grids of several sizes, with and
           without the density factor.
 where     The squared error of a run in excess of the run without motion, split by the size of the true
           displacement and by brain / rest of the head.

The scorer's definitions (head mask, PSNR) are imported from the frozen trainer copy. Two checks gate the levels:
the recomputed all-lines image must equal the scorer's saved image, and the recomputed kept-lines image the run's
saved one. No clock value is read or printed.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi

from ncommon import DATA3, ROOT3, V2_RES, c1

import mrun  # noqa: E402  (second version, on this study's root)
import geom  # noqa: E402
import nadapter  # noqa: E402
import neval  # noqa: E402
import nprobe  # noqa: E402
import simulate  # noqa: E402
import warp  # noqa: E402

log = lambda *a: print(*a, flush=True)
ORDER = "il"
NO_MOTION = [("v2 C0/B0", V2_RES, "mm_af12_il_C0_B0"), ("C0/N4", None, "mm_af12_il_C0_N4")]
RUNS = {"Nc": ["B0", "B123", "N4", "On"], "NcL": ["B0", "N4"], "Ncs": ["B0", "N4"],
        "DNc": ["B0", "N4:d1", "N4:d2", "On"]}
BINS_MM = (0.0, 0.25, 0.75, 1.5, np.inf)
_W = {}                                    # read-only state shared with forked workers


# ------------------------------------------------------------------------------------------- files
def res_dir(d=None):
    return Path(d) if d is not None else mrun.RES2


def exp_of(cond, spec):
    arm, _, tag = spec.partition(":")
    return mrun.exp_name("af12", ORDER, cond, arm, tag=tag)


def load_run(exp, d=None):
    """dict of a finished run's arrays and records, or None."""
    res = res_dir(d)
    if not (res / f"{exp}_score.json").exists():
        return None
    out = dict(exp=exp, score=json.loads((res / f"{exp}_score.json").read_text()))
    with np.load(res / f"{exp}_volumes.npz") as v:
        out.update(gt=v["gtFL"].astype(np.float32), rec=v["recFL_complex"], zf=v["zfFL_complex"],
                   gt_complex=v["gtFL_complex"])
    with np.load(res / f"{exp}_canon.npz") as z:
        out["raw"] = z["rec_raw"]
        out["kept"] = z["rec_w_dc"] if "rec_w_dc" in z.files else None
    mm = res / f"{exp}_mm.json"
    out["mm"] = json.loads(mm.read_text()) if mm.exists() else None
    mf = res / f"{exp}_motion.json"
    out["final"] = json.loads(mf.read_text())["final"] if mf.exists() else None
    return out


def scorer():
    if str(mrun.TR2) not in sys.path:
        sys.path.insert(0, str(mrun.TR2))
    from diag_artefact.headonly import head_mask, head_psnr
    return head_mask, head_psnr


class Gauge:
    """The frozen scorer's head PSNR against one ground truth."""

    def __init__(self, gt):
        head_mask, self._psnr = scorer()
        self.gt = np.asarray(gt, dtype=np.float32)
        self.head, self.gmax = head_mask(self.gt), float(self.gt.max())

    def psnr(self, img):
        return self._psnr(np.abs(img).astype(np.float32), self.gt, self.head, self.gmax)

    def sq_err(self, img):
        return (np.abs(img).astype(np.float64) - self.gt.astype(np.float64)) ** 2


# ------------------------------------------------------------------------------------------- hard data consistency
def data_parts(ksp, csm, sets, w):
    """sum_c conj(S_c) ifft(M y_c) for every (ky, kz) map M of sets; y in the file's units."""
    out = [np.zeros(csm.shape[1:], dtype=np.complex128) for _ in sets]
    for c in range(csm.shape[0]):
        for i, m in enumerate(sets):
            out[i] += np.conj(csm[c]) * simulate.ifft3c(ksp[c] * m, w)
    return out


def model_parts(x, csm, sets, w):
    """sum_c conj(S_c) ifft((1 - M) fft(S_c x)) for every map M of sets."""
    out = [np.zeros(csm.shape[1:], dtype=np.complex128) for _ in sets]
    for c in range(csm.shape[0]):
        k = simulate.fft3c(csm[c] * x, w)
        for i, m in enumerate(sets):
            out[i] += np.conj(csm[c]) * simulate.ifft3c(k * (1.0 - m), w)
    return out


def known_zero_lines(ksp, mask2):
    """(ky, kz) map of the trainer's known-zero region for these measured data (data/known_zero.py of the frozen
    trainer copy): lines outside the acquired support, which the hard data consistency sets to zero."""
    import torch
    pg = str(mrun.TR2 / "paired_gs")
    if pg not in sys.path:
        sys.path.insert(0, pg)
    from data.known_zero import estimate_known_zero
    m3 = torch.from_numpy(np.ascontiguousarray(np.broadcast_to(mask2, ksp.shape[1:])).astype(np.float32))
    Z, _ = estimate_known_zero(torch.from_numpy(ksp) * m3.unsqueeze(0), m3, 0)
    z = Z.numpy()
    assert bool((z == z[:1]).all()), "the known-zero region varies along the readout"
    return z[0].astype(np.float64)


def keep_of(mm, train_of):
    """Weight map of the lines a run's kept-lines image inserts (mpatch.dc_keep_map): trains with weight >= 0.5
    of the reference state; 1 outside the schedule."""
    keep = np.asarray([1.0 if (v is None or v >= 0.5) else 0.0 for v in mm["m2"]["w"]])
    m3 = mm.get("m3")
    if m3:
        keep = keep * (np.asarray(m3["state_of_train"]) == 0)
    return np.where(train_of >= 0, keep[np.maximum(train_of, 0)], 1.0)


def rel_diff(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def scale_of(saved, mine):
    """Least-squares complex factor s with mine = s * saved, in double precision (a single-precision dot product
    over 1e7 voxels is wrong in the fourth digit)."""
    a = np.asarray(saved, dtype=np.complex128)
    return complex(np.vdot(a, mine) / np.vdot(a, a))


def levels(conds, runs, csm, mask2, w):
    """Table of head PSNR per run and gauge, and the levels without motion in each condition's gauge. A set of
    inserted lines is (lines replaced in the model's k-space, lines whose measured data go in): the first includes
    the known-zero region, the second does not."""
    out = dict(runs={}, no_motion={}, checks={})
    y0 = simulate._read(c1.HYW / "ksp_T2.h5", ("kspace", "ksp"))
    z0 = known_zero_lines(y0, mask2)
    fit0 = np.maximum(mask2, z0)
    log(f"[levels] data without motion: the source T2W k-space, coils {csm.shape[0]}; sampled lines {int(mask2.sum())}, "
        f"known-zero lines {int(z0.sum())} ({int((z0 * mask2).sum())} of them sampled)")
    keeps = {}
    for cond in conds:                                   # the lines the condition's truth arm keeps
        on = runs.get((cond, "On")) or next((r for (c, a), r in runs.items() if c == cond and r["kept"] is not None), None)
        if on is None:
            continue
        keeps[cond] = keep_of(on["mm"], np.load(DATA3 / ORDER / cond / "schedule.npz")["train_of"])
        log(f"[levels] {cond}: the kept-lines image of {on['exp']} inserts {int((keeps[cond] * mask2 * (1 - z0)).sum())} "
            f"of {int((mask2 * (1 - z0)).sum())} sampled lines with data")
    sets0 = [fit0] + [fit0 * keeps[c] for c in keeps]
    d0 = data_parts(y0, csm, [m * (1.0 - z0) for m in sets0], w)
    zf0 = data_parts(y0, csm, [mask2], w)[0]

    # ---- the runs without motion: scale, check against the scorer's image, levels in each condition's gauge
    scale0 = None
    for name, d, exp in NO_MOTION:
        r = load_run(exp, d)
        if r is None:
            log(f"[levels] {name}: not found")
            continue
        g = Gauge(r["gt"])
        s = scale_of(r["zf"], zf0)
        out["checks"][f"{name} zero-filled"] = rel_diff(zf0 / s, r["zf"])
        scale0 = s if scale0 is None else scale0
        mp_ = model_parts(r["raw"], csm, sets0, w)
        allrec = mp_[0] + d0[0] / s
        out["checks"][f"{name} all lines"] = rel_diff(allrec, r["rec"])
        row = dict(raw=g.psnr(r["raw"]), all=g.psnr(r["rec"]), all_recomputed=g.psnr(allrec),
                   scorer=r["score"]["contrast"]["head_psnr"])
        for i, cond in enumerate(keeps):
            row[f"kept_as_{cond}"] = g.psnr(mp_[i + 1] + d0[i + 1] / s)
        out["no_motion"][name] = row
        log(f"[levels] {name}: raw {row['raw']:.3f}, all lines {row['all']:.3f} (recomputed {row['all_recomputed']:.3f}, "
            f"scorer {row['scorer']:.3f}); " + ", ".join(f"only the lines kept on {c} {row[f'kept_as_{c}']:.3f}" for c in keeps)
            + f"; checks: zero-filled {out['checks'][f'{name} zero-filled']:.2e}, all lines {out['checks'][f'{name} all lines']:.2e}")
        assert abs(row["all_recomputed"] - row["all"]) < 2e-3, "the recomputed all-lines image differs from the scorer's"
    del y0

    # ---- the runs with motion
    for cond in conds:
        cdir = DATA3 / ORDER / cond
        mine = [(a, r) for (c, a), r in runs.items() if c == cond]
        if not mine:
            continue
        y = simulate._read(cdir / "ksp_T2.h5", ("kspace", "ksp"))
        z = known_zero_lines(y, mask2)
        fit = np.maximum(mask2, z)
        sets = [fit, fit0] + ([fit * keeps[cond]] if cond in keeps else [])
        dp = data_parts(y, csm, [sets[0] * (1.0 - z)] + [m * (1.0 - z) for m in sets[2:]], w)
        zf = data_parts(y, csm, [mask2], w)[0]
        log(f"[levels] {cond}: known-zero lines {int(z.sum())}, {int(np.abs(z - z0).sum())} differ from the data without motion")
        del y
        for arm, r in mine:
            g = Gauge(r["gt"])
            s = scale_of(r["zf"], zf)
            mp_ = model_parts(r["raw"], csm, sets, w)
            allrec = mp_[0] + dp[0] / s
            row = dict(exp=r["exp"], raw=g.psnr(r["raw"]), all=g.psnr(r["rec"]), all_recomputed=g.psnr(allrec),
                       kept=g.psnr(r["kept"]) if r["kept"] is not None else None,
                       scorer=r["score"]["contrast"]["head_psnr"], T1=r["score"]["plain"]["head_psnr"],
                       clean=g.psnr(mp_[1] + d0[0] / scale0), check_all=rel_diff(allrec, r["rec"]),
                       scale_ratio=abs(s / scale0))
            assert abs(row["all_recomputed"] - row["all"]) < 2e-3, "the recomputed all-lines image differs from the scorer's"
            if r["kept"] is not None and cond in keeps:
                mine_keep = keep_of(r["mm"], np.load(cdir / "schedule.npz")["train_of"])
                if np.array_equal(mine_keep, keeps[cond]):           # this run keeps the same lines as the truth arm
                    kept = mp_[2] + dp[1] / s
                    row.update(check_kept=rel_diff(kept, r["kept"]), kept_recomputed=g.psnr(kept))
                    assert abs(row["kept_recomputed"] - row["kept"]) < 2e-3, "the recomputed kept-lines image differs"
            row["eval"] = row["kept"] if row["kept"] is not None else row["all"]
            out["runs"][f"{cond}:{arm}"] = row
            log(f"[levels] {cond}/{arm}: raw {row['raw']:.3f}, kept lines "
                + (f"{row['kept']:.3f}" if row["kept"] is not None else "-") + f", all lines {row['all']:.3f}, all lines "
                f"with the data without motion {row['clean']:.3f}; T1 {row['T1']:.3f}; check {row['check_all']:.2e}"
                + (f" / {row['check_kept']:.2e}" if "check_kept" in row else ""))
    return out


# ------------------------------------------------------------------------------------------- geometry
def inv_det(u):
    """1 / det(I + grad u) on the voxel grid (1 mm voxels): the density factor of centres moved by u."""
    g = [[np.gradient(u[..., i], axis=j) for j in range(3)] for i in range(3)]
    a, b, c = 1.0 + g[0][0], g[0][1], g[0][2]
    d, e, f = g[1][0], 1.0 + g[1][1], g[1][2]
    p, q, r = g[2][0], g[2][1], 1.0 + g[2][2]
    return 1.0 / (a * (e * r - f * q) - b * (d * r - f * p) + c * (d * q - e * p))


from nwarp import state_model  # noqa: E402  (the adapter's transform of a state in the T2W frame)


def _spline_coeff(a):
    """The spline coefficients ndi.map_coordinates(mode="constant") computes before it interpolates."""
    try:
        return ndi.spline_filter(a, order=warp.ORDER, output=np.float64, mode="constant")
    except TypeError:                                        # scipy before 1.6: one boundary rule only
        return ndi.spline_filter(a, order=warp.ORDER, output=np.float64)


def _warp_job(key):
    """(key, m o T^-1, density factor carried to the moved positions or None) for the model `key` of _W."""
    d, dens, inter = _W["models"][key]
    shape = _W["shape"]
    c = (np.asarray(shape) - 1) / 2.0
    s0 = geom.grid_mm(shape)
    r = s0.copy()
    if d is not None:
        for _ in range(8):                                   # x with T(x) = grid point (warp.nonrigid_then_rigid)
            r = s0 - warp._interp_field(d, r)
        idx = np.moveaxis(2.0 * (r + c + warp.PAD), -1, 0)
        kw = dict(order=warp.ORDER, mode="constant", cval=0.0, prefilter=False)      # filtered once, in the parent
        img = ndi.map_coordinates(_W["fine_re"], idx, **kw) + 1j * ndi.map_coordinates(_W["fine_im"], idx, **kw)
    else:
        img = _W["m"]
    f = None
    if dens is not None:
        q = r if inter is None else inter.inverse().apply(r)
        f = ndi.map_coordinates(dens, np.moveaxis(q + c, -1, 0), order=1, mode="nearest")
    return key, img, f


def warp_all(m, models, procs):
    """{key: (m o T^-1, density factor at the moved positions or None)} for models = {key: (forward displacement
    (*shape, 3) or None, 1 / det on the canonical grid or None, inter-scan pose or None)}. The resampling is
    warp._resample's (quintic spline on the 2x Fourier-upsampled image), with the spline filter done once."""
    m = np.asarray(m, dtype=np.complex128)
    fine = warp._upsample2(np.pad(m, warp.PAD))
    _W.update(models=models, shape=m.shape, m=m, fine_re=_spline_coeff(fine.real), fine_im=_spline_coeff(fine.imag))
    del fine
    try:
        with mp.get_context("fork").Pool(min(len(models), procs)) as pool:
            return {k: (img, fac) for k, img, fac in pool.imap_unordered(_warp_job, list(models))}
    finally:
        _W.clear()


def true_field(cond, shape=None):
    """(the true displacement of the condition's second state (*shape, 3) mm, the brain mask)."""
    cdir = DATA3 / ORDER / cond
    truth = json.loads((cdir / "motion_truth.json").read_text())
    brain = np.load(cdir / "brain.npy").astype(bool)
    f = truth["field"]
    u = float(truth["nr_state_amp"][1]) * warp.rbf_field(f["seed"], f["peak_mm"], brain, f["brain_max_mm"],
                                                        shape=shape or brain.shape, sigma_mm=simulate.FULL["sigma_mm"])
    return u, brain


def geometry(cond, runs, grids, procs):
    ref = next(r for (c, a), r in runs.items() if c == cond)
    g = Gauge(ref["gt"])
    m = ref["gt_complex"].astype(np.complex128)
    shape = m.shape
    u, brain = true_field(cond, shape)
    nu = np.linalg.norm(u, axis=-1)
    dens_true = inv_det(u)
    out = dict(truth=dict(peak_mm=float(nu.max()), head_mean_mm=float(nu[g.head].mean()),
                                   brain_mean_mm=float(nu[brain].mean()), brain_max_mm=float(nu[brain].max()),
                                   density_dev_head_rms=float(np.sqrt(np.mean((dens_true[g.head] - 1.0) ** 2))),
                                   density_dev_head_max=float(np.abs(dens_true[g.head] - 1.0).max()),
                                   density_dev_brain_max=float(np.abs(dens_true[brain] - 1.0).max())), models={})
    log(f"[geometry {cond}] true field: peak {nu.max():.2f} mm, head mean {nu[g.head].mean():.3f}, brain mean "
        f"{nu[brain].mean():.3f} / max {nu[brain].max():.3f} mm; density factor of moved centres differs from 1 by "
        f"{out['truth']['density_dev_head_rms']:.4f} (rms, head), {out['truth']['density_dev_head_max']:.4f} (max, head), "
        f"{out['truth']['density_dev_brain_max']:.4f} (max, brain)")
    models = {"truth": (u, dens_true, None), "none": (None, None, None)}
    for (c, arm), r in runs.items():
        if c != cond or r["final"] is None or (r["mm"] or {}).get("m3", {}).get("n", 1) < 2:
            continue
        d, ugrid, inter = state_model(r["final"], 1, shape)
        models[f"run {arm}"] = (d, None if ugrid is None else inv_det(ugrid), inter)
    for G in grids:
        fit = nprobe.fit_grid(u, G)[1]
        models[f"grid {G}"] = (fit, inv_det(fit), None)
    res = warp_all(m, models, procs)
    tru = res["truth"][0]
    e0 = np.abs(m - tru) ** 2
    E0, E0h = float(e0.sum()), float(e0[g.head].sum())
    out["E0_over_signal"] = E0 / float((np.abs(m) ** 2).sum())
    log(f"[geometry {cond}] inconsistency without correction: {out['E0_over_signal']:.5f} of the image energy "
        f"({E0h / E0:.3f} of it inside the head mask)")
    for key in models:
        if key == "none":
            continue
        img, fac = res[key]
        d = models[key][0]
        row = {}
        if key != "truth":
            err = np.linalg.norm(d - u, axis=-1)
            geo = np.abs(img - tru) ** 2
            row.update(err_brain_mean=float(err[brain].mean()), err_brain_max=float(err[brain].max()),
                       err_head_mean=float(err[g.head].mean()), err_head_max=float(err[g.head].max()),
                       geo=float(geo.sum()) / E0, geo_head=float(geo[g.head].sum()) / E0h)
        if fac is not None:
            full = np.abs(img * fac - tru) ** 2
            row.update(full=float(full.sum()) / E0, full_head=float(full[g.head].sum()) / E0h)
        out["models"][key] = row
        log(f"[geometry {cond}] {key}: " + (f"transform error head mean / max {row['err_head_mean']:.3f} / "
            f"{row['err_head_max']:.3f} mm, brain {row['err_brain_mean']:.3f} / {row['err_brain_max']:.3f} mm; left of "
            f"the inconsistency by the transform alone {row['geo']:.4f}; " if "geo" in row else "exact transform; ")
            + (f"with the density factor of moved centres {row['full']:.4f}" if "full" in row else "no field"))
    return out, u, brain


def where(cond, runs, base, u, brain):
    """Excess squared error over the run without motion, by region."""
    nu = np.linalg.norm(u, axis=-1)
    g = Gauge(base["gt"])
    regions = {f"|u| {lo:g}-{hi:g} mm": g.head & (nu >= lo) & (nu < hi) for lo, hi in zip(BINS_MM[:-1], BINS_MM[1:])}
    regions.update({"brain": g.head & brain, "head outside the brain": g.head & ~brain, "head": g.head})
    out = dict(regions={k: int(v.sum()) for k, v in regions.items()}, runs={})
    for (c, arm), r in runs.items():
        if c != cond:
            continue
        row = {}
        for gauge, img, ref in (("raw", r["raw"], base["raw"]),
                                ("eval", r["kept"] if r["kept"] is not None else r["rec"], base["rec"])):
            ex = g.sq_err(img) - g.sq_err(ref)
            tot = float(ex[g.head].sum())
            row[gauge] = dict(excess_mse_over_base=tot / float(g.sq_err(ref)[g.head].sum()),
                              share={k: float(ex[v].sum()) / tot for k, v in regions.items()})
        out["runs"][arm] = row
        log(f"[where {cond}] {arm}: excess squared error (criterion's image) = {row['eval']['excess_mse_over_base']:.3f} "
            f"of the no-motion run's; shares " + ", ".join(f"{k} {v:.2f}" for k, v in row["eval"]["share"].items()))
        log(f"[where {cond}] {arm}: the same for the render alone = {row['raw']['excess_mse_over_base']:.3f}; shares "
            + ", ".join(f"{k} {v:.2f}" for k, v in row["raw"]["share"].items()))
    log(f"[where {cond}] voxels per region: " + ", ".join(f"{k} {v}" for k, v in out["regions"].items()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", nargs="+", default=["Nc", "DNc"])
    ap.add_argument("--grids", type=int, nargs="+", default=[5, 7, 9, 13, 17])
    ap.add_argument("--extra", nargs="*", default=[], metavar="COND:ARM[:TAG]")
    ap.add_argument("--skip", nargs="*", default=[], choices=["levels", "geometry", "where"])
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--name", default="nceil")
    args = ap.parse_args()
    import h5py
    w = simulate.FULL["fft_workers"]
    specs = {c: list(RUNS.get(c, [])) for c in args.conds}
    for e in args.extra:
        c, _, spec = e.partition(":")
        specs.setdefault(c, []).append(spec)
    runs = {}
    for cond, lst in specs.items():
        for spec in lst:
            r = load_run(exp_of(cond, spec))
            if r is None:
                log(f"{cond}/{spec}: not finished, left out")
            else:
                runs[(cond, spec)] = r
    base = load_run(NO_MOTION[0][2], NO_MOTION[0][1])
    assert base is not None, "the run without motion is missing"
    for (c, a), r in runs.items():
        d = float(np.abs(r["gt"] - base["gt"]).max())
        if d > 1e-6 * float(base["gt"].max()):
            log(f"note: the ground truth of {c}/{a} differs from the no-motion run's by up to {d:.3e} "
                f"(max {float(base['gt'].max()):.3f})")
    res = dict(conds=args.conds, runs={f"{c}:{a}": r["exp"] for (c, a), r in runs.items()})

    geo = {}
    if "geometry" not in args.skip:                          # first: its workers are forked before any threaded FFT
        res["geometry"] = {}
        for cond in args.conds:
            res["geometry"][cond], u, brain = geometry(cond, runs, args.grids, args.procs)
            geo[cond] = (u, brain)
    if "where" not in args.skip:
        res["where"] = {}
        for cond in args.conds:
            if cond not in geo:
                geo[cond] = true_field(cond)
            res["where"][cond] = where(cond, runs, base, *geo[cond])
    if "levels" not in args.skip:
        with h5py.File(c1.MASKS["af12"], "r") as h:
            mask3 = h["mask"][:]
        mask2 = (mask3.max(0) > 0) if mask3.ndim == 3 else (mask3 > 0)
        if mask3.ndim == 3:
            assert np.array_equal(mask3 > 0, np.broadcast_to(mask2, mask3.shape)), "the mask varies along the readout"
        csm = simulate._read(c1.HYW / "csm_espirit_T2.h5", ("map", "csm"))
        res["levels"] = levels(args.conds, runs, csm, mask2.astype(np.float64), w)
        # excess mean squared error over the run without motion, as a share of the unchanged model's (per gauge)
        nm = res["levels"]["no_motion"].get("v2 C0/B0")
        mse = lambda p: 10.0 ** (-p / 10.0)
        for cond in args.conds:
            b0 = res["levels"]["runs"].get(f"{cond}:B0")
            if nm is None or b0 is None:
                continue
            for key, row in res["levels"]["runs"].items():
                if not key.startswith(cond + ":"):
                    continue
                row["left"] = dict(
                    eval=(mse(row["eval"]) - mse(nm["all"])) / (mse(b0["all"]) - mse(nm["all"])),
                    raw=(mse(row["raw"]) - mse(nm["raw"])) / (mse(b0["raw"]) - mse(nm["raw"])),
                    clean=(mse(row["clean"]) - mse(nm["all"])) / (mse(b0["clean"]) - mse(nm["all"])))
                row["recovered"] = (row["eval"] - b0["all"]) / (nm["all"] - b0["all"])
                kept_level = nm.get(f"kept_as_{cond}")
                row["recovered_kept_gauge"] = (None if kept_level is None or row["kept"] is None
                                               else (row["kept"] - b0["all"]) / (kept_level - b0["all"]))
                log(f"[levels] {key}: recovered share {row['recovered']:.3f}"
                    + (f"; against the no-motion level in the same gauge ({kept_level:.3f} dB) "
                       f"{row['recovered_kept_gauge']:.3f}" if row["recovered_kept_gauge"] is not None else "")
                    + f"; excess squared error left: criterion's image {row['left']['eval']:.3f}, render alone "
                      f"{row['left']['raw']:.3f}, all lines with the data without motion {row['left']['clean']:.3f}")
    (ROOT3 / "eval").mkdir(parents=True, exist_ok=True)
    out = ROOT3 / "eval" / f"{args.name}.json"
    out.write_text(json.dumps(res, indent=1))
    art = os.environ.get("MCGS_ARTIFACT_DIR")
    if art:
        (Path(art) / out.name).write_text(out.read_text())
    log(f"wrote {out.name}")


if __name__ == "__main__":
    main()
