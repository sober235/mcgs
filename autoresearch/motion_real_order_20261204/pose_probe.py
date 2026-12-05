#!/usr/bin/env python3
"""Can the pose of moved echo trains be read from a model that never fitted them? (amax, CPU; reads only)

    @python autoresearch/motion_real_order_20261204/pose_probe.py [--runs NAME ...] [--workers 8]

Background (RESULTS_B.md section 5): a state pose learned by gradient inside the training stays near zero, because
the image has already absorbed the moved data. Here the image is FIXED and has NOT seen the moved data: the finished
truth-weight runs (arm Ow) trained with weight 0 on exactly the moved echo trains. For those held-out trains one
rigid pose g is estimated by matching the measured k-space to the model's prediction,

    min_g  sum_coils sum_{held-out lines} | y_c - alpha F[ S_c (s o g^-1) ] |^2 ,

s = the run's saved complex T2W render (rec_raw of <exp>_canon.npz), alpha = one complex scale fitted on the lines
the run did fit, g = 6 numbers (axis-angle in degrees, translation in mm, FOV-centre origin: geom.Rigid), found by
Levenberg-Marquardt from zero with central differences. The warp is the simulator's exact Fourier rigid (warp.rigid,
here with threaded FFTs and checked against it). Nothing is trained and no GPU is used.

Runs (scout x data):
    rl_DTa   real order, brief movement (trains 62-67 held out):  Ow x moved,  Ow x unmoved,  B0 x moved
    kz_Tc    kz-linear order of the second version, lasting shift (44 trains held out): the same three
    il_Tc    interleaved order, lasting shift: Ow x moved (the order in which the second version's poses worked)
"unmoved" = the original scan's lines at the same positions: the estimate should be zero (false-motion control).
B0 = a model that fitted the moved lines: the estimate is expected near zero (the absorption seen in training).

Reading rule, written before the first run (2026-12-04):
    usable      error of the estimate on the moved data <= 0.3 mm (mean displacement inside the brain, the second
                version's pose limit) AND the unmoved control <= 0.2 mm (its "contaminated" limit);
    not usable  error >= half of the uncorrected displacement, or the unmoved control > 0.2 mm;
    between     reported as partial.
Also reported, never judged: the share of every train's measured energy that the scout explains (1 - |y - yhat|^2 /
|y|^2; held-out trains against fitted ones), and a one-step 6-parameter estimate per echo train.

Follow-up table (--table near; added 2026-12-04 AFTER the first table's result was seen, so it is exploratory and
changes no reading above): the first table showed that the scout explains an unseen echo train only when fitted
trains are close (kz_Tc, unmoved data: 0.82, 0.64, 0.40, 0.27, 0.17 of the energy of the first five held-out trains,
nothing beyond). Here the pose is estimated from the held-out trains within N trains of a fitted one only
(N = 2, 3, 5 for kz_Tc; N = 1 for rl_DTa), with up to 12 iterations, and the whole-block estimate of kz_Tc is run to
16 iterations (it was still moving after 4). Same limits: usable = error <= 0.3 mm and unmoved control <= 0.2 mm.
Written to <root4>/eval/pose_probe_near.json.

Written to <root4>/eval/pose_probe.json (and the artifact folder). No clock value is read, printed or written.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "motion_mild_adjust_20261121"))
import mcommon as c2  # noqa: E402  (second version's constants; puts the first version's folder on sys.path)

c1 = c2.c1
V2 = c2.ROOT2
R4 = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_motion_real_order_20261204")
ROOTS = dict(rl=R4, kz=V2, il=V2)
CASES = dict(rl_DTa=("rl", "DTa"), kz_Tc=("kz", "Tc"), il_Tc=("il", "Tc"))
RUNS = {  # name: (case, scout arm, data)
    "rl_DTa:Ow:moved": ("rl_DTa", "Ow", "moved"), "rl_DTa:Ow:unmoved": ("rl_DTa", "Ow", "unmoved"),
    "rl_DTa:B0:moved": ("rl_DTa", "B0", "moved"),
    "kz_Tc:Ow:moved": ("kz_Tc", "Ow", "moved"), "kz_Tc:Ow:unmoved": ("kz_Tc", "Ow", "unmoved"),
    "kz_Tc:B0:moved": ("kz_Tc", "B0", "moved"),
    "il_Tc:Ow:moved": ("il_Tc", "Ow", "moved"),
}
NEAR = {  # follow-up table: name -> (case, scout arm, data, trains from a fitted one or None = whole block, iterations)
    **{f"kz_Tc:Ow:{d}:near{n}": ("kz_Tc", "Ow", d, n, 12) for d in ("moved", "unmoved") for n in (2, 3, 5)},
    **{f"kz_Tc:Ow:{d}:all16": ("kz_Tc", "Ow", d, None, 16) for d in ("moved", "unmoved")},
    **{f"rl_DTa:Ow:{d}:near1": ("rl_DTa", "Ow", d, 1, 12) for d in ("moved", "unmoved")},
}
TABLES = dict(first=RUNS, near=NEAR)
STEP = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1])          # central-difference steps: degrees, mm
LIMITS = dict(usable_mm=0.3, control_mm=0.2, not_usable_share=0.5)
log = lambda *a: print(*a, flush=True)


# ------------------------------------------------------------------------------------------------ geometry
def xpose(x):
    import geom
    x = np.asarray(x, dtype=np.float64)
    return geom.Rigid(geom.rotmat(np.deg2rad(x[:3])), x[3:].copy())


def pose_x(g):
    import geom
    return np.concatenate([np.rad2deg(geom.axis_angle(g.R)), np.asarray(g.t, dtype=np.float64)])


def rigid_fast(vol, g, workers):
    """warp.rigid (vol o g^-1: three-shear Fourier rotations about the array centre, Fourier shift) with threaded
    FFTs. Same operations in the same order; main() checks it against warp.rigid."""
    import scipy.fft as sfft
    from scipy.spatial.transform import Rotation

    import warp

    def shear(v, axis, other, k):
        f = sfft.fftfreq(v.shape[axis]).reshape([-1 if a == axis else 1 for a in range(3)])
        x = (np.arange(v.shape[other]) - (v.shape[other] - 1) / 2.0).reshape([-1 if a == other else 1 for a in range(3)])
        return sfft.ifft(sfft.fft(v, axis=axis, workers=workers) * np.exp(-2j * np.pi * f * k * x), axis=axis,
                         workers=workers)

    def rot(v, i, j, angle):
        if angle == 0.0:
            return v
        k1, k2 = -np.tan(angle / 2.0), np.sin(angle)
        return shear(shear(shear(v, i, j, k1), j, i, k2), i, j, k1)

    out = np.asarray(vol).astype(np.complex128)
    if not np.allclose(g.R, np.eye(3), atol=1e-14):
        a0, a1, a2 = Rotation.from_matrix(g.R).as_euler("xyz")
        p = warp.PAD
        out = np.pad(out, p)
        out = rot(out, 1, 2, a0)
        out = rot(out, 2, 0, a1)
        out = rot(out, 0, 1, a2)
        out = out[p:-p, p:-p, p:-p]
    if np.any(g.t):
        k = sfft.fftn(out, workers=workers)
        for ax, s in enumerate(g.t):
            if s != 0:
                f = sfft.fftfreq(out.shape[ax]).reshape([-1 if a == ax else 1 for a in range(3)])
                k = k * np.exp(-2j * np.pi * f * s)
        out = sfft.ifftn(k, workers=workers)
    return out


def self_test():
    import geom
    import warp
    rng = np.random.default_rng(0)
    v = rng.normal(size=(24, 20, 18)) + 1j * rng.normal(size=(24, 20, 18))
    g = geom.Rigid(geom.rotmat(np.deg2rad([0.7, -1.1, 0.9])), np.array([0.4, -0.3, 0.25]))
    d = float(np.abs(rigid_fast(v, g, 2) - warp.rigid(v, g)).max())
    assert d < 1e-9, f"rigid_fast differs from warp.rigid by {d}"
    assert np.allclose(pose_x(xpose([0.3, -0.2, 0.9, 0.5, -0.4, 0.1])), [0.3, -0.2, 0.9, 0.5, -0.4, 0.1], atol=1e-9)
    return d


# ------------------------------------------------------------------------------------------------ one run
def energy(a):
    return float((a.real.astype(np.float64) ** 2 + a.imag.astype(np.float64) ** 2).sum())


def gram(J, r):
    """Normal equations of min |r - sum_p J_p d_p|^2 over real d: (Re J^H J, Re J^H r), float64 sums."""
    n = J.shape[0]
    H, b = np.empty((n, n)), np.empty(n)
    for a in range(n):
        b[a] = float((J[a].real.astype(np.float64) * r.real + J[a].imag.astype(np.float64) * r.imag).sum())
        for c in range(a, n):
            H[a, c] = H[c, a] = float((J[a].real.astype(np.float64) * J[c].real
                                       + J[a].imag.astype(np.float64) * J[c].imag).sum())
    return H, b


def one_step(J, r, cols_of_train):
    """One linearised 6-parameter step per echo train (None for a train without sampled lines or a singular fit)."""
    out = {}
    for t, cols in cols_of_train.items():
        if len(cols) == 0:
            out[t] = None
            continue
        H, b = gram(J[..., cols], r[..., cols])
        try:
            out[t] = np.linalg.solve(H + 1e-9 * np.trace(H) * np.eye(6), b).tolist()
        except np.linalg.LinAlgError:
            out[t] = None
    return out


def brain_err(xa, g_true, pts):
    d = np.linalg.norm(xpose(xa).apply(pts) - g_true.apply(pts), axis=-1)
    return dict(mean_mm=float(d.mean()), max_mm=float(d.max()))


def run_one(name, workers, out_path, max_it=4, near=None):
    import h5py

    import geom
    import simulate
    spec = RUNS[name] if name in RUNS else NEAR[name]
    case, arm, data = spec[:3]
    if len(spec) > 3:
        near, max_it = spec[3], spec[4]
    order, cond = CASES[case]
    root = ROOTS[order]
    cdir, res = root / "data" / order / cond, root / "trainer" / "results_arc"
    exp_ow, exp = f"mm_af12_{order}_{cond}_Ow", f"mm_af12_{order}_{cond}_{arm}"
    with np.load(cdir / "schedule.npz") as s:
        train_of, n_trains = s["train_of"], int(s["n_trains"])
    truth = json.loads((cdir / "motion_truth.json").read_text())
    w_ow = np.array([1.0 if v is None else v for v in json.loads((res / f"{exp_ow}_mm.json").read_text())["m2"]["w"]])
    held = np.flatnonzero(w_ow < 0.5)
    assert len(held) and np.array_equal(held, np.flatnonzero(truth["contaminated"])), "held-out trains != truth"
    with h5py.File(c1.MASKS["af12"], "r") as h:
        mask3 = h["mask"][:]
    assert (mask3 == mask3[:1]).all(), "the mask changes along the readout"
    sel = (mask3[0] > 0) & (train_of >= 0)                      # sampled phase-encode points inside the support
    tr_cols = train_of[sel]                                     # echo train of every selected column
    kcols = np.flatnonzero(~np.isin(tr_cols, held))
    kept = np.setdiff1d(np.arange(n_trains), held)
    dist = np.array([int(np.abs(kept - t).min()) for t in held])       # trains to the nearest fitted train
    used = held if near is None else held[dist <= int(near)]            # the trains the pose is estimated from
    hcols = np.flatnonzero(np.isin(tr_cols, used))
    cols_of_train = {int(t): np.flatnonzero(tr_cols == t) for t in range(n_trains)}
    src = cdir / "ksp_T2.h5" if data == "moved" else c1.HYW / "ksp_T2.h5"
    Y = simulate._read(src, ("kspace", "ksp"))[:, :, sel]       # (coils, readout, columns)
    csm = simulate._read(c1.HYW / "csm_espirit_T2.h5", ("map", "csm"))
    with np.load(res / f"{exp}_canon.npz") as z:
        scout = z["rec_raw"].astype(np.complex64)
    assert scout.shape == csm.shape[1:] == tuple(truth["shape"]), (scout.shape, csm.shape)
    brain = np.load(cdir / "brain.npy").astype(bool)
    pts = geom.grid_mm(brain.shape)[brain][::7]
    poses = [geom.Rigid.from_json(truth["train_poses"][int(t)]) for t in held]
    same = all(np.allclose(p.R, poses[0].R, atol=1e-9) and np.allclose(p.t, poses[0].t, atol=1e-9) for p in poses)
    g_true = poses[0] if data == "moved" else geom.Rigid.identity()
    log(f"[{name}] scout {exp}; {len(held)} held-out trains {held[0]}..{held[-1]}, pose from {[int(t) for t in used]}"
        if near is not None else f"[{name}] scout {exp}; pose from all held-out trains")
    log(f"[{name}] {len(held)} held-out trains {held[0]}..{held[-1]}, {len(hcols)} of {len(tr_cols)} "
        f"sampled lines; truth pose the same for all held-out trains: {same}")

    def lines(x):
        sg = scout if not np.any(x) else rigid_fast(scout, xpose(x), workers).astype(np.complex64)
        out = np.empty(Y.shape, dtype=np.complex64)
        for c in range(csm.shape[0]):
            out[c] = simulate.fft3c(csm[c] * sg, workers)[:, sel]
        return out

    K0 = lines(np.zeros(6))
    num = complex((np.conj(K0[..., kcols]).astype(np.complex128) * Y[..., kcols]).sum())
    alpha = num / energy(K0[..., kcols])                        # complex scale on the lines the run did fit
    a64 = np.complex64(alpha)
    model = lambda x: a64 * lines(x)

    def explained(r, cols):
        e = energy(Y[..., cols])
        return None if e <= 0 else 1.0 - energy(r[..., cols]) / e

    def jac(x):
        J = np.empty((6, *Y.shape), dtype=np.complex64)
        for p in range(6):
            e = np.zeros(6)
            e[p] = STEP[p]
            J[p] = (model(x + e) - model(x - e)) / np.complex64(2.0 * STEP[p])
        return J

    x = np.zeros(6)
    r = Y - a64 * K0
    del K0
    f = energy(r[..., hcols])
    rec = dict(name=name, case=case, order=order, cond=cond, scout_exp=exp, scout_arm=arm, data=data,
               alpha_abs=abs(alpha), alpha_phase_rad=float(np.angle(alpha)), n_trains=n_trains,
               heldout_trains=[int(t) for t in held], n_lines=int(len(tr_cols)), n_lines_heldout=int(len(hcols)),
               near=near, max_it=int(max_it), pose_from_trains=[int(t) for t in used],
               truth_same_pose=bool(same), truth_x=pose_x(g_true).tolist(),
               truth_brain_disp_mm=[float(truth["train_brain_disp_mm"][int(t)]) for t in held] if data == "moved" else None,
               truth_soft_amp=[float(truth["soft_amp"][int(t)]) for t in held] if data == "moved" else None,
               explained_fitted_lines=explained(r, kcols), explained_heldout_x0=explained(r, hcols),
               explained_per_train_x0=[explained(r, cols_of_train[t]) for t in range(n_trains)],
               n_lines_per_train=[int(len(cols_of_train[t])) for t in range(n_trains)], history=[])
    log(f"[{name}] alpha {abs(alpha):.4f} / {np.angle(alpha):+.4f} rad; explained share: fitted lines "
        f"{rec['explained_fitted_lines']:.4f}, held-out lines {rec['explained_heldout_x0']:.4f}")
    lam, J = 1e-2, None
    for it in range(max_it):
        J = jac(x)
        if it == 0:
            s0 = one_step(J, r, cols_of_train)
            rec["one_step_per_train_x0"] = [s0[t] for t in range(n_trains)]
        H, b = gram(J[..., hcols], r[..., hcols])
        accepted, d = False, np.zeros(6)
        for _ in range(4):
            d = np.linalg.solve(H + lam * np.diag(np.diag(H)), b)
            r2 = Y - model(x + d)
            f2 = energy(r2[..., hcols])
            if f2 < f:
                x, r, f, lam, accepted = x + d, r2, f2, lam / 3.0, True
                break
            lam *= 10.0
        rec["history"].append(dict(it=it + 1, accepted=accepted, x=x.tolist(), cost_rel=f / energy(Y[..., hcols]),
                                   step=d.tolist(), cond_H=float(np.linalg.cond(H))))
        log(f"[{name}] it {it + 1}: accepted {accepted} x {np.round(x, 3).tolist()} cost {rec['history'][-1]['cost_rel']:.5f}")
        if not accepted or float(np.abs(d).max()) < 0.01:
            break
    if rec["history"] and rec["history"][-1]["accepted"]:
        J = jac(x)                                              # at the estimate, for the per-train steps
    steps = one_step(J, r, {int(t): cols_of_train[int(t)] for t in held})
    rec["one_step_heldout_at_est"] = {str(t): (None if v is None else (x + np.asarray(v)).tolist())
                                      for t, v in steps.items()}
    err, err0 = brain_err(x, g_true, pts), brain_err(np.zeros(6), g_true, pts)
    rec.update(x_est=x.tolist(), explained_heldout_est=explained(r, hcols), err=err, err_uncorrected=err0,
               est_brain_disp_mm=brain_err(x, geom.Rigid.identity(), pts)["mean_mm"])
    log(f"[{name}] estimate {np.round(x, 3).tolist()} truth {np.round(rec['truth_x'], 3).tolist()} "
        f"error {err['mean_mm']:.3f} mm (uncorrected {err0['mean_mm']:.3f} mm); explained share of the held-out "
        f"lines {rec['explained_heldout_x0']:.4f} -> {rec['explained_heldout_est']:.4f}")
    Path(out_path).write_text(json.dumps(rec))


def verdicts(runs, suffixes=("",)):
    out = {}
    for case, suf in [(c, s) for c in CASES for s in suffixes]:
        m, u = runs.get(f"{case}:Ow:moved{suf}"), runs.get(f"{case}:Ow:unmoved{suf}")
        if not m:
            continue
        e, e0 = m["err"]["mean_mm"], m["err_uncorrected"]["mean_mm"]
        ctrl = None if u is None else u["est_brain_disp_mm"]
        if e >= LIMITS["not_usable_share"] * e0 or (ctrl is not None and ctrl > LIMITS["control_mm"]):
            reading = "not usable"
        elif e <= LIMITS["usable_mm"] and ctrl is not None and ctrl <= LIMITS["control_mm"]:
            reading = "usable"
        else:
            reading = "partial" if ctrl is not None else "no unmoved control"
        b0 = runs.get(f"{case}:B0:moved")
        out[case + suf] = dict(err_mm=e, uncorrected_mm=e0, unmoved_control_mm=ctrl, reading=reading,
                               absorbed_model_est_mm=None if b0 is None else b0["est_brain_disp_mm"],
                               x_est=m["x_est"], truth_x=m["truth_x"], pose_from_trains=m.get("pose_from_trains"),
                               iterations=len(m["history"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="first", choices=sorted(TABLES))
    ap.add_argument("--runs", nargs="+", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--one", help="internal: one run in this process, result written to --out")
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.one:
        run_one(args.one, args.workers, args.out)
        return
    table = TABLES[args.table]
    names = args.runs or list(table)
    assert all(n in table for n in names), f"runs of table {args.table}: {list(table)}"
    log(f"self-test: rigid_fast against warp.rigid, max difference {self_test():.2e}")
    tmp = R4 / "eval" / "pose_probe_parts"
    tmp.mkdir(parents=True, exist_ok=True)
    procs = {n: subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--one", n, "--workers",
                                  str(args.workers), "--out", str(tmp / (n.replace(":", "_") + ".json"))])
             for n in names}
    failed = [n for n, p in procs.items() if p.wait() != 0]
    runs = {n: json.loads((tmp / (n.replace(":", "_") + ".json")).read_text()) for n in names if n not in failed}
    sufs = ("",) if args.table == "first" else sorted({":" + n.split(":")[3] for n in names})
    out = dict(table=args.table, limits=LIMITS, step=STEP.tolist(), failed=failed, verdicts=verdicts(runs, sufs),
               runs=runs)
    dst = R4 / "eval" / ("pose_probe.json" if args.table == "first" else f"pose_probe_{args.table}.json")
    dst.write_text(json.dumps(out, indent=1) + "\n")
    art = os.environ.get("MCGS_ARTIFACT_DIR")
    if art:
        (Path(art) / dst.name).write_text(dst.read_text())
    for k, v in out["verdicts"].items():
        log(f"{k}: {json.dumps(v)}")
    log(f"failed: {failed}; wrote {dst.name}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
