#!/usr/bin/env python3
"""Part 3 (PLAN_C.md), step 3: the pose of a held-out state by registration against the scout (amax, CPU).

    @python autoresearch/motion_real_order_20261204/hold_reg.py --cond DTc [--near 3] [--also 2 5] [--workers 6]
    @python autoresearch/motion_real_order_20261204/hold_reg.py --selfcheck
    @python autoresearch/motion_real_order_20261204/hold_reg.py --cond DTc --rehearse --max-it 2

For every state other than the reference state, one rigid pose g (6 numbers: axis-angle in degrees, translation in
mm, FOV-centre origin) from

    min_g  sum_coils sum_lines | y_c - alpha F[ S_c (s o g^-1) ] |^2

over the lines of that state's held-out echo trains within --near trains of a fitted one. s = the scout run's saved
complex T2W render (rec_raw of arm Hs), y = the measured T2W k-space that the training fits, alpha = one complex
scale fitted on the lines the scout did fit. Levenberg-Marquardt from zero, central differences (0.1 deg / 0.1 mm),
at most 12 iterations, stopped when no step is accepted or the largest step component is below 0.01: the estimator
of pose_probe.py (RESULTS_B.md section 7), copied here WITHOUT any truth input. --selfcheck runs it on that probe's
kz_Tc case (3 trains next to the junction) and compares with the estimate recorded there.

Order of the steps: the estimate is computed in its own process, which opens neither the motion truth nor the
original scan, and is written to the refit's file (<root>/given/<exp of arm Hr>.json: every weight 1, the scout's
boundaries, the registered poses). Only then the truth is opened for the report: the error of the estimate (mean
displacement inside the brain between the estimated and the true pose), the estimates with the other --also N (not
used for training) and the same registration on the ORIGINAL (unmoved) scan's lines, which should give zero.
Report: <root>/eval/hold_reg_<exp of arm Hr>.json (and the artifact folder). No clock value is read or written.

--rehearse runs the same code on the 30-iteration SMOKE scout (smoke_<exp of arm Hs>) and writes everything under
the tag "rehearsal" (given file kind "rehearsal"): it only shows that every step runs before the real scout
exists. Its pose means nothing and enters no result or training.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MAX_IT = 12
LIMITS = dict(usable_mm=0.3, control_mm=0.2, not_usable_share=0.5)       # the probe's reading rule (report only)
log = lambda *a: print(*a, flush=True)


# ------------------------------------------------------------------------------------------------ pure pieces
def near_trains(w, state_of_train, state, near):
    """Held-out echo trains (w < 0.5) of one state that lie within `near` trains of a fitted train (w >= 0.5)."""
    w, st = np.asarray(w, dtype=np.float64), np.asarray(state_of_train)
    held = np.flatnonzero((w < 0.5) & (st == int(state)))
    kept = np.flatnonzero(w >= 0.5)
    assert len(kept), "no fitted echo train"
    dist = np.array([int(np.abs(kept - t).min()) for t in held], dtype=np.int64)
    return held[dist <= int(near)]


def reading(err_mm, uncorrected_mm, control_mm):
    if err_mm >= LIMITS["not_usable_share"] * uncorrected_mm or (control_mm is not None and control_mm > LIMITS["control_mm"]):
        return "not usable"
    if err_mm <= LIMITS["usable_mm"] and control_mm is not None and control_mm <= LIMITS["control_mm"]:
        return "usable"
    return "partial" if control_mm is not None else "no unmoved control"


# ------------------------------------------------------------------------------------------------ the estimator
def estimate(scout, Y, csm, sel, hcols, kcols, workers, label, cols_of_train=None, max_it=MAX_IT):
    """Pose of the lines `hcols` against the scout image. No truth input. Returns the estimate and its history."""
    import simulate
    from pose_probe import STEP, energy, gram, rigid_fast, xpose

    def lines(x):
        sg = scout if not np.any(x) else rigid_fast(scout, xpose(x), workers).astype(np.complex64)
        out = np.empty(Y.shape, dtype=np.complex64)
        for c in range(csm.shape[0]):
            out[c] = simulate.fft3c(csm[c] * sg, workers)[:, sel]
        return out

    K0 = lines(np.zeros(6))
    num = complex((np.conj(K0[..., kcols]).astype(np.complex128) * Y[..., kcols]).sum())
    alpha = num / energy(K0[..., kcols])                        # complex scale on the lines the scout did fit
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
    rec = dict(alpha_abs=abs(alpha), alpha_phase_rad=float(np.angle(alpha)),
               explained_fitted_lines=explained(r, kcols), explained_used_x0=explained(r, hcols), history=[])
    if cols_of_train is not None:
        rec["explained_per_train_x0"] = [explained(r, cols_of_train[t]) for t in sorted(cols_of_train)]
    log(f"[{label}] alpha {abs(alpha):.4f} / {np.angle(alpha):+.4f} rad; explained share: fitted lines "
        f"{rec['explained_fitted_lines']:.4f}, lines used {rec['explained_used_x0']:.4f}")
    lam = 1e-2
    for it in range(max_it):
        J = jac(x)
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
        log(f"[{label}] it {it + 1}: accepted {accepted} x {np.round(x, 3).tolist()} cost {rec['history'][-1]['cost_rel']:.5f}")
        if not accepted or float(np.abs(d).max()) < 0.01:
            break
    last = rec["history"][-1]
    rec.update(x=x.tolist(), explained_used_est=explained(r, hcols), iterations=len(rec["history"]),
               converged=bool((not last["accepted"]) or float(np.abs(last["step"]).max()) < 0.01))
    return rec


def load_case(c1, root, af, order, cond, scout_exp, data):
    """Schedule, sampled columns, measured lines ("moved": the data the training fits; "unmoved": the original scan),
    coil maps and the scout image. Opens no truth file."""
    import h5py

    import simulate
    cdir, res = root / "data" / order / cond, root / "trainer" / "results_arc"
    with np.load(cdir / "schedule.npz") as s:
        train_of, n_trains = s["train_of"], int(s["n_trains"])
    with h5py.File(c1.MASKS[af], "r") as h:
        mask3 = h["mask"][:]
    assert (mask3 == mask3[:1]).all(), "the mask changes along the readout"
    sel = (mask3[0] > 0) & (train_of >= 0)                      # sampled phase-encode points inside the support
    tr_cols = train_of[sel]                                     # echo train of every selected column
    src = cdir / "ksp_T2.h5" if data == "moved" else c1.HYW / "ksp_T2.h5"
    Y = simulate._read(src, ("kspace", "ksp"))[:, :, sel]       # (coils, readout, columns)
    csm = simulate._read(c1.HYW / "csm_espirit_T2.h5", ("map", "csm"))
    with np.load(res / f"{scout_exp}_canon.npz") as z:
        scout = z["rec_raw"].astype(np.complex64)
    assert scout.shape == csm.shape[1:], (scout.shape, csm.shape)
    return dict(n_trains=n_trains, sel=sel, tr_cols=tr_cols, Y=Y, csm=csm, scout=scout,
                cols_of_train={int(t): np.flatnonzero(tr_cols == t) for t in range(n_trains)})


def run_part(c1, root, af, order, cond, scout_exp, w, state_of_train, state, near, data, workers, label,
             max_it=MAX_IT):
    case = load_case(c1, root, af, order, cond, scout_exp, data)
    used = near_trains(w, state_of_train, state, near)
    assert len(used), f"state {state}: no held-out echo train within {near} trains of a fitted one"
    fitted = np.flatnonzero(np.asarray(w) >= 0.5)
    hcols = np.flatnonzero(np.isin(case["tr_cols"], used))
    kcols = np.flatnonzero(np.isin(case["tr_cols"], fitted))
    log(f"[{label}] scout {scout_exp}; state {state}, pose from trains {[int(t) for t in used]}: {len(hcols)} of "
        f"{len(case['tr_cols'])} sampled lines; data {data}")
    rec = estimate(case["scout"], case["Y"], case["csm"], case["sel"], hcols, kcols, workers, label,
                   cols_of_train=case["cols_of_train"], max_it=max_it)
    rec.update(label=label, scout_exp=scout_exp, state=int(state), near=int(near), data=data,
               pose_from_trains=[int(t) for t in used], n_lines_used=int(len(hcols)),
               n_lines_fitted=int(len(kcols)), n_lines=int(len(case["tr_cols"])))
    log(f"[{label}] estimate {np.round(rec['x'], 3).tolist()} after {rec['iterations']} iterations (converged "
        f"{rec['converged']}); explained share of the lines used {rec['explained_used_x0']:.4f} -> "
        f"{rec['explained_used_est']:.4f}")
    return rec


# ------------------------------------------------------------------------------------------------ entry points
def selfcheck(workers):
    """The estimator on the probe's kz_Tc case (second version's root, arm Ow, 3 trains next to the junction)."""
    import pose_probe as pp
    want = json.loads((pp.R4 / "eval" / "pose_probe_near.json").read_text())["runs"]["kz_Tc:Ow:moved:near3"]
    log(f"self-test of the warp: {pp.self_test():.2e}")
    exp = "mm_af12_kz_Tc_Ow"
    w = np.array([1.0 if v is None else v for v in
                  json.loads((pp.V2 / "trainer" / "results_arc" / f"{exp}_mm.json").read_text())["m2"]["w"]])
    state = (w < 0.5).astype(np.int64)                          # the held-out block is the one other state
    rec = run_part(pp.c1, pp.V2, "af12", "kz", "Tc", exp, w, state, 1, 3, "moved", workers, "selfcheck kz_Tc near3")
    d = float(np.abs(np.asarray(rec["x"]) - np.asarray(want["x_est"])).max())
    same = rec["pose_from_trains"] == want["pose_from_trains"] and rec["iterations"] == len(want["history"])
    log(f"selfcheck: estimate {np.round(rec['x'], 5).tolist()} against the probe's {np.round(want['x_est'], 5).tolist()}: "
        f"largest difference {d:.2e}; same trains and iteration count: {same}")
    assert d < 1e-5 and same, "hold_reg's estimator does not reproduce pose_probe"
    log("SELFCHECK ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--af", default="af12")
    ap.add_argument("--order", default="rl")
    ap.add_argument("--cond")
    ap.add_argument("--near", type=int, default=3)
    ap.add_argument("--also", type=int, nargs="*", default=[2, 5], help="other N, estimates reported only")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--max-it", type=int, default=MAX_IT)
    ap.add_argument("--primary-only", action="store_true",
                    help="only the estimate the refit needs: write the refit's file and stop (the report parts and "
                         "the truth are left to a second call, which keeps the finished part)")
    ap.add_argument("--rehearse", action="store_true",
                    help="code rehearsal on the SMOKE scout; written under the tag 'rehearsal', enters no result")
    ap.add_argument("--one", help="internal: state:near:data, one estimate in this process, written to --out")
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.selfcheck:
        selfcheck(args.workers)
        return
    import r2c  # noqa: E402  (r2common first: this study's root; the arms Hs and Hr)
    import mcommon as c2
    import mpatch
    from hold_prep import refit_file, sha256, write_once

    assert args.cond, "--cond is required"
    af, order, cond = args.af, args.order, args.cond
    scout_exp, refit_exp = c2.exp_name(af, order, cond, "Hs"), c2.exp_name(af, order, cond, "Hr")
    tag, kind = ("rehearsal", "rehearsal") if args.rehearse else ("", "refit")
    if args.rehearse:
        scout_exp, refit_exp = "smoke_" + scout_exp, c2.exp_name(af, order, cond, "Hr", tag=tag)
    else:
        assert args.max_it == MAX_IT, "the registration of a result uses the plan's iteration limit"
    gfile = r2c.given_path(af, order, cond, "Hs")
    scout = json.loads(gfile.read_text())
    mm = json.loads((c2.RES2 / f"{scout_exp}_mm.json").read_text())
    w = np.asarray(scout["w"], dtype=np.float64)
    assert mm["m2"]["mode"] == "hold" and [1.0 if v is None else float(v) for v in mm["m2"]["w"]] == w.tolist(), \
        "the scout run did not train on its given weights"
    state_of_train = mpatch.relabel_states(int(scout["n_trains"]), scout["boundaries"], int(scout["ref_train"]))
    states = [int(k) for k in sorted(set(state_of_train.tolist())) if k != 0]
    canon_sha = sha256(c2.RES2 / f"{scout_exp}_canon.npz")
    if args.one:
        k, near, data = args.one.split(":")
        rec = run_part(c2.c1, r2common_root(), af, order, cond, scout_exp, w, state_of_train, int(k), int(near), data,
                       args.workers, f"{cond} state {k} N={near} {data}", max_it=args.max_it)
        rec["scout_canon_sha256"] = canon_sha
        Path(args.out).write_text(json.dumps(rec))
        return
    import pose_probe as pp
    log(f"self-test of the warp: {pp.self_test():.2e}")
    tmp = r2common_root() / "eval" / "hold_reg_parts"
    tmp.mkdir(parents=True, exist_ok=True)
    part = lambda key: tmp / f"{refit_exp}_{key.replace(':', '_')}.json"
    launch = lambda key: subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--af", af, "--order", order,
                                           "--cond", cond, "--one", key, "--workers", str(args.workers), "--out",
                                           str(part(key)), "--max-it", str(args.max_it),
                                           *(["--rehearse"] if args.rehearse else [])])
    primary = [f"{k}:{args.near}:moved" for k in states]
    others = [] if args.primary_only else \
        [f"{k}:{n}:moved" for k in states for n in args.also if n != args.near] + \
        [f"{k}:{args.near}:unmoved" for k in states]
    # a part that was finished for this very scout image is kept (a rerun after a failure repeats nothing)
    have = lambda key: part(key).exists() and json.loads(part(key).read_text()).get("scout_canon_sha256") == canon_sha
    kept = [key for key in primary + others if have(key)]
    if kept:
        log(f"kept finished parts: {kept}")
    procs = {key: launch(key) for key in primary + others if key not in kept}
    wait = lambda key: procs[key].wait() if key in procs else 0
    failed = [key for key in primary if wait(key) != 0]
    assert not failed, f"the registration failed: {failed}"
    est = {key: json.loads(part(key).read_text()) for key in primary}
    poses = [None] + [dict(theta_deg=est[f"{k}:{args.near}:moved"]["x"][:3], t_mm=est[f"{k}:{args.near}:moved"]["x"][3:])
                      for k in states]
    src = dict(scout_exp=scout_exp, scout_canon_sha256=canon_sha,
               scout_given_sha256=sha256(gfile), near=int(args.near), max_it=int(args.max_it),
               estimator="hold_reg.py: Levenberg-Marquardt from zero on the held-out trains next to fitted ones",
               states={str(k): {f: est[f"{k}:{args.near}:moved"][f] for f in
                                ("pose_from_trains", "n_lines_used", "iterations", "converged", "explained_used_x0",
                                 "explained_used_est")} for k in states})
    dst = r2c.given_path(af, order, cond, "Hr", tag=tag)
    new = write_once(dst, refit_file(scout, poses, kind, src))
    log(f"{'wrote' if new else 'kept'} {dst.name}: poses {json.dumps(poses[1:])}")
    if args.primary_only:
        log("PRIMARY ok (the report is left to a second call)")
        return
    # ---- from here on: the report (truth and the original scan); nothing below changes the file above
    import geom
    failed = [key for key in others if wait(key) != 0]
    allp = {**est, **{key: json.loads(part(key).read_text()) for key in others if key not in failed}}
    cdir = c2.DATA2 / order / cond
    truth = json.loads((cdir / "motion_truth.json").read_text())
    brain = np.load(cdir / "brain.npy").astype(bool)
    pts = geom.grid_mm(brain.shape)[brain][::7]
    ref_pose = geom.Rigid.from_json(truth["train_poses"][int(scout["ref_train"])])
    out = dict(refit_exp=refit_exp, scout_exp=scout_exp, given_file=str(dst), given_sha256=sha256(dst), near=int(args.near),
               limits=LIMITS, failed=failed, states={}, parts=allp)
    for k in states:
        trains = np.flatnonzero(state_of_train == k)
        rel = [geom.Rigid.from_json(truth["train_poses"][int(t)]).compose(ref_pose.inverse()) for t in trains]
        same = all(np.allclose(p.R, rel[0].R, atol=1e-9) and np.allclose(p.t, rel[0].t, atol=1e-9) for p in rel)
        g_true = rel[0]
        e0 = pp.brain_err(np.zeros(6), g_true, pts)
        d = dict(trains=[int(trains[0]), int(trains[-1])], truth_same_pose=bool(same), truth_x=pp.pose_x(g_true).tolist(),
                 truth_states=sorted(set(int(truth["state_of_train"][int(t)]) for t in trains)),
                 uncorrected=e0, estimates={})
        for key, rec in allp.items():
            kk, near, data = key.split(":")
            if int(kk) != k:
                continue
            target = g_true if data == "moved" else geom.Rigid.identity()
            d["estimates"][f"N{near}:{data}"] = dict(x=rec["x"], iterations=rec["iterations"], converged=rec["converged"],
                                                     pose_from_trains=rec["pose_from_trains"],
                                                     err=pp.brain_err(np.asarray(rec["x"]), target, pts),
                                                     est_brain_disp_mm=pp.brain_err(np.asarray(rec["x"]), geom.Rigid.identity(), pts)["mean_mm"])
        p, c = d["estimates"][f"N{args.near}:moved"], d["estimates"].get(f"N{args.near}:unmoved")
        ctrl = None if c is None else c["est_brain_disp_mm"]
        d.update(err_mm=p["err"]["mean_mm"], unmoved_control_mm=ctrl,
                 reading=reading(p["err"]["mean_mm"], e0["mean_mm"], ctrl))
        out["states"][str(k)] = d
        log(f"state {k} (trains {d['trains'][0]}..{d['trains'][1]}): estimate {np.round(p['x'], 3).tolist()} truth "
            f"{np.round(d['truth_x'], 3).tolist()} error {d['err_mm']:.3f} mm (uncorrected {e0['mean_mm']:.3f} mm); "
            f"unmoved control {ctrl if ctrl is None else round(ctrl, 3)} mm; reading: {d['reading']}")
        for name, e in sorted(d["estimates"].items()):
            log(f"    {name}: x {np.round(e['x'], 3).tolist()} error {e['err']['mean_mm']:.3f} mm, iterations {e['iterations']}")
    rep = r2common_root() / "eval" / f"hold_reg_{refit_exp}.json"
    rep.write_text(json.dumps(out, indent=1) + "\n")
    art = os.environ.get("MCGS_ARTIFACT_DIR")
    if art:
        (Path(art) / rep.name).write_text(rep.read_text())
        (Path(art) / dst.name).write_text(dst.read_text())
    log(f"failed report parts: {failed}; wrote {rep.name}")


def r2common_root():
    import r2common
    return r2common.ROOT4


if __name__ == "__main__":
    main()
