#!/usr/bin/env python3
"""Numbers and verdicts of part 3 (PLAN_C.md; amax, CPU; reads only). Through gpu.py --cpu:

    @python autoresearch/motion_real_order_20261204/rjudge_c.py [--cond DTc]

The second version's evaluation (mevaluate) on this study's root with the part-3 arms (r2c.py). Rows of one
condition: B0, Bj and Op (part 2) and the two new ones, Hs (the scout) and Hr (the refit with the registered pose).
T2 = the evaluation image for arms with weights or states (only the kept lines of the reference state inserted);
recovered share against B0 (no-motion level = the second version's il:C0:B0). Verdicts as written in PLAN_C.md:
C1 (recovered share of Hr), C2 (T1 of Hr against the no-motion level). Reported only: the share of Op, the state
errors of Hr (its fixed poses against the truth) and of the identity, the registration report of hold_reg.py.
Written to <root4>/eval/rjudge_c.json (and the artifact folder). No clock value.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2c  # noqa: E402  (first: r2common, the part-2 arms, then Hs and Hr)
import r2common  # noqa: E402

import mevaluate as ev  # noqa: E402

ARMS = ("B0", "Bj", "Op", "Hs", "Hr")
REF_EXP = ev.exp_name("af12", "il", "C0", "B0")
LIM = dict(c1_pass=0.5, c1_fail=0.25, c2_dT1=-0.05)
# the kept-lines image is also the evaluation image of the arms whose weights come from a file
ev.weighted = lambda arm: ev.ARMS2[arm]["m2"] in ("adaptive", "truth", "hold")


def c1_reading(x):
    return "passed" if x >= LIM["c1_pass"] else ("failed" if x < LIM["c1_fail"] else "partial")


def registration_block(reg):
    """What the judge file carries of hold_reg.py's report (also used by the figure's dry run)."""
    return dict(given_sha256=reg["given_sha256"], near=reg["near"], failed=reg["failed"],
                states={k: {f: s[f] for f in ("trains", "truth_x", "uncorrected", "err_mm", "unmoved_control_mm",
                                              "reading", "estimates")} for k, s in reg["states"].items()})


def same_pose(run_poses, reg):
    """Report only: did the refit run carry the pose that the registration report describes? Largest difference
    between the run's given poses (states 1..) and the report's estimates from the N trains that were used."""
    if not run_poses:
        return None
    d = 0.0
    for k, s in reg["states"].items():
        x = s["estimates"][f"N{reg['near']}:moved"]["x"]
        g = run_poses[int(k)]
        d = max(d, float(np.abs(np.asarray(g["theta_deg"] + g["t_mm"]) - np.asarray(x)).max()))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", default="rl")
    ap.add_argument("--cond", default="DTc")
    args = ap.parse_args()
    order, cond = args.order, args.cond
    rows = [(order, cond, a) for a in ARMS]
    ledger = [r for r in ev.load_ledger() if r.get("tag", "") == "" and (r["order"], r["cond"], r["arm"]) in rows]
    ref = [r for r in ev.load_ledger(r2common.V2_ROOT / "ledger.jsonl") if r["exp"] == REF_EXP]
    assert ref, f"{REF_EXP} missing in the second version's ledger"
    ev.fill_scores(ledger)
    tab = ev.table(ledger + ref[-1:])
    nm = dict(T1=ev.val(tab, "il", "C0", "B0", c="T1"), T2=ev.val(tab, "il", "C0", "B0"))
    truth = ev._truth(order, cond)
    brain = np.load(ev._cdir(order, cond) / "brain.npy")
    out = dict(order=order, cond=cond, no_motion=dict(exp=REF_EXP, **nm), rows=[], missing=[], verdicts={}, limits=LIM)
    by = {}
    for _, _, arm in rows:
        r = next((x for x in tab if (x["order"], x["cond"], x["arm"]) == (order, cond, arm)), None)
        if r is None:
            out["missing"].append(ev.exp_name("af12", order, cond, arm))
            continue
        d = dict(exp=r["exp"], arm=arm, T1=r["T1"]["head_psnr"], T2_all=r["T2"]["head_psnr"],
                 T2_eval=r["T2"]["head_psnr_eval"], T2_raw=r["T2"].get("head_psnr_raw"),
                 dT1=r["T1"]["head_psnr"] - nm["T1"])
        d["recovered"] = ev.recovered(tab, order, cond, arm)
        b0 = ev.val(tab, order, cond, "B0")
        d["minus_B0_dB"] = None if (b0 is None or d["T2_eval"] is None) else d["T2_eval"] - b0
        mm = ev._load_mm(r["exp"])
        if mm is not None:
            w = np.asarray([1.0 if v is None else v for v in mm["m2"]["w"]], dtype=float)
            d.update(m2_mode=mm["m2"]["mode"], n_w0=int((w < 0.5).sum()), down=[int(i) for i in np.flatnonzero(w < 1.0)][:60],
                     given=mm["m2"].get("given"))
            m3 = mm.get("m3")
            if m3:
                d.update(m3_mode=m3["mode"], n_states=int(m3.get("n", 1) or 1), boundaries=m3.get("boundaries"),
                         final_poses=m3.get("final_poses"), given_poses=m3.get("given_poses"),
                         states=ev.state_errors(mm, truth, brain),
                         states_identity=ev.state_errors(mm, truth, brain, poses="identity"))
        by[arm] = d
        out["rows"].append(d)
    v = out["verdicts"]
    hr, op = by.get("Hr"), by.get("Op")
    if hr and hr.get("recovered") and hr["recovered"].get("value") is not None:
        x = hr["recovered"]["value"]
        up = op["recovered"]["value"] if op and op.get("recovered") and op["recovered"].get("value") else None
        v["C1"] = dict(recovered=x, reading=c1_reading(x), upper_Op=up, share_of_upper=None if not up else x / up,
                       minus_B0_dB=hr["minus_B0_dB"])
        v["C2"] = dict(dT1=hr["dT1"], passed=bool(hr["dT1"] >= LIM["c2_dT1"]))
    rep = r2common.ROOT4 / "eval" / f"hold_reg_{ev.exp_name('af12', order, cond, 'Hr')}.json"
    if rep.exists():
        out["registration"] = registration_block(json.loads(rep.read_text()))
        out["registration"]["run_pose_minus_estimate_max"] = same_pose((hr or {}).get("given_poses"), out["registration"])
    bad = ev.clock_keys(out)
    assert not bad, f"clock keys: {bad}"
    dst = r2common.ROOT4 / "eval" / ("rjudge_c.json" if (order, cond) == ("rl", "DTc") else f"rjudge_c_{order}_{cond}.json")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1) + "\n")
    art = os.environ.get("MCGS_ARTIFACT_DIR")
    if art:
        (Path(art) / dst.name).write_text(dst.read_text())
    for d in out["rows"]:
        rec = d.get("recovered") or {}
        st = d.get("states") or {}
        print(f"{d['exp']}: T1 {d['T1']:.3f} ({d['dT1']:+.3f})  T2 eval {d['T2_eval']:.3f} (all lines {d['T2_all']:.3f})"
              + (f"  recovered {rec['value']:.3f}" if rec.get("value") is not None else "")
              + (f"  minus B0 {d['minus_B0_dB']:+.3f}" if d.get("minus_B0_dB") is not None else "")
              + (f"  weight-0 trains {d['n_w0']}" if "n_w0" in d else "")
              + (f"  states {d['n_states']} boundaries {d['boundaries']} pose error {st.get('tre_mean_mm_max')}"
                 if "n_states" in d else ""), flush=True)
    for k, x in v.items():
        print(f"{k}: {json.dumps(x)}", flush=True)
    if "registration" in out:
        for k, s in out["registration"]["states"].items():
            print(f"registration state {k}: error {s['err_mm']:.3f} mm (uncorrected {s['uncorrected']['mean_mm']:.3f}), "
                  f"unmoved control {s['unmoved_control_mm']}, reading {s['reading']}", flush=True)
        print(f"refit's fixed pose minus the report's estimate (largest of the six numbers): "
              f"{out['registration']['run_pose_minus_estimate_max']}", flush=True)
    print(f"missing: {out['missing']}; wrote {dst.name}", flush=True)


if __name__ == "__main__":
    main()
