#!/usr/bin/env python3
"""Numbers and verdicts of part 2 (PLAN_B.md; amax, CPU; reads only). Through gpu.py --cpu:

    @python autoresearch/motion_real_order_20261204/rjudge_b.py

The second version's evaluation (mevaluate) on this study's root, with the two part-2 arms (r2b.py). For every row of
the part-2 matrix (and the part-1 rows it needs: rl:Tc:B0, rl:Tc:Op): T1, T2 (evaluation image for arms with weights
or states), recovered share against B0 of the same condition (no-motion level = the second version's il:C0:B0), the
junctions found, the excursion trains, the states and their poses, the truth's boundaries. Then G0 and P1-P3 as
written in PLAN_B.md. Reported only, never judged: the second version's weight summary (weight_detection), the state
errors (state_errors, final poses and identity) and the per-train curves for the figure (final w and z, z at the
detection, the truth's contaminated trains and states). Written to <root4>/eval/rjudge_b.json (and the artifact
folder). No clock value.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2b  # noqa: E402  (first: r2common, then the arms Ob and Bj)
import r2common  # noqa: E402

import mevaluate as ev  # noqa: E402

PART2 = [("rl", "C0", "Bj"), ("rl", "Tc", "Ob"), ("rl", "DTc", "B0"), ("rl", "DTc", "Bj"), ("rl", "DTc", "Op"),
         ("rl", "DTa", "B0"), ("rl", "DTa", "Bj"), ("rl", "DTa", "Ow")]
NEEDED = [("rl", "Tc", "B0"), ("rl", "Tc", "Op")]
REF_EXP = ev.exp_name("af12", "il", "C0", "B0")
LIM = dict(dpsnr=-0.05, w1=0.99, p1_hi=0.5, p1_lo=0.25, p3_recover=0.5, p3_gain_db=0.05, tol=1)


def true_junctions(truth):
    c = np.asarray(truth.get("contaminated", []), dtype=bool)
    return [int(j) for j in np.flatnonzero(np.diff(c.astype(int)) != 0) + 1]


def detection(found, true, tol):
    hit = [any(abs(f - t) <= tol for f in found) for t in true]
    extra = [f for f in found if all(abs(f - t) > tol for t in true)]
    return dict(true=true, found=found, all_found=bool(all(hit)) if true else None, extra=extra,
                passed=bool(all(hit) and not extra))


def main():
    rows = PART2 + NEEDED
    ledger = [r for r in ev.load_ledger() if r.get("tag", "") == "" and (r["order"], r["cond"], r["arm"]) in rows]
    ref = [r for r in ev.load_ledger(r2common.V2_ROOT / "ledger.jsonl") if r["exp"] == REF_EXP]
    assert ref, f"{REF_EXP} missing in the second version's ledger"
    ev.fill_scores(ledger)
    tab = ev.table(ledger + ref[-1:])
    nm = dict(T1=ev.val(tab, "il", "C0", "B0", c="T1"), T2=ev.val(tab, "il", "C0", "B0"))
    out = dict(no_motion=dict(exp=REF_EXP, **nm), rows=[], missing=[], verdicts={}, limits=LIM)
    by = {}
    for order, cond, arm in rows:
        r = next((x for x in tab if (x["order"], x["cond"], x["arm"]) == (order, cond, arm)), None)
        if r is None:
            out["missing"].append(ev.exp_name("af12", order, cond, arm))
            continue
        d = dict(exp=r["exp"], cond=cond, arm=arm, T1=r["T1"]["head_psnr"], T2_all=r["T2"]["head_psnr"],
                 T2_eval=r["T2"]["head_psnr_eval"])
        truth = ev._truth(order, cond)
        d["true_junctions"] = true_junctions(truth)
        if cond != "C0":
            d["recovered"] = ev.recovered(tab, order, cond, arm)
            b0 = ev.val(tab, order, cond, "B0")
            d["minus_B0_dB"] = None if b0 is None else d["T2_eval"] - b0
        else:
            d["dT1"] = d["T1"] - nm["T1"]
            d["dT2"] = d["T2_eval"] - nm["T2"]
        mm = ev._load_mm(r["exp"])
        if mm is not None:
            w = np.asarray([1.0 if v is None else v for v in mm["m2"]["w"]], dtype=float)
            d["frac_w1"] = float((w == 1.0).mean())
            d["down"] = [int(i) for i in np.flatnonzero(w < 1.0)]
            d["rim"] = mm["m2"].get("rim")
            m3 = mm.get("m3") or {}
            d["n_states"] = int(m3.get("n", 1) or 1)
            d["boundaries"] = m3.get("boundaries")
            d["final_poses"] = m3.get("final_poses")
            d["truth_poses"] = truth.get("state_poses")
            # reported only, never judged (PLAN_B.md has no limit on them): the second version's weight and state
            # summaries, and the per-train curves the figure draws
            d["weights"] = ev.weight_detection(mm, truth)
            if mm.get("m3"):
                brain = np.load(ev._cdir(order, cond) / "brain.npy")
                d["states"] = ev.state_errors(mm, truth, brain)
                d["states_identity"] = ev.state_errors(mm, truth, brain, poses="identity")
            d["curves"] = dict(w=[round(float(x), 4) for x in w], z_final=mm["m2"].get("z"),
                               truth_contaminated=[bool(x) for x in truth.get("contaminated", [])],
                               truth_state=[int(x) for x in truth.get("state_of_train", [])])
            j = m3.get("junction")
            if j is not None:
                d["junctions_found"] = j.get("junctions")
                d["junctions_kept"] = j.get("kept")
                d["excursion"] = m3.get("excursion")
                d["detected_at"] = j.get("it")
                d["curves"]["z_detect"] = j.get("z")
                d["curves"]["rim_trains"] = j.get("rim")
                if j.get("junctions") is not None:
                    d["detection"] = detection(j["junctions"], d["true_junctions"], LIM["tol"])
        by[(cond, arm)] = d
        out["rows"].append(d)
    v = out["verdicts"]
    c0 = by.get(("C0", "Bj"))
    if c0:
        v["G0"] = dict(dT1=c0["dT1"], dT2=c0["dT2"], frac_w1=c0.get("frac_w1"), n_states=c0.get("n_states"),
                       junctions=c0.get("junctions_found"),
                       passed=bool(c0["dT1"] >= LIM["dpsnr"] and c0["dT2"] >= LIM["dpsnr"]
                                   and (c0.get("frac_w1") or 0) >= LIM["w1"] and c0.get("n_states") == 1
                                   and not c0.get("junctions_found")))
    ob = by.get(("Tc", "Ob"))
    if ob and ob.get("recovered") and ob["recovered"].get("value") is not None:
        x = ob["recovered"]["value"]
        v["P1"] = dict(recovered=x, reading="learned" if x >= LIM["p1_hi"] else ("not learned" if x < LIM["p1_lo"]
                                                                                  else "partial"))
    for cond in ("DTc", "DTa"):
        bj = by.get((cond, "Bj"))
        if bj and bj.get("detection"):
            v[f"P2_{cond}"] = bj["detection"]
    bj, op = by.get(("DTc", "Bj")), by.get(("DTc", "Op"))
    if bj and bj.get("recovered") and bj["recovered"].get("value") is not None:
        x = bj["recovered"]["value"]
        up = op["recovered"]["value"] if op and op.get("recovered") and op["recovered"].get("value") else None
        v["P3_DTc"] = dict(recovered=x, upper_Op=up, share_of_upper=None if not up else x / up,
                           passed=bool(x >= LIM["p3_recover"]))
    bj, ow = by.get(("DTa", "Bj")), by.get(("DTa", "Ow"))
    if bj and bj.get("minus_B0_dB") is not None:
        x = bj["recovered"]["value"] if bj.get("recovered") else None
        up = ow["recovered"]["value"] if ow and ow.get("recovered") and ow["recovered"].get("value") else None
        v["P3_DTa"] = dict(minus_B0_dB=bj["minus_B0_dB"], recovered=x, upper_Ow=up,
                           share_of_upper=None if (not up or x is None) else x / up,
                           passed=bool(bj["minus_B0_dB"] >= LIM["p3_gain_db"]))
    bad = ev.clock_keys(out)
    assert not bad, f"clock keys: {bad}"
    dst = r2common.ROOT4 / "eval" / "rjudge_b.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1) + "\n")
    art = os.environ.get("MCGS_ARTIFACT_DIR")
    if art:
        (Path(art) / dst.name).write_text(dst.read_text())
    for d in out["rows"]:
        rec = d.get("recovered") or {}
        print(f"{d['exp']}: T1 {d['T1']:.3f}  T2 eval {d['T2_eval']:.3f} (all lines {d['T2_all']:.3f})"
              + (f"  recovered {rec['value']:.3f}" if rec.get("value") is not None else "")
              + (f"  minus B0 {d['minus_B0_dB']:+.3f}" if d.get("minus_B0_dB") is not None else "")
              + (f"  dT1 {d['dT1']:+.3f} dT2 {d['dT2']:+.3f}" if "dT1" in d else "")
              + (f"  w=1 {d['frac_w1']:.3f} down {d['down']}" if "frac_w1" in d else "")
              + (f"  states {d['n_states']} boundaries {d['boundaries']}" if "n_states" in d else "")
              + (f"  junctions {d['junctions_found']} excursion {d['excursion']}" if "junctions_found" in d else "")
              + f"  truth junctions {d['true_junctions']}", flush=True)
    for k, x in v.items():
        print(f"{k}: {json.dumps(x)}", flush=True)
    print(f"missing: {out['missing']}; wrote {dst.name}", flush=True)


if __name__ == "__main__":
    main()
