#!/usr/bin/env python3
"""Numbers of the rigid rows of the real-order check (amax, CPU; reads only). Through gpu.py --cpu:

    @python autoresearch/motion_real_order_20261204/rjudge.py

The second version's evaluation (mevaluate) on this study's root: per rl row T1, T2 (the scorer's all-lines image and
the evaluation image: an arm with weights is scored on the image with only the kept lines inserted), the recovered
share of the T2 loss against B0 on the same condition, with the level without motion = the second version's
il:C0:B0 row (its ledger line, read from the second version's root; B0 has no weights, so its evaluation score is the
ledger's), the weights and the states found. Written to <root4>/eval/rjudge_r2.json (and the artifact folder).
The non-rigid rows are evaluated by the third version's neval (r3.py neval ... --name rjudge_r3). No clock value is
read, printed or written (asserted).
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2common  # noqa: E402  (first: points the second version at this study's root, adds order rl)

import mevaluate as ev  # noqa: E402

ROWS = list(r2common.MATRIX_R2)
REF_EXP = ev.exp_name("af12", "il", "C0", "B0")


def main():
    ledger = [r for r in ev.load_ledger() if r.get("tag", "") == "" and (r["order"], r["cond"], r["arm"]) in ROWS]
    ref = [r for r in ev.load_ledger(r2common.V2_ROOT / "ledger.jsonl") if r["exp"] == REF_EXP]
    assert ref, f"{REF_EXP} missing in the second version's ledger"
    ev.fill_scores(ledger)
    tab = ev.table(ledger + ref[-1:])
    out = dict(no_motion=dict(exp=REF_EXP, T1=ev.val(tab, "il", "C0", "B0", c="T1"), T2=ev.val(tab, "il", "C0", "B0")),
               rows=[], missing=[])
    for order, cond, arm in ROWS:
        r = next((x for x in tab if (x["order"], x["cond"], x["arm"]) == (order, cond, arm)), None)
        if r is None:
            out["missing"].append(ev.exp_name("af12", order, cond, arm))
            continue
        d = dict(exp=r["exp"], cond=cond, arm=arm, T1=r["T1"]["head_psnr"], T2_all=r["T2"]["head_psnr"],
                 T2_raw=r["T2"].get("head_psnr_raw"), T2_eval=r["T2"]["head_psnr_eval"])
        if cond != "C0":
            d["recovered"] = ev.recovered(tab, order, cond, arm)
            b0 = ev.val(tab, order, cond, "B0")
            d["minus_B0_dB"] = None if b0 is None else d["T2_eval"] - b0
        else:
            d["dT1_vs_no_motion"] = d["T1"] - out["no_motion"]["T1"]
            d["dT2_vs_no_motion"] = d["T2_eval"] - out["no_motion"]["T2"]
        mm = ev._load_mm(r["exp"])
        if mm is not None:
            truth = ev._truth(order, cond)
            if mm.get("m2"):
                d["weights"] = ev.weight_detection(mm, truth)
                d["per_train"] = dict(w=mm["m2"].get("w"), z=mm["m2"].get("z"),
                                      contaminated=truth.get("contaminated"),
                                      brain_disp_mm=truth.get("train_brain_disp_mm"))
            if mm.get("m3"):
                d["n_states"] = int(mm["m3"].get("n", 1))
                d["boundaries"] = mm["m3"].get("boundaries")
                d["detected_at"] = mm["m3"].get("detected_at")
                d["true_contaminated_trains"] = [i for i, c in enumerate(truth.get("contaminated", [])) if c]
        out["rows"].append(d)
    bad = ev.clock_keys(out)
    assert not bad, f"clock keys: {bad}"
    dst = r2common.ROOT4 / "eval" / "rjudge_r2.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1) + "\n")
    art = os.environ.get("MCGS_ARTIFACT_DIR")
    if art:
        (Path(art) / dst.name).write_text(dst.read_text())
    for d in out["rows"]:
        rec = d.get("recovered") or {}
        w = d.get("weights") or {}
        print(f"{d['exp']}: T1 {d['T1']:.3f}  T2 eval {d['T2_eval']:.3f} (all lines {d['T2_all']:.3f})"
              + (f"  recovered {rec['value']:.3f} (loss {rec['loss']:.3f})" if rec.get("value") is not None else "")
              + (f"  minus B0 {d['minus_B0_dB']:+.3f}" if d.get("minus_B0_dB") is not None else "")
              + (f"  dT1 {d['dT1_vs_no_motion']:+.3f} dT2 {d['dT2_vs_no_motion']:+.3f}" if "dT1_vs_no_motion" in d else "")
              + (f"  w=1 share {w.get('frac_w1')} recall {w.get('recall')} false {w.get('false_rate')}" if w else "")
              + (f"  states {d['n_states']} boundaries {d['boundaries']}" if "n_states" in d else ""), flush=True)
    print(f"missing: {out['missing']}; wrote {dst.name}", flush=True)


if __name__ == "__main__":
    main()
