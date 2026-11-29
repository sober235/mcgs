#!/usr/bin/env python3
"""Summary of the third version's gate and formal matrix (amax, CPU; reads only): the table of all runs, the recovered
shares, the echo-train weights against the truth, the lesion numbers and criteria N1-N5 of the plan (section 6).

    nsummary.py            writes <root>/eval/summary.json (and a copy into the job's artifact folder)

A criterion whose input is missing is undecided (pass = null), never met. No clock value is read or written.
"""
import json
import os
from pathlib import Path

import numpy as np

from ncommon import DATA3, MATRIX3, ROOT3, THRESH3

import neval  # noqa: E402
import mevaluate as ev  # noqa: E402  (second version, on this study's root)
from mcommon import exp_name  # noqa: E402

log = lambda *a: print(*a, flush=True)
ORDER = "il"
ROWS = [*MATRIX3["gate"], *MATRIX3["formal"]]
UNITS = dict(T1="head PSNR of T1W (dB), the frozen scorer", T2="head PSNR of T2W (dB): with weights or states, only the "
             "kept lines of the reference state are inserted; otherwise the scorer's image (= T2_all)")


def _truth(cond):
    return json.loads((DATA3 / ORDER / cond / "motion_truth.json").read_text())


def recovered(tab):
    """{cond: {arm: dict(value, loss, dT1)}}; value is None when the loss of the unchanged model is below the minimum."""
    out = {}
    for (_, cond, arm), r in tab.items():
        b = tab.get((ORDER, cond, "B0"))
        if cond == "C0" or b is None or not b["done"] or not r["done"]:
            continue
        loss = neval.C0_B0["T2"] - b["T2"]
        out.setdefault(cond, {})[arm] = dict(value=(r["T2"] - b["T2"]) / loss if loss >= THRESH3["min_loss_db"] else None,
                                             loss=loss, dT1=r["T1"] - b["T1"], dT2=r["T2"] - b["T2"])
    return out


def weights_report(tab):
    """Echo-train weights and states against the truth (second version's weight_detection), per run with weights.
    The truth's "contaminated" is the rigid convention: mean brain displacement above the threshold of the simulator
    (0.2 mm) relative to the reference train. On Ncs (half amplitude) no train reaches it, so every train counts as
    clean there (reported only)."""
    out = {}
    for (_, cond, arm), r in tab.items():
        if not r["done"] or not ev.weighted(arm):
            continue
        mm = ev._load_mm(r["exp"])
        t = _truth(cond)
        d = ev.weight_detection(mm, t)
        amp = np.asarray(t.get("soft_amp") or [0.0] * len(mm["m2"]["w"]))
        w = np.asarray(mm["m2"]["w"], dtype=np.float64)
        d.update(n_trains=int(w.size), n_deformed=int((np.abs(amp - amp[t.get("ref_train", 0)]) > 1e-9).sum()),
                 n_weight_below_half=int((w < 0.5).sum()),
                 n_in_other_state=int((np.asarray(mm["m3"]["state_of_train"]) != 0).sum()) if mm.get("m3") else 0)
        out[f"{cond}:{arm}"] = d
    return out


def lesions(t2="eval"):
    return ev.lesion_report(ORDER, "NcL", "Nc", arms=("B0", "N4"), t2=t2)


def _n4_lesions(les):
    b0, b = (les or {}).get("B0"), (les or {}).get("N4")
    if not b0 or not b:
        return None, []
    ref = {x["label"]: x["contrast_recovery"] for x in b0}
    per = [dict(label=x["label"], contrast=x["contrast"], n4=x["contrast_recovery"], b0=ref.get(x["label"]),
                crosstalk=x.get("crosstalk"), crosstalk_tol=x.get("crosstalk_tol"))
           for x in b if x["contrast_recovery"] is not None and ref.get(x["label"]) is not None]
    return min((p["n4"] - p["b0"] for p in per), default=None), per


def criteria(s):
    T, tab, rec = THRESH3, s["_tab"], s["recovered"]
    item, alln = ev._item, ev._all
    g = tab.get((ORDER, "C0", "N4"))
    gd = g is not None and g["done"]
    n1 = dict(dT1=item(g["T1"] - neval.C0_B0["T1"] if gd else None, T["n1_psnr"], ">="),
              dT2=item(g["T2"] - neval.C0_B0["T2"] if gd else None, T["n1_psnr"], ">="),
              n_states=item(g.get("n_states") if gd else None, 1, "=="))
    n1["pass"] = alln(v["pass"] for v in n1.values())

    n2 = {}
    for cond in ("Na", "Nc"):
        r = (rec.get(cond) or {}).get("N4")
        if r is None:
            n2[cond] = item(None, T["n2_recover"], ">=")
        elif r["value"] is None:                      # loss below the minimum: not judged (plan section 6)
            n2[cond] = dict(value=None, threshold=T["n2_recover"], sense=">=", loss=r["loss"], judged=False, **{"pass": None})
        else:
            n2[cond] = item(r["value"], T["n2_recover"], ">=", loss=r["loss"], judged=True)
    n2["pass"] = alln(v["pass"] for v in n2.values() if v.get("judged", True))      # a condition not judged is left out

    r = tab.get((ORDER, "Nc", "N4"))
    st = (r or {}).get("states") or {}
    full = max((v["full"][0] for v in st.values()), default=None)
    size = max((v["nothing"][0] for v in st.values()), default=None)
    n3 = dict(field_mm=item(full, T["n3_field_mm"], "<="),
              field_rel=item(None if full is None or not size else full / size, T["n3_field_rel"], "<=", truth_mean_mm=size))
    n3["pass"] = alln(v["pass"] for v in n3.values())

    worst, per = _n4_lesions(s["lesions"])
    n4 = dict(recovery_vs_B0=item(worst, -T["n4_recovery_drop"], ">=", per_lesion=per))
    n4["pass"] = alln(v["pass"] for v in n4.values())
    alt = {k: _n4_lesions(v) for k, v in s["lesions_alt"].items()}
    n4["report_only"] = {k: dict(value=v[0], per_lesion=v[1]) for k, v in alt.items()}

    n5 = {cond: item((rec.get(cond) or {}).get("N4", {}).get("dT1"), T["n5_dT1"], ">=") for cond in ("Na", "Nc", "Ncs", "NcL")}
    n5["pass"] = alln(v["pass"] for v in n5.values())
    return dict(N1=n1, N2=n2, N3=n3, N4=n4, N5=n5)


def main():
    tab = {(ORDER, cond, arm): neval.one(ORDER, cond, arm) for _, cond, arm in ROWS}
    s = dict(no_motion=neval.C0_B0, units=UNITS, thresholds=THRESH3, settings=json.loads(
        (Path(__file__).resolve().parent / "settings_frozen.json").read_text()), _tab=tab)
    s["recovered"] = recovered(tab)
    s["weights"] = weights_report(tab)
    s["lesions"] = lesions("eval")
    s["lesions_alt"] = {k: lesions(k) for k in ("all", "raw")}
    s["criteria"] = criteria(s)
    del s["_tab"]
    s["table"] = [dict(order=o, cond=c, arm=a, **r) for (o, c, a), r in tab.items()]
    s["n_done"], s["n_rows"] = sum(1 for r in tab.values() if r["done"]), len(tab)
    assert not ev.clock_keys(s), ev.clock_keys(s)

    for (o, c, a), r in tab.items():
        if not r["done"]:
            log(f"{c}/{a}: not finished")
            continue
        x = (s["recovered"].get(c) or {}).get(a)
        log(f"{c}/{a}: T1 {r['T1']:.3f}, T2 {r['T2']:.3f}"
            + (f", recovered {x['value']:.3f}" if x and x["value"] is not None else "")
            + (f", dT1 {x['dT1']:+.3f}" if x else "") + f"; down-weighted {r['n_down']}"
            + (f"; states {r['n_states']} {r['boundaries']} (truth {r['true_boundaries']})" if "n_states" in r else ""))
    for k, v in s["criteria"].items():
        log(f"{k}: pass = {v['pass']}  " + json.dumps({a: (b.get("value") if isinstance(b, dict) else b)
                                                       for a, b in v.items() if a not in ("pass", "report_only")}))
    out = ROOT3 / "eval" / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(s, indent=1))
    art = os.environ.get("MCGS_ARTIFACT_DIR")
    if art:
        (Path(art) / out.name).write_text(out.read_text())
    log(f"wrote {out.name}: {s['n_done']} / {s['n_rows']} runs")


if __name__ == "__main__":
    main()
