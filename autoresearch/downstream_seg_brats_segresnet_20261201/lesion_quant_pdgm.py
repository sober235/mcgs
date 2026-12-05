#!/usr/bin/env python3
"""lesion_quant_pdgm.py -- model-free lesion quantification in the expert-labelled regions, PDGM AF16 line.

Method 2 of README.md (pre-registered before any arm was read). No segmentation model: fixed regions from the expert
label and the truth's tumour-free white matter, the same computation on the truth and on every arm, so the reference
is the truth's own value. Same idea as ce_retro_cssense_af16/LESION_PRESERVATION.md on the UIH line, but here the
regions come from the UCSF-PDGM expert label instead of a by-eye ROI, and the truth is a real clinical image.

REGIONS (truth only): ET = label 4, NCR = label 1, TC = 1|4, WM = gt.npz 'wm' (tumour-free white matter as defined
by scripts/retro_sim.py), R = WT (1|2|4) dilated 3 times (6-neighbourhood) inside the truth's non-zero support.
NORMALISATION: every magnitude volume is divided by its own median over WM (white-matter units; the truth is already 1).
E = post - pre (enhancement, white-matter units).

PRIMARY   nrmse_E_tc   ||E_arm - E_truth|| / ||E_truth|| over TC, %   (lower = closer to the truth)
SECONDARY (relative errors vs the truth's own value, %)
  enh_bias_et          mean E over ET
  leak_pre_et          (mean pre_arm[ET] - mean pre_truth[ET]) / mean E_truth[ET]: enhancement showing up in the plain scan
  c_et_post, cnr_et_post                 contrast / CNR of ET against WM on the enhanced scan
  c_ncr_pre, c_ncr_post, cnr_ncr_pre, cnr_ncr_post   contrast / CNR of the necrotic core against WM
  vol_enh, dice_enh    enhancing volume = voxels of R with E > tau; tau fixed ONCE on the truth (pooled over cases,
                       grid 0.05..1.50 step 0.05, highest pooled Dice against the expert ET label); relative volume
                       error and Dice against the truth's own mask
  contrast = (mean_lesion - mean_WM) / mean_WM for ET, (mean_WM - mean_NCR) / mean_WM for NCR; CNR uses std_WM.
REFERENCE ROWS: the truth degraded as in the gate (blur sigma 1, 2 voxels; complex noise sigma 0.1, default_rng(0)),
  to show how far each metric moves for a known degradation. They are not arms and are not ranked.

  $PY -s lesion_quant_pdgm.py
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from brats_seg_pdgm import DEGRADE, LABEL, ORDER, REAL_CASES, T, corr, degrade, dice, load_arm

TAUS = [round(0.05 * i, 2) for i in range(1, 31)]
DILATE = 3
REL_KEYS = ["c_et_post", "cnr_et_post", "c_ncr_pre", "c_ncr_post", "cnr_ncr_pre", "cnr_ncr_post"]


def to_wm(v, wm):
    return (v / np.median(v[wm])).astype(np.float32)


def region_stats(pre, post, R):
    E = post - pre
    wpre, wpost = pre[R["wm"]], post[R["wm"]]
    s = dict(mean_E_et=float(E[R["et"]].mean()), mean_pre_et=float(pre[R["et"]].mean()),
             c_et_post=float((post[R["et"]].mean() - wpost.mean()) / wpost.mean()),
             cnr_et_post=float((post[R["et"]].mean() - wpost.mean()) / wpost.std()))
    for name, v, w in (("pre", pre, wpre), ("post", post, wpost)):
        s[f"c_ncr_{name}"] = float((w.mean() - v[R["ncr"]].mean()) / w.mean())
        s[f"cnr_ncr_{name}"] = float((w.mean() - v[R["ncr"]].mean()) / w.std())
    return s, E


def rel(a, t):
    return 100.0 * (a - t) / t if t else float("nan")


def compare(pre, post, ref, tau):
    """all metrics of one image pair against the truth record `ref`"""
    R = ref["R"]
    s, E = region_stats(pre, post, R)
    st, Et = ref["stats"], ref["E"]
    tc = R["tc"]
    m = (E > tau) & R["roi"]
    out = dict(nrmse_E_tc=float(100.0 * np.linalg.norm(E[tc] - Et[tc]) / np.linalg.norm(Et[tc])),
               enh_bias_et=rel(s["mean_E_et"], st["mean_E_et"]),
               leak_pre_et=float(100.0 * (s["mean_pre_et"] - st["mean_pre_et"]) / st["mean_E_et"]),
               vol_enh=rel(float(m.sum()), float(ref["mask"].sum())), dice_enh=dice(m, ref["mask"]))
    for k in REL_KEYS:
        out[k] = rel(s[k], st[k])
    out["raw"] = s
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default=",".join(REAL_CASES))
    ap.add_argument("--arms", default=",".join(ORDER))
    ap.add_argument("--tag", default="", help="suffix of the log, so a later round never overwrites an earlier one")
    ap.add_argument("--ref_arm", default="gs_joint", help="the arm the per-case 'closer' counts are taken for")
    a = ap.parse_args()
    cases, arms = a.cases.split(","), a.arms.split(",")

    # ---- truth only: regions, truth values, tau ----
    refs = {}
    for case in cases:
        g = np.load(T / "sim" / case / "gt.npz")
        tum, wm = g["tumor"], g["wm"].astype(bool)
        support = (np.abs(g["pre"]) > 0) | (np.abs(g["post"]) > 0)
        R = dict(et=tum == 4, ncr=tum == 1, tc=np.isin(tum, (1, 4)), wm=wm,
                 roi=ndi.binary_dilation(np.isin(tum, (1, 2, 4)), iterations=DILATE) & support)
        pre, post = to_wm(np.abs(g["pre"]), wm), to_wm(np.abs(g["post"]), wm)
        st, E = region_stats(pre, post, R)
        refs[case] = dict(R=R, pre=pre, post=post, stats=st, E=E, support=support,
                          cpre=g["pre"], cpost=g["post"],
                          vox=dict(et=int(R["et"].sum()), ncr=int(R["ncr"].sum()), tc=int(R["tc"].sum()),
                                   wm=int(wm.sum()), roi=int(R["roi"].sum())))
    pooled = []
    for tau in TAUS:
        inter = tot = 0
        for case in cases:
            m = (refs[case]["E"] > tau) & refs[case]["R"]["roi"]
            et = refs[case]["R"]["et"]
            inter += int((m & et).sum())
            tot += int(m.sum()) + int(et.sum())
        pooled.append(2 * inter / tot if tot else 0.0)
    tau = TAUS[int(np.argmax(pooled))]
    for case in cases:
        refs[case]["mask"] = (refs[case]["E"] > tau) & refs[case]["R"]["roi"]
    print(f"tau = {tau} (pooled Dice of the truth's enhancing mask vs expert ET {max(pooled):.3f})")
    for case in cases:
        r = refs[case]
        print(f"  {case}: truth {json.dumps({k: round(v, 3) for k, v in r['stats'].items()})}  "
              f"regions {r['vox']}  enh mask {int(r['mask'].sum())} vox, Dice vs ET {dice(r['mask'], r['R']['et']):.3f}",
              flush=True)

    # ---- reference rows: degraded truth ----
    rows = []
    rng = np.random.default_rng(0)
    for case in cases:
        r = refs[case]
        for dname, kind, val in DEGRADE:
            dpre = degrade(np.abs(r["cpre"]).astype(np.float32), r["cpre"], kind, val, rng) * r["support"]
            dpost = degrade(np.abs(r["cpost"]).astype(np.float32), r["cpost"], kind, val, rng) * r["support"]
            m = compare(to_wm(dpre, r["R"]["wm"]), to_wm(dpost, r["R"]["wm"]), r, tau)
            rows.append(dict(case=case, arm=dname, label=dname, reference=True, **m))

    # ---- arms ----
    for case in cases:
        r = refs[case]
        print(f"\n{case}")
        for arm in arms:
            vpre, ppre = load_arm(arm, case, "pre")
            vpost, ppost = load_arm(arm, case, "post")
            if vpre is None or vpost is None:
                print(f"  {LABEL.get(arm, arm):>12}  missing: {ppre if vpre is None else ppost}")
                continue
            cp, cq = corr(vpre, r["pre"], r["support"]), corr(vpost, r["post"], r["support"])
            m = compare(to_wm(vpre, r["R"]["wm"]), to_wm(vpost, r["R"]["wm"]), r, tau)
            rows.append(dict(case=case, arm=arm, label=LABEL.get(arm, arm), reference=False, corr_pre=cp,
                             corr_post=cq, **m))
            print(f"  {LABEL.get(arm, arm):>12}  corr {cp:.3f}/{cq:.3f}  nrmse_E_tc {m['nrmse_E_tc']:6.2f}%  "
                  f"enh_bias {m['enh_bias_et']:+6.2f}%  leak {m['leak_pre_et']:+6.2f}%  "
                  f"vol_enh {m['vol_enh']:+6.1f}%  dice_enh {m['dice_enh']:.3f}", flush=True)

    # ---- summary: mean over cases; MC-GS vs each arm, cases where MC-GS is closer on the primary ----
    def per(arm, key):
        return [x[key] for x in rows if x["arm"] == arm]

    summary = []
    for arm in [d[0] for d in DEGRADE] + arms:
        if not per(arm, "nrmse_E_tc"):
            continue
        s = dict(arm=arm, label=LABEL.get(arm, arm), n=len(per(arm, "nrmse_E_tc")),
                 nrmse_E_tc=float(np.mean(per(arm, "nrmse_E_tc"))))
        for k in ["enh_bias_et", "leak_pre_et", "vol_enh", "dice_enh"] + REL_KEYS:
            s[k] = float(np.mean(per(arm, k)))
        if arm in arms and arm != a.ref_arm and per(a.ref_arm, "nrmse_E_tc"):
            mc = {x["case"]: x["nrmse_E_tc"] for x in rows if x["arm"] == a.ref_arm}
            s["cases_mcgs_closer"] = sum(int(mc[x["case"]] < x["nrmse_E_tc"]) for x in rows
                                         if x["arm"] == arm and x["case"] in mc)
        summary.append(s)
    print("\nmean over cases (primary nrmse_E_tc, %; then mean signed relative errors, %)")
    print(f"{'arm':>12} {'nrmse_E_tc':>10} {'enh_bias':>9} {'leak_pre':>9} {'vol_enh':>8} {'dice_enh':>8} "
          f"{'c_et_post':>9} {'c_ncr_post':>10}  {a.ref_arm} closer")
    for s in sorted(summary, key=lambda s: s["nrmse_E_tc"]):
        print(f"{s['label']:>12} {s['nrmse_E_tc']:10.2f} {s['enh_bias_et']:+9.2f} {s['leak_pre_et']:+9.2f} "
              f"{s['vol_enh']:+8.1f} {s['dice_enh']:8.3f} {s['c_et_post']:+9.2f} {s['c_ncr_post']:+10.2f}  "
              f"{s.get('cases_mcgs_closer', '')}")

    out = dict(mode="lesion_quant", ref_arm=a.ref_arm, cases=cases, tau=tau, tau_grid=TAUS, tau_pooled_dice=pooled, dilate=DILATE,
               normalisation="each volume / its own median over the truth's tumour-free white matter",
               truth={c: dict(stats=refs[c]["stats"], regions=refs[c]["vox"],
                              enh_mask_vox=int(refs[c]["mask"].sum())) for c in cases},
               summary=summary, rows=rows)
    p = T / "logs" / f"lesion_quant_pdgm{'_' + a.tag if a.tag else ''}.json"
    json.dump(out, open(p, "w"), indent=1)
    art = os.environ.get("MCGS_ARTIFACT_DIR")
    if art:
        shutil.copy(p, Path(art) / p.name)
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
