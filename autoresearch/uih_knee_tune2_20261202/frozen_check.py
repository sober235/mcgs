#!/usr/bin/env python3
"""frozen_check.py -- (CPU) the frozen check of knee tuning loop 2 (program.md, "Frozen check").

Frozen recipe: knee recipe + lambda_geo 0, lambda_edge 0.0005, lambda_dtv 0.01, dTV floor 0 (tag k2fz_frozen).

Held-out subjects S07 / S14 / S15 (seed 42): the frozen MC-GS volume is scored with collect_gen.py's own function
and reference (head PSNR, SSIM, NMSE), and compared with
  - the 9 comparison methods of the user's list (2026-12-03): CG-SENSE, CS-SENSE, Joint CS-SENSE, SPIRiT (L1-SPIRiT),
    ZS-SSDU, 3D-DIP, 3D-INR, MC-INR (comparator files of the generalisation study) and GS-single;
    Zero-filled is shown, not counted;
  - GS-single = the best of every GS-single run of the subject: the generalisation runs (gen_geo00875 T1, gen_geo0
    T2, scored from their volumes) and the loop-1 runs x1s_geo00875 / x1s_geo0 (trainer score files; they have no
    volumes, so they enter PSNR and SSIM only).
S06 seed 7 (no volumes): trainer score files, frozen MC-GS against the best of the seed-7 GS-single runs (v7s_*).
Nothing is written outside MCGS_ARTIFACT_DIR. No clock value is read or written.

Part 2 (2026-12-04): --tag / --trainer_dir name another frozen MC-GS run (e.g. the patched copy trainer_k2t1). The
comparators and the reference stay those of the verified trainer copy; the k2fz_frozen MC-GS is then also scored as
"MC-GS (k2fz)" for the side-by-side difference (it does not enter the cell count). Output frozen_check_<tag>.json.
Without arguments the script does exactly what it did for frozen_check.json.
Part 3 (2026-12-04): --prev_tag / --prev_dir name the earlier frozen MC-GS run shown beside the new one (default: the
k2fz_frozen run of the verified trainer copy, as before).

  gpu.py run --cpu -- @python autoresearch/uih_knee_tune2_20261202/frozen_check.py
  gpu.py run --cpu -- @python autoresearch/uih_knee_tune2_20261202/frozen_check.py --tag k2t1fz_frozen --trainer_dir trainer_k2t1
  gpu.py run --cpu -- @python autoresearch/uih_knee_tune2_20261202/frozen_check.py --tag X_frozen --trainer_dir trainer_k2t1 \
      --prev_tag k2t1fz_frozen --prev_dir trainer_k2t1
"""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("cg", HERE.parent / "uih_knee_generalize_20261130/collect_gen.py")
cg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cg)
RES, OUT = cg.RES, cg.OUT
ART = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
TAG0 = "k2fz_frozen"
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default=TAG0)
ap.add_argument("--trainer_dir", default="trainer")
ap.add_argument("--prev_tag", default=TAG0, help="earlier frozen MC-GS run listed beside the new one (not counted)")
ap.add_argument("--prev_dir", default="trainer")
ap.add_argument("--seed7_tag", default=None, help="tag of the S06 seed-7 run if it differs from --tag (a re-run under "
                                                  "another name after a failed first attempt; same settings)")
A = ap.parse_args()
TAG = A.tag
PREV = "MC-GS (k2fz)" if A.prev_tag == TAG0 else f"MC-GS ({A.prev_tag.replace('_frozen', '')})"
PRES = OUT / A.prev_dir / "results_arc"
MRES = OUT / A.trainer_dir / "results_arc"             # where the frozen MC-GS run named by --tag lives
OTHERS = ["CG-SENSE", "CS-SENSE", "Joint CS-SENSE", "SPIRiT", "ZS-SSDU", "3D-DIP", "3D-INR", "MC-INR"]
KEYS = (("head_psnr", False), ("head_ssim", False), ("head_nmse", True))
log = lambda *a: print(*a, flush=True)


def tscore(name, blk, res=RES):
    p = res / f"{name}_score.json"
    if not p.exists():
        return None
    t = json.load(open(p))
    return t.get(blk)


def held(si):
    pz = MRES / f"knee_s{si:02d}_{TAG}_full_volumes.npz"
    pk = RES / f"knee_s{si:02d}_gen_keep_full_volumes.npz"
    zf, zk = np.load(pz), np.load(pk)
    z0 = np.load(PRES / f"knee_s{si:02d}_{A.prev_tag}_full_volumes.npz") if TAG != TAG0 else None
    rec = OUT / f"arms/topics/knee_s{si:02d}_af12/recon"
    out = {}
    for c, key, fl in (("T1", "T1", "T1"), ("T2", "FL", "FLAIR")):
        g = zk[f"gt{key}"].astype(np.float32)
        assert np.array_equal(zf[f"gt{key}"].astype(np.float32), g), f"S{si:02d} {c}: frozen run saw another reference"
        sc = float(np.percentile(g.astype(np.float64), 99.9))
        ref = (g.astype(np.float64) / sc).astype(np.float32)
        head = cg.head_mask(ref)
        d = {}
        for label, pat in cg.ARMS:
            hit = sorted(rec.glob(f"{pat}_{fl}_complex.npy"))
            assert len(hit) == 1, (si, c, label)
            d[label] = cg.cached(hit[0], None, lambda: cg.score(np.abs(np.load(hit[0])), ref, head))
        ps = RES / f"knee_s{si:02d}_gen_{'geo00875' if c == 'T1' else 'geo0'}_single_{c}_volumes.npz"
        gs = {"gen": cg.cached(ps, "rec", lambda: cg.score(np.load(ps)["rec"].astype(np.float64) / sc, ref, head))}
        for t in ("geo00875", "geo0"):
            s = tscore(f"knee_s{si:02d}_x1s_{t}_single_{c}", "plain")
            if s:
                gs[f"x1s_{t}"] = {"head_psnr": s["head_psnr"], "head_ssim": s["head_ssim"]}
        mc = cg.score(zf[f"rec{key}"].astype(np.float64) / sc, ref, head)
        ts = tscore(f"knee_s{si:02d}_{TAG}_full", "plain" if c == "T1" else "contrast", MRES)
        d["GS-single"] = {k: (min if low else max)(v[k] for v in gs.values() if k in v) for k, low in KEYS}
        d["GS-single"]["pool"] = sorted(gs)
        d["MC-GS (frozen)"] = mc
        d["MC-GS (frozen)"]["trainer_minus_this_psnr"] = round(ts["head_psnr"] - mc["head_psnr"], 4) if ts else None
        if z0 is not None:                                  # side by side only; not in the cell count
            assert np.array_equal(z0[f"gt{key}"].astype(np.float32), g), f"S{si:02d} {c}: the earlier run saw another reference"
            d[PREV] = cg.score(z0[f"rec{key}"].astype(np.float64) / sc, ref, head)
        out[c] = d
    return out


def main():
    R, cells, lost = {}, 0, []
    for si in (7, 14, 15):
        R[f"S{si:02d}"] = d = held(si)
        for c in ("T1", "T2"):
            for k, low in KEYS:
                cells += 1
                m = d[c]["MC-GS (frozen)"][k]
                riv = [n for n in OTHERS + ["GS-single"] if not ((m < d[c][n][k]) if low else (m > d[c][n][k]))]
                if riv:
                    lost.append(f"S{si:02d} {c} {k}: behind or level with {', '.join(riv)}")
    s6 = {}
    for c, blk in (("T1", "plain"), ("T2", "contrast")):
        mc = tscore(f"knee_s06_seed7_{A.seed7_tag or TAG}_full", blk, MRES)
        pool = {t: tscore(f"knee_s06_seed7_v7s_{t}_single_{c}", "plain") for t in ("geo00875", "geo0")}
        pool = {t: v for t, v in pool.items() if v}
        best = {k: max(v[k] for v in pool.values()) for k in ("head_psnr", "head_ssim")}
        best["nmse"] = min(v["nmse"] for v in pool.values())
        s6[c] = {"MC-GS": {k: mc[k] for k in ("head_psnr", "head_ssim", "nmse")}, "GS-single best": best,
                 "margin_psnr": round(mc["head_psnr"] - best["head_psnr"], 4),
                 "margin_ssim": round(mc["head_ssim"] - best["head_ssim"], 4),
                 "nmse_ahead": mc["nmse"] < best["nmse"]}
    res = {"tag": TAG, "trainer_dir": A.trainer_dir, **({} if A.prev_tag == TAG0 else {"prev_tag": A.prev_tag, "prev_dir": A.prev_dir}),
           **({"seed7_tag": A.seed7_tag} if A.seed7_tag else {}),
           "held_out": R, "cells": cells, "cells_first": cells - len(lost),
           "lost": lost, "S06_seed7": s6}
    (ART / ("frozen_check.json" if TAG == TAG0 else f"frozen_check_{TAG}.json")).write_text(json.dumps(res, indent=1))
    for s, d in R.items():
        for c in ("T1", "T2"):
            mc, gs = d[c]["MC-GS (frozen)"], d[c]["GS-single"]
            bo = max(OTHERS, key=lambda n: d[c][n]["head_psnr"])
            p0 = d[c].get(PREV)
            log(f"{s} {c}: MC-GS {mc['head_psnr']:.3f} / {mc['head_ssim']:.4f} / {mc['head_nmse']:.5f} | "
                f"GS-single best {gs['head_psnr']:.3f} / {gs['head_ssim']:.4f} / {gs['head_nmse']:.5f} | "
                f"best other {bo} {d[c][bo]['head_psnr']:.3f} | trainer-this {mc['trainer_minus_this_psnr']}"
                + (f" | minus {PREV[7:-1]} PSNR {mc['head_psnr'] - p0['head_psnr']:+.4f} SSIM "
                   f"{mc['head_ssim'] - p0['head_ssim']:+.4f}" if p0 else ""))
    log(f"held-out cells MC-GS first: {cells - len(lost)} / {cells}")
    log("\n".join(lost))
    log("S06 seed 7: " + json.dumps(s6))
    log("FROZEN_DONE")


if __name__ == "__main__":
    main()
