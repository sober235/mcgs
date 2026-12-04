#!/usr/bin/env python3
"""Why the zero-motion gate Q0 failed (amax, CPU; reads only). Through gpu.py --cpu:

    @python autoresearch/motion_real_order_20261204/rim_check.py

rl:C0:B123 down-weighted three echo trains without any motion. For every finished row of this study (order rl) and
the second version's rows of the same conditions under the kz-linear and interleaved orders, this collects the
second version's per-train statistic (rho, z) at its first computation (iteration 600, before any weight changes)
and at the end, and the weights; and for the three orders the geometry of every echo train: number of lines and
mean normalised k-space radius (the radius M2's shells use: 0 at the centre, 1 at the rim of the ky-kz grid).
Written to <root4>/eval/rim_check.json (and the artifact folder). No clock value is read, printed or written.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2common  # noqa: E402  (first)

import mcommon as c2  # noqa: E402  (rebound to this study's root by r2common)
import mevaluate as ev  # noqa: E402

V2_RES = r2common.V2_ROOT / "trainer" / "results_arc"
V2_DATA = r2common.V2_ROOT / "data"
ROWS = {"rl": [("C0", "B123"), ("Ta", "B0"), ("Ta", "B123"), ("Tc", "B0"), ("Tc", "Op"), ("Tc", "B123"),
               ("Nc", "B0"), ("Nc", "N4")],
        "kz": [("C0", "B123"), ("Ta", "B0"), ("Ta", "B123"), ("Tc", "B0"), ("Tc", "Op"), ("Tc", "B123")],
        "il": [("C0", "B123"), ("Ta", "B0"), ("Ta", "B123"), ("Tc", "B0"), ("Tc", "B123")]}


def lst(a, nd=4):
    return [None if not np.isfinite(v) else round(float(v), nd) for v in np.asarray(a, dtype=np.float64)]


def geometry(sched_path):
    with np.load(sched_path) as s:
        train_of, n = s["train_of"], int(s["n_trains"])
    n1, n2 = train_of.shape
    ky, kz = np.meshgrid(np.arange(n1) - n1 // 2, np.arange(n2) - n2 // 2, indexing="ij")
    r = np.sqrt((ky / (n1 / 2.0)) ** 2 + (kz / (n2 / 2.0)) ** 2)
    ok = train_of >= 0
    cnt = np.bincount(train_of[ok], minlength=n)
    rmean = np.bincount(train_of[ok], weights=r[ok], minlength=n) / np.maximum(cnt, 1)
    kzs = [(int(kz[train_of == t].min()), int(kz[train_of == t].max())) for t in range(n)]
    kys = [(int(ky[train_of == t].min()), int(ky[train_of == t].max())) for t in range(n)]
    return dict(n_trains=n, n_lines=cnt.tolist(), r_mean=lst(rmean), kz_range=kzs, ky_range=kys,
                shape=[int(n1), int(n2)])


def main():
    out = dict(rows=[], geometry={})
    for order in ("rl", "kz", "il"):
        res = c2.RES2 if order == "rl" else V2_RES
        data = c2.DATA2 if order == "rl" else V2_DATA
        out["geometry"][order] = geometry(data / order / "Tc" / "schedule.npz")
        for cond, arm in ROWS[order]:
            exp = f"mm_af12_{order}_{cond}_{arm}"          # the second version's exp_name (seed 42, no tag)
            p = res / f"{exp}_mm.json"
            if not p.exists():
                out["rows"].append(dict(exp=exp, done=False))
                continue
            mm = json.loads(p.read_text())
            m2 = mm["m2"]
            h = m2["history"]
            first = next(x for x in h if x["it"] == 600)
            truth = json.loads((data / order / cond / "motion_truth.json").read_text())
            out["rows"].append(dict(
                exp=exp, done=True, order=order, cond=cond, arm=arm, m2_mode=m2["mode"],
                z_first=lst(first["z"]), z_final=lst(m2["z"]), rho_final=lst(m2["rho"]), w=lst(m2["w"]),
                n_down_history=[[int(x["it"]), int(x["n_down"])] for x in h],
                contaminated=[bool(c) for c in truth.get("contaminated", [])],
                m3_boundaries=(mm.get("m3") or {}).get("boundaries")))
    bad = ev.clock_keys(out)
    assert not bad, f"clock keys: {bad}"
    dst = r2common.ROOT4 / "eval" / "rim_check.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out) + "\n")
    art = os.environ.get("MCGS_ARTIFACT_DIR")
    if art:
        (Path(art) / dst.name).write_text(dst.read_text())
    for order, g in out["geometry"].items():
        r = np.asarray([np.nan if v is None else v for v in g["r_mean"]])
        edge = [0, 1, 2, g["n_trains"] - 3, g["n_trains"] - 2, g["n_trains"] - 1]
        print(f"{order}: {g['n_trains']} trains; lines per train {min(g['n_lines'])}..{max(g['n_lines'])}; "
              f"mean radius of the first/last three {np.round(r[edge], 3).tolist()}; trains with mean radius >= 0.95: "
              f"{np.flatnonzero(r >= 0.95).tolist()}", flush=True)
    for d in out["rows"]:
        if not d["done"]:
            print(f"{d['exp']}: not found", flush=True)
            continue
        zf, z1 = np.asarray(d["z_first"], dtype=float), np.asarray(d["z_final"], dtype=float)
        n = zf.size
        edge = [0, 1, 2, n - 3, n - 2, n - 1]
        w = np.asarray([1.0 if v is None else v for v in d["w"]])
        print(f"{d['exp']}: z at iteration 600 (edges) {np.round(zf[edge], 1).tolist()}, at the end "
              f"{np.round(z1[edge], 1).tolist()}; down-weighted at the end {np.flatnonzero(w < 1).tolist()}", flush=True)
    print(f"wrote {dst.name}", flush=True)


if __name__ == "__main__":
    main()
