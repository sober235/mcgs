#!/usr/bin/env python3
"""next_batch.py -- runs on this Mac. Applies the loop's pre-registered keep rule (program.md) to a finished batch and
writes the next queue; used by chain.sh so the cards do not sit idle while no session is watching.

Keep rule against the base row (the current keeper's own measured run, seed 42): T1w head PSNR up by more than
0.010 dB, T2* head PSNR down by no more than 0.010 dB, neither head SSIM down by more than 0.0005. A run that did not
finish (rc != 0, no score) is not kept. The best kept candidate (largest T1w gain) is added to keeper.json.

  --stage 4      decide on batch 3. Kept -> new keeper, queue batch 4 (pre-registered priority list, 3 entries).
                 None kept -> three non-keepers in a row: the search stops; queue only the second seed of the keeper.
  --stage final  decide on batch 4 the same way; queue the second seed (seed 7) of the final keeper.
  --stage report compare the final keeper's seed-7 run with its seed-42 run.
Prints NEXT=..., BASE=..., BATCH=... lines for chain.sh. No server clock value is read.
"""
import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SSH = ["ssh", "-p", "2222", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=60", "alias"]
LEDGER = "/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_peds_af12_tune_20261130/experiments.jsonl"
# batch 4 candidates after the continuation / combination entries (none of these was ever varied on this exam)
PRIORITY = [
    ("f1_wfloor005", "--edge_tv_wfloor 0.05", "edge-TV weight floor 0.10 -> 0.05: edges keep less residual smoothing (never varied)"),
    ("p1_ptvT1_0005", "--set loss.lambda_ptv_plain=0.005", "T1w phase TV 0.01 -> 0.005 (only higher values were run in September)"),
    ("q1_kappaq090", "--edge_tv_kappa_q 0.90", "edge-TV kappa quantile 0.85 -> 0.90: fewer gradients count as edges (never varied)"),
    ("e1_tveps002", "--tv_eps 0.02", "Charbonnier eps 0.04 -> 0.02: closer to L1 TV (never varied)"),
    ("l1_densitylr003", "--set gaussian.density_lr=0.03", "density learning rate 0.015 -> 0.03 (never varied)"),
]
ap = argparse.ArgumentParser()
ap.add_argument("--stage", choices=["4", "final", "report"], required=True)
ap.add_argument("--base", required=True, help="name of the current keeper's run")
ap.add_argument("--batch", default="", help="comma-separated candidate names of the finished batch")
ap.add_argument("--queue", help="queue file to write")
ap.add_argument("--wait", action="store_true", help="poll the ledger until every batch name has a row")
ap.add_argument("--keeper", default=str(HERE / "keeper.json"), help="keeper file to write (a test passes another path)")
a = ap.parse_args()
names = [n for n in a.batch.split(",") if n]
out = lambda *x: print(*x, flush=True)


def ledger():
    for i in range(6):
        r = subprocess.run(SSH + [f"cat {LEDGER}"], capture_output=True, text=True)
        if r.returncode == 0:
            return [json.loads(l) for l in r.stdout.splitlines() if l.strip()]
        time.sleep(60)
    raise RuntimeError("ledger not readable")


def rows_of(R, n):
    return [r for r in R if r["name"] in (n, n + "r")]


R = ledger()
while a.wait and any(not rows_of(R, n) for n in names):
    time.sleep(300)
    R = ledger()


def get(n, seed=42):
    ok = [r for r in rows_of(R, n) if r.get("rc") == 0 and "primary" in r and r.get("seed", 42) == seed]
    return ok[-1] if ok else None


def vals(r):
    p = r["primary"]
    return (p["T1w"]["head_psnr"], p["T2s"]["head_psnr"], p["T1w"]["head_ssim"], p["T2s"]["head_ssim"],
            r["slices"]["T1w"]["sagittal"]["first"], r["slices"]["T1w"]["sagittal"]["n"])


def seed_run(name):
    return dict(name=f"z7_{name}", change="", hyp=f"second seed (7) of the final keeper {name}", extra=["--seed", "7"])


base = get(a.base)
assert base, f"no measured row for the base {a.base}"
b = vals(base)
out(f"base {a.base}: T1w {b[0]:.4f}  T2* {b[1]:.4f}  SSIM {b[2]:.4f} / {b[3]:.4f}  sagittal T1w first {b[4]}/{b[5]}")

if a.stage == "report":
    s = get(f"z7_{a.base}", seed=7)
    assert s, "no seed-7 row"
    v = vals(s)
    out(f"seed 7 of {a.base}: T1w {v[0]:.4f} ({v[0] - b[0]:+.4f})  T2* {v[1]:.4f} ({v[1] - b[1]:+.4f})  "
        f"SSIM {v[2]:.4f} / {v[3]:.4f}  sagittal T1w first {v[4]}/{v[5]}")
    out("NEXT=done")
    sys.exit(0)

kept, table = [], []
for n in names:
    r = get(n)
    if r is None:
        table.append(f"  {n:<20} did not finish -> not kept")
        continue
    v = vals(r)
    d = [v[i] - b[i] for i in range(4)]
    k = d[0] > 0.010 and d[1] > -0.010 and d[2] > -0.0005 and d[3] > -0.0005
    table.append(f"  {r['name']:<20} T1w {v[0]:.4f} ({d[0]:+.4f})  T2* {v[1]:.4f} ({d[1]:+.4f})  SSIM {d[2]:+.4f} / {d[3]:+.4f}"
                 f"  sagittal T1w first {v[4]}/{v[5]}  -> {'KEPT' if k else 'not kept'}")
    if k:
        kept.append((d[0], n, r))
out("\n".join(table))
kept.sort(key=lambda x: -x[0])

if not kept:
    out(f"DECISION: no candidate kept; the search stops by its rule. Final keeper = {a.base}; queue its second seed.")
    json.dump([seed_run(a.base)], open(a.queue, "w"), indent=1)
    out("NEXT=final_seed"); out(f"BASE={a.base}")
    sys.exit(0)

gain, best, row = kept[0]
args = row["keeper"] + row["change"]
json.dump(dict(args=args, note=f"best kept candidate of stage {a.stage} decision: {row['name']} (T1w {gain:+.4f} dB over {a.base}); "
               "written by next_batch.py"), open(a.keeper, "w"), indent=1)
out(f"DECISION: {row['name']} kept ({gain:+.4f} dB); keeper.json args = {args}")

if a.stage == "final":
    json.dump([seed_run(row["name"])], open(a.queue, "w"), indent=1)
    if len(kept) > 1:
        out("note: further kept candidates not combined (budget): " + ", ".join(n for _, n, _ in kept[1:]))
    out("NEXT=final_seed"); out(f"BASE={row['name']}")
    sys.exit(0)

q = []
if best.startswith("w2_wavT1_003"):
    q.append(dict(name="w3_wavT1_002", change="--set loss.lambda_wav_plain=0.02",
                  hyp="continue the kept direction: T1w wavelet 0.03 -> 0.02"))
for _, n, r in kept[1:]:
    q.append(dict(name=f"{n}_onK", change=shlex.join(r["change"]), hyp=f"{n} (kept in batch 3) on the new keeper {row['name']}"))
for n, c, h in PRIORITY:
    if len(q) >= 3:
        break
    q.append(dict(name=n, change=c, hyp=h))
q = q[:3]
json.dump(q, open(a.queue, "w"), indent=1)
out("batch 4: " + "; ".join(f"{x['name']} ({x['change']})" for x in q))
out("NEXT=batch4"); out(f"BASE={row['name']}"); out("BATCH=" + ",".join(x["name"] for x in q))
