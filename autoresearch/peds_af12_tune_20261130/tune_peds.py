#!/usr/bin/env python3
"""tune_peds.py -- one training of the pediatric MC-GS tuning loop (autoresearch, user 2026-11-30), or the scoring
of an existing run.

The trainer is the September one: arc/cycle.py in the server worktree /data0/congcong/code/GS/mcgs_peds_wt (branch
16yo-mtp, 69e9525), called with exactly the arguments of autoresearch_peds.sh plus the stage-5 final configuration
(gs_joint_p5 = p5_ptvp001c002_i8000) plus the keeper changes (keeper.json) plus the ONE change of this candidate.
Before training the command is compared with the arguments the September ledger recorded for gs_joint_p5: apart
from the experiment name and the card, the control must be the same command.

Scores (the reference is used for scoring only, never as a training input):
  primary  = the topic's scripts/score_candidate.py: head PSNR / SSIM / HFEN inside partitions 12..92, the gauge of
             the topic's table; m = T1w head PSNR.
  slices   = per-slice PSNR in the figures' panel gauge (head = |GT| > 0.05 P99.9 of the volume, peak = max|GT|)
             against the best OTHER arm of the topic's per-slice record logs/find_slice_all_first_<c>.json (every
             comparison method and every GS-single run; joint runs are not competitors): slices first, mean margin,
             and the sagittal T1w planes through nodule A (172..176).
Nothing is overwritten: a name that already has a log in the worktree is refused. No clock value is read or written.

  gpu.py run --gpu N -- @python autoresearch/peds_af12_tune_20261130/tune_peds.py --name c0_control
  gpu.py run --gpu N -- @python autoresearch/peds_af12_tune_20261130/tune_peds.py --name g1_gamma99975 "--change=--set training.lr_scheduler.gamma=0.99975"
  gpu.py run --cpu   -- @python autoresearch/peds_af12_tune_20261130/tune_peds.py --score_only p5_ptvp001c002_i8000
"""
import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
W = Path("/data0/congcong/code/GS/mcgs_peds_wt")
T = Path("/data0/congcong/code/GS/Results_20260908/Peds_TSC_MTP_AF12_retro")
OUT = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_peds_af12_tune_20261130")
PY = "/home/congcongliu/anaconda3/envs/GSTMI/bin/python"
REF = "p5_ptvp001c002_i8000"                       # the registered gs_joint_p5
SH = ("--lambda_geo 0.10 --warmup 500 --max_radius 20 --kspace_high 2.2 --edge_tv --edge_tv_kappa_q 0.85 "
      "--edge_tv_wfloor 0.10 --tv_eps 0.04 --set gaussian.init_mode=head --set gaussian.init_scale_mode=3nn "
      "--set loss.edge_tv_kappa_source=zf --set gaussian.initial_num_points=3600000 --set loss.wav_name=db4 "
      "--set loss.wav_levels=1 --base_cfg configs/peds_af12_T1w_T2s.yaml --save_volumes")            # autoresearch_peds.sh
P5 = ("--set loss.lambda_wav=0.10 --set loss.lambda_wav_plain=0.06 --set loss.lambda_wav_contrast=0.10 "
      "--set loss.lambda_geo_plain=0.03 --set loss.lambda_geo_contrast=0.10 --set gaussian.initial_num_points=9600000 "
      "--set loss.edge_tv_union_guide=true --set loss.edge_tv_union_kappa_scale=0.5 "
      "--set loss.lambda_ptv_plain=0.01 --set loss.lambda_ptv_contrast=0.02")                          # stage-5 final
ap = argparse.ArgumentParser()
ap.add_argument("--name", help="candidate name; the run is p6_<name>")
ap.add_argument("--change", default="", help="the one change of this candidate, as trainer arguments (one string)")
ap.add_argument("--hyp", default="", help="the hypothesis, one line, for the ledger")
ap.add_argument("--iters", type=int, default=8000)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--no_keeper", action="store_true", help="ignore keeper.json (the control)")
ap.add_argument("--score_only", help="score this existing run of the worktree (no training, CPU)")
a = ap.parse_args()
log = lambda *x: print(*x, flush=True)
art = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
KEEP = [] if a.no_keeper else json.load(open(HERE / "keeper.json"))["args"]


def slice_scores(exp):
    """per-slice PSNR of the run against the best other arm of the topic's per-slice record"""
    out = {}
    with np.load(W / f"results_arc/{exp}_volumes.npz") as z:
        rec = {"T1w": np.abs(np.asarray(z["recT1"])).astype(np.float32), "T2s": np.abs(np.asarray(z["recFL"])).astype(np.float32)}
    for c in ("T1w", "T2s"):
        gt = np.abs(np.load(T / f"recon/gt_{c}_complex.npy")).astype(np.float32)
        assert rec[c].shape == gt.shape
        gmax, head = float(gt.max()), gt > 0.05 * float(np.quantile(gt, 0.999))
        J = json.load(open(T / f"logs/find_slice_all_first_{c}.json"))
        per = {}
        for e in J["slices"]:
            ax = {"transverse": 2, "coronal": 0, "sagittal": 1}[e["plane"]]
            sl = [slice(None)] * 3; sl[ax] = e["idx"]; sl = tuple(sl)
            m = head[sl]
            d = rec[c][sl][m].astype(np.float64) - gt[sl][m]
            psnr = float(20 * np.log10(gmax) - 10 * np.log10(float((d * d).mean())))
            opp = {k: v for k, v in e["psnr"].items() if "joint" not in k and not (k.startswith("run:") and "single" not in k)}
            best = max(opp, key=opp.get)
            per.setdefault(e["plane"], {})[e["idx"]] = dict(psnr=psnr, margin=psnr - opp[best], vs=best, recorded_p5=e["psnr"].get("gs_joint_p5"))
        out[c] = {}
        for plane, d in per.items():
            mg = np.array([v["margin"] for v in d.values()])
            out[c][plane] = dict(n=len(d), first=int((mg > 0).sum()), mean_margin=float(mg.mean()), min_margin=float(mg.min()))
        nod = {i: per["sagittal"][i] for i in range(172, 177) if i in per["sagittal"]}
        out[c]["sagittal_nodule_A_172_176"] = {str(i): dict(psnr=round(v["psnr"], 4), margin=round(v["margin"], 4), vs=v["vs"]) for i, v in nod.items()}
        out[c]["_per_slice"] = per
    return out


def report(exp, row):
    pj = W / f"results_arc/{exp}_primary.json"
    if pj.exists():
        p = json.load(open(pj))
        row["primary"] = {c: {m: r[m] for m in ("head_psnr", "head_ssim", "head_hfen")} for c, r in p["rows"].items()}
        row["primary_margins"] = p["margins"]; row["min_margin"] = p["min_margin"]
        row["m_T1w_head_psnr"] = p["rows"]["T1w"]["head_psnr"]
    s = slice_scores(exp)
    if exp == REF:                                   # the gauge check: my per-slice PSNR of gs_joint_p5 = the record's
        dev = max(abs(v["psnr"] - v["recorded_p5"]) for c in s for pl in ("transverse", "coronal", "sagittal")
                  for v in s[c]["_per_slice"][pl].values() if v["recorded_p5"] is not None)
        row["gauge_check_max_abs_diff_dB"] = dev
        log(f"gauge check on {REF}: max |my per-slice PSNR - record| = {dev:.2e} dB")
    row["slices"] = {c: {k: v for k, v in s[c].items() if k != "_per_slice"} for c in s}
    return row


if a.score_only:
    row = report(a.score_only, dict(exp=a.score_only, scored_only=True))
    log(json.dumps(row, indent=1))
    (art / f"score_{a.score_only}.json").write_text(json.dumps(row, indent=1))
    sys.exit(0)

assert a.name, "--name is required"
exp = f"p6_{a.name}" + ("" if a.seed == 42 else f"_seed{a.seed}")
vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
assert vis.isdigit(), f"needs exactly one GPU from gpu.py --gpu, got CUDA_VISIBLE_DEVICES={vis!r}"
for p in (W / f"results_arc/{exp}.log", W / f"results_arc/{exp}_score.json", W / f"results_arc/{exp}"):
    assert not p.exists(), f"refusing to overwrite existing output: {p}"
pids = subprocess.run(["nvidia-smi", "-i", vis, "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout.split()
assert not pids, f"CARD_BUSY: GPU {vis} already carries a compute process ({pids}); nothing started, name not used"

seed = [] if a.seed == 42 else ["--seed", str(a.seed)]
tail = [*shlex.split(SH), *shlex.split(P5), *KEEP, *shlex.split(a.change), *seed]
with open(W / "autoresearch_peds.tsv") as f:        # the control must be the command the ledger recorded for gs_joint_p5
    led = {r["exp"]: r["args"] for r in csv.DictReader(f, delimiter="\t")}
ref = shlex.split(led[REF])
ref = [x for i, x in enumerate(ref) if x not in ("--exp", "--gpu", "--iters") and (i == 0 or ref[i - 1] not in ("--exp", "--gpu", "--iters"))]
same = ref == [*shlex.split(SH), *shlex.split(P5)]
log(f"base command equals the ledger's {REF}: {same}")
assert same, f"base differs from the ledger:\n{ref}\n{[*shlex.split(SH), *shlex.split(P5)]}"
cmd = [PY, "-u", "arc/cycle.py", "--exp", exp, "--gpu", vis, "--iters", str(a.iters), *tail]
env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",)}
env.update(PYTHONNOUSERSITE="1", CUDA_DEVICE_ORDER="PCI_BUS_ID", TORCH_EXTENSIONS_DIR="/data0/congcong/code/GS/mcgs_peds_wt.torch_ext")
log(f"START {exp} on GPU {vis}: keeper {KEEP} + change {shlex.split(a.change)}")
with open(W / f"results_arc/{exp}.log", "w") as lf:
    rc = subprocess.run(cmd, cwd=W, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
row = dict(exp=exp, name=a.name, hypothesis=a.hyp, change=shlex.split(a.change), keeper=KEEP, iters=a.iters, seed=a.seed, gpu=int(vis), rc=rc)
if rc == 0 and (W / f"results_arc/{exp}_volumes.npz").exists():
    with open(W / f"results_arc/{exp}.log", "a") as lf:
        subprocess.run([str(T / "scripts/py"), str(T / "scripts/score_candidate.py"), "--exp", exp, "--map", "T1w:plain,T2s:contrast"],
                       cwd=W, stdout=lf, stderr=subprocess.STDOUT)
    sj = W / f"results_arc/{exp}_score.json"
    if sj.exists():
        s = json.load(open(sj))
        row.update(npts=s.get("npts"), vram_gb=s.get("vram_gb"))
    row = report(exp, row)
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "experiments.jsonl", "a") as f:
    f.write(json.dumps(row) + "\n")
(art / f"{exp}.json").write_text(json.dumps(row, indent=1))
log(json.dumps({k: v for k, v in row.items() if k != "slices"}))
if "slices" in row:
    for c in ("T1w", "T2s"):
        log(c, json.dumps(row["slices"][c]))
log("RUN_DONE", exp, "rc", rc)
sys.exit(rc)
