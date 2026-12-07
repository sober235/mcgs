#!/usr/bin/env python3
"""run_gen.py -- generalisation study on the UIH 3D knee (T1 + T2, AF12): everything one subject needs, on one card,
one step after another.

Purpose (user, 2026-11-29): the knee is the study that verifies the generalisability of the proposed method.
Subjects: S06 = development subject (the knee recipe was tuned on it), S07 / S14 / S15 = held out.

Plan tokens "<subject>:<what>", what = all | gs | arms | brain, several tokens run in the given order:
  make    comparator clone of the subject (run_knee_arms.py --make), only if it does not exist yet
  smoke   the eight comparator arms with a few iterations (root <arms>/smoke); a failed smoke skips the arms
  gs      MC-GS and GS-single with the recipe frozen on S06, volumes saved:
            joint        brain recipe + --lambda_geo 0 --lambda_edge 0.0005     -> knee_sNN_gen_keep_full
            single T1    brain recipe + --lambda_geo 0.00875                    -> knee_sNN_gen_geo00875_single_T1
            single T2    brain recipe + --lambda_geo 0                          -> knee_sNN_gen_geo0_single_T2
  arms    the eight comparator arms (nine methods), settings frozen on the brain tuning subject (run_knee_arms.py)
  brain   MC-GS and GS-single with the brain recipe unchanged (nothing tuned on the knee), volumes saved
            -> knee_sNN_full, knee_sNN_single_T1, knee_sNN_single_T2
  all = make, smoke, gs, arms, brain

Nothing is overwritten: run_knee.py and run_arms.py claim their rows and skip claimed ones. Before every row the
files <OUT>/gen/STOP and <OUT>/gen/STOP_gpu<N> are looked for; if one exists the chain ends there (to hand the card
over at a row boundary). No clock value or duration is read or written (time rule): the raw score files, which carry
a measured duration, stay on the server; only the metric fields go to the job artifacts.

  gpu.py run --gpu N -- @python autoresearch/uih_knee_generalize_20261130/run_gen.py 7:all 6:gs
  gpu.py run --cpu   -- @python autoresearch/uih_knee_generalize_20261130/run_gen.py --status 6 7 14 15
"""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KNEE = HERE.parent / "uih_knee_t1t2_20261125"
OUT = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_uih_knee_t1t2_20261125")
RES = OUT / "trainer/results_arc"
GEN = OUT / "gen"
ARMS = ("classical", "cssense", "jcssense", "spirit", "zsssdu", "inr", "dip", "mcinr")
GS_ROWS = {"gs": [("full", "gen_keep", ["--lambda_geo", "0", "--lambda_edge", "0.0005"]),
                  ("single_T1", "gen_geo00875", ["--lambda_geo", "0.00875"]),
                  ("single_T2", "gen_geo0", ["--lambda_geo", "0"])],
           "brain": [("full", "", []), ("single_T1", "", []), ("single_T2", "", [])]}
KEYS = ("head_psnr", "head_ssim", "head_hfen", "nmse")
log = lambda *a: print(*a, flush=True)


def exp_name(si, row, tag):
    return f"knee_s{si:02d}" + (f"_{tag}" if tag else "") + f"_{row}"


def arm_done(si, arm, smoke=False):
    root = OUT / "arms" / ("smoke" if smoke else "")
    return (root / "claims" / f"arm_knee_s{si:02d}_af12_{arm}").is_dir()


def status(subjects):
    for si in subjects:
        topic = (OUT / f"arms/topics/knee_s{si:02d}_af12").is_dir()
        log(f"S{si:02d}  comparator clone: {'yes' if topic else 'no'}")
        for what, rows in GS_ROWS.items():
            for row, tag, _ in rows:
                e = exp_name(si, row, tag)
                st = "done" if (RES / f"{e}_score.json").exists() else ("claimed" if (OUT / "claims" / e).is_dir() else "open")
                vol = "volumes" if (RES / f"{e}_volumes.npz").exists() else "no volumes"
                line = f"  {what:5s} {e:42s} {st:8s} {vol}"
                if st == "done":
                    s = json.load(open(RES / f"{e}_score.json"))
                    line += "  " + " / ".join(f"{s[b]['head_psnr']:.3f}" for b in ("plain", "contrast") if s.get(b))
                log(line)
        rec = OUT / f"arms/topics/knee_s{si:02d}_af12/recon"
        for arm in ARMS:
            log(f"  arm   {arm:10s} {'claimed' if arm_done(si, arm) else 'open':8s} smoke {'claimed' if arm_done(si, arm, True) else 'open'}")
        log(f"  recon files in the clone: {len(list(rec.glob('*_complex.npy'))) if rec.is_dir() else 0}")
    stops = sorted(p.name for p in GEN.glob("STOP*")) if GEN.is_dir() else []
    log("STOP files: " + (", ".join(stops) or "none"))


if sys.argv[1:2] == ["--status"]:
    status([int(v) for v in sys.argv[2:]])
    sys.exit(0)

vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
assert vis.isdigit(), f"needs exactly one GPU from gpu.py --gpu, got CUDA_VISIBLE_DEVICES={vis!r}"
plan = []
for tok in sys.argv[1:]:
    s, what = tok.split(":")
    assert what in ("all", "gs", "arms", "brain"), tok
    plan.append((int(s), ["make", "smoke", "gs", "arms", "brain"] if what == "all" else ["make", "smoke", "arms"] if what == "arms" else [what]))
assert plan, __doc__
art = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
GEN.mkdir(exist_ok=True)
PY = sys.executable


def stop():
    hit = [p.name for p in (GEN / "STOP", GEN / f"STOP_gpu{vis}") if p.exists()]
    if hit:
        log(f"GEN_STOPPED at a row boundary ({hit[0]})")
        sys.exit(0)


def arms_cmd(si, *rest):
    return [PY, "-u", str(KNEE / "run_knee_arms.py"), "--subject", str(si), *rest]


def gs_step(si, what):
    raw = GEN / "raw_artifacts" / f"s{si:02d}"          # run_knee.py copies its raw score files here, not to the job
    raw.mkdir(parents=True, exist_ok=True)
    for row, tag, extra in GS_ROWS[what]:
        stop()
        e = exp_name(si, row, tag)
        cmd = [PY, "-u", str(KNEE / "run_knee.py"), "--subject", str(si), "--rows", row]
        if tag:
            cmd += ["--tag", tag, "--extra", *extra]
        rc = subprocess.run(cmd, env=dict(os.environ, MCGS_ARTIFACT_DIR=str(raw)),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
        out = dict(subject=si, what=what, row=row, exp=e, rc=rc, volumes=(RES / f"{e}_volumes.npz").exists())
        p = RES / f"{e}_score.json"
        if p.exists():
            s = json.load(open(p))
            for k, blk in (("T1", "plain"), ("T2", "contrast")):
                if s.get(blk):
                    out[k if row == "full" else row.split("_")[1]] = {m: s[blk][m] for m in KEYS}
            out.update(npts=s.get("npts"), vram_gb=s.get("vram_gb"))
        log("GEN_GS " + json.dumps(out))
        with open(art / f"gen_s{si:02d}.jsonl", "a") as f:
            f.write(json.dumps(out) + "\n")


for si, steps in plan:
    smoke_ok = True
    for step in steps:
        stop()
        log(f"\nGEN S{si:02d} step {step} (physical GPU {vis})")
        if step == "make":
            if (OUT / f"arms/topics/knee_s{si:02d}_af12").is_dir():
                log("   comparator clone exists, kept")
                continue
            rc = subprocess.run(arms_cmd(si, "--make")).returncode
            log(f"GEN_MAKE S{si:02d} rc={rc}")
            if rc:
                smoke_ok = False
        elif step == "smoke":
            if not smoke_ok:
                continue
            todo = [a for a in ARMS if not arm_done(si, a, smoke=True)]
            if todo:
                rc = subprocess.run(arms_cmd(si, "--smoke", "--rows", *todo)).returncode
                smoke_ok = rc == 0
            log(f"GEN_SMOKE S{si:02d} {'ok' if smoke_ok else 'FAILED: the arms of this subject are skipped'}")
        elif step == "arms":
            if not smoke_ok:
                log(f"GEN_ARMS S{si:02d} skipped (make or smoke failed)")
                continue
            for arm in ARMS:
                stop()
                rc = subprocess.run(arms_cmd(si, "--rows", arm)).returncode
                log(f"GEN_ARM S{si:02d} {arm} rc={rc}")
        else:
            gs_step(si, step)
log("\nGEN_DONE " + " ".join(sys.argv[1:]))
