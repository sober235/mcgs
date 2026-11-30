#!/usr/bin/env python3
"""run_gs_seed.py -- a SECOND random seed for the MC-GS (joint) and GS-single rows of the three sampling patterns at AF 16.

Why (user, 2026-11-28): every result of the test-set studies comes from one seed (42). The gain of MC-GS over GS-single is
small in FLAIR (0.03 to 0.10 dB), so the question is whether it is larger than the change a different seed causes.

What a row does: exactly what the first-seed row did -- the command of that study's run_gs.row_cmd (the recipe and yaml
registered on the tuning subject, with the scan's data) -- plus ONE addition: "--set training.seed=<seed>".
  * cycle.py applies --set last; the registered yamls have training.seed: 42 (asserted here).
  * JointTrainer re-seeds random / numpy / torch from training.seed when it is built, and its two own generators (initial
    positions of the Gaussians; wavelet shifts, seed + 7919) take the same value (paired_gs/trainers/joint_trainer.py).
  * cycle.py still calls set_seed(42) at the start of main(); the trainer's re-seeding comes after it.
The trainer code is not changed (the copy is checked file by file against the source worktree, as in run_gs.py).

Rows:
  --study own   <scan>:<uniform|radial>:<joint|singleT1|singleFLAIR>     36 rows, this study
  --study af    <scan>:16:<joint|singleT1|singleFLAIR>                   18 rows, the vd-Poisson AF 16 cells of the
                                                                         acceleration study (its run_gs.py, read only)
Everything is written under SEED_ROOT/seed<seed>_<study> inside THIS study's output folder (own trainer copy, configs,
claims, results). Nothing is written into the first-seed folders of either study. A claimed row is skipped, nothing is
overwritten, so the same row list can run on several cards and a restarted job does not repeat a finished row.

  gpu.py run --cpu   -- @python .../run_gs_seed.py --study own --dry                 (checks, prints the commands)
  gpu.py run --cpu   -- @python .../run_gs_seed.py --study own --status
  gpu.py run --gpu N -- @python .../run_gs_seed.py --study own [--smoke] --rows ROW ...
  gpu.py run --gpu N -- @python .../run_gs_seed.py --study af --then own --then_reverse
        (after the rows of the first study the same job goes on with the other study, there from the last row backwards,
         so that two cards meet in the middle; a claimed row is skipped in any case)

  gpu.py run --gpu N -- @python .../run_gs_seed.py --queue af:vol1_huangyuwei own:vol1_huangyuwei af:vol2_jiangdian ...
        (one job, the scans in the given order; each entry STUDY:SCAN is all rows of that scan in that study. Used to
         finish one scan of every person under all three patterns first.)

Stopping at a row boundary (GPU rule: a job over the cap ends at the next row boundary): create the empty file
SEED_ROOT/STOP (all cards) or SEED_ROOT/STOP_gpu<N> (one card); the job ends before its next row.

Time rule: no server clock or duration is read or printed.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
STUDY_DIR = {"own": HERE, "af": HERE.parent / "t1flair_af_testset_20261121"}
SEED_ROOT = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_diffmask_testset_20261122/seed_runs")
log = lambda *a: print(*a, flush=True)


def seed_cmd(RG, root, row, gpu, smoke, seed):
    """the first-seed command of the row with --set training.seed=<seed> added"""
    exp, cmd = RG.row_cmd(root, row, gpu, smoke)
    assert not any("training.seed" in a for a in cmd), cmd
    i = cmd.index("--base_cfg")
    return exp, cmd[:i] + ["--set", f"training.seed={seed}"] + cmd[i:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", choices=list(STUDY_DIR))
    ap.add_argument("--queue", nargs="+", metavar="STUDY:SCAN", help="scans in this order, one after the other in the same job")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--rows", nargs="+")
    ap.add_argument("--smoke", action="store_true", help="30 iterations, no volumes, into <root>/smoke")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--dry", action="store_true", help="CPU: check inputs, trainer copy and configs, print the commands")
    ap.add_argument("--reverse", action="store_true", help="take the rows from the last one backwards")
    ap.add_argument("--then", choices=list(STUDY_DIR), help="afterwards go on with all rows of this study in the same job")
    ap.add_argument("--then_reverse", action="store_true")
    ap.add_argument("--tag", help="name of this chain; an empty file <seed_runs>/STOP_<tag> ends this chain alone before its next row "
                                  "(needed when two chains share one card, where STOP_gpu<N> would end both)")
    args = ap.parse_args()
    assert args.seed != 42, "42 is the first seed"
    assert args.tag is None or (args.tag.isalnum() and not args.tag.startswith("gpu")), args.tag
    qscan = None
    if args.queue:
        assert not (args.study or args.rows or args.then or args.smoke or args.dry or args.status), "--queue stands alone"
        args.study, qscan = args.queue[0].split(":")
    assert args.study in STUDY_DIR, args.study
    sys.path.insert(0, str(STUDY_DIR[args.study]))       # the study whose rows are replayed: its modules come first
    import yaml
    import run_gs as RG
    import ts_common as TS
    assert Path(RG.__file__).resolve().parent == STUDY_DIR[args.study], RG.__file__
    allowed = [r for r in RG.FORMAL_ROWS if args.study == "own" or r.split(":")[1] == "16"]
    assert len(allowed) == (36 if args.study == "own" else 18), len(allowed)
    rows = args.rows or (allowed[::-1] if args.reverse else allowed)
    if qscan is not None:
        rows = [r for r in allowed if r.split(":")[0] == qscan]
        assert len(rows) == (6 if args.study == "own" else 3), (args.queue[0], rows)
    assert all(r in allowed for r in rows), [r for r in rows if r not in allowed]
    root = SEED_ROOT / f"seed{args.seed}_{args.study}"
    if args.smoke:
        root = root / "smoke"
    if args.status:
        states = [RG.row_state(root, r) for r in rows]
        for r, s in zip(rows, states):
            log(f"{s:6s} {r}")
        return log("summary: " + ", ".join(f"{s} {states.count(s)}" for s in ("done", "stale", "open")))
    for r in rows:                                        # the registered yaml must carry the first seed
        _, af, kind = RG.parse_row(r)
        assert yaml.safe_load(open(RG.registered_recipe(af, kind)[1]))["training"]["seed"] == 42, r
    if args.dry:
        tr, n = RG.ensure_trainer(root)
        for r in rows:
            scan, af, kind = RG.parse_row(r)
            need = [TS.data_dir(scan) / f"{k}_{c}.h5" for k in ("ksp", "csm_espirit") for c in ("T1", "FLAIR")]
            assert all(p.is_file() for p in need), (r, [str(p) for p in need if not p.is_file()])
            first = RG.row_paths(TS.OUT, r)["score"]
            assert first.is_file(), f"{r}: no first-seed score {first}"
            a1 = json.load(open(first))["argv"]
            exp, cmd = seed_cmd(RG, root, r, "N", False, args.seed)
            a2 = cmd[cmd.index("arc/cycle.py") + 1:]
            strip = lambda a: [x for i, x in enumerate(a) if not (x in ("--gpu", "--base_cfg") or (i and a[i - 1] in ("--gpu", "--base_cfg")))]
            extra = ["--set", f"training.seed={args.seed}"]
            j = a2.index(extra[1]) - 1
            assert a2[j:j + 2] == extra and strip(a2[:j] + a2[j + 2:]) == strip(a1), (r, a1, a2)   # first-seed argv + the seed, nothing else
            c1 = yaml.safe_load(open(a1[a1.index("--base_cfg") + 1]))
            c2 = yaml.safe_load(open(a2[a2.index("--base_cfg") + 1]))
            assert c1 == c2, f"{r}: yaml differs from the first-seed yaml"
            log(f"{RG.row_state(root, r):6s} {exp}: {' '.join(a2)}")
        return log(f"DRY_OK {len(rows)} rows; root {root}; trainer copy verified ({n} tracked files, source {RG.SRC_HEAD[:7]})")
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    assert vis.isdigit(), f"needs exactly one GPU from gpu.py --gpu, got CUDA_VISIBLE_DEVICES={vis!r}"
    tr, n = RG.ensure_trainer(root)
    (root / "claims").mkdir(exist_ok=True)
    art = Path(os.environ.get("MCGS_ARTIFACT_DIR", root / "artifacts"))
    art.mkdir(parents=True, exist_ok=True)
    log(f"root {root}; seed {args.seed}; trainer copy verified ({n} tracked files, source {RG.SRC_HEAD[:7]}); physical GPU {vis}; "
        f"{len(rows)} rows")
    record = dict(root=str(root), study=args.study, seed=args.seed, source_head=RG.SRC_HEAD, gpu=vis, smoke=args.smoke, runs=[])
    failed = []
    stopped = False
    for row in rows:
        if (SEED_ROOT / "STOP").exists() or (SEED_ROOT / f"STOP_gpu{vis}").exists() or (args.tag and (SEED_ROOT / f"STOP_{args.tag}").exists()):
            log("STOP file found: ending before the next row")
            stopped = True
            break
        if RG.row_state(root, row) != "open":             # finished or claimed by another card: no message per row needed
            continue
        scan, af, kind = RG.parse_row(row)
        need = [TS.data_dir(scan) / f"{k}_{c}.h5" for k in ("ksp", "csm_espirit") for c in ("T1", "FLAIR")]
        assert all(p.is_file() for p in need), f"{row}: missing input {[str(p) for p in need if not p.is_file()]}"
        exp, cmd = seed_cmd(RG, root, row, vis, args.smoke, args.seed)
        p = RG.row_paths(root, row)
        if not TS.claim(root / "claims", exp):
            log(f"-- {exp}: already claimed, skipped")
            continue
        assert not any(o.exists() for o in p["outs"]), f"refusing to overwrite partial outputs of {exp}; remove by hand"
        env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONPATH="", CUDA_DEVICE_ORDER="PCI_BUS_ID")
        log(f"\n===== {exp} (seed {args.seed})\n{' '.join(cmd)}")
        with open(p["log"], "w") as lf:
            rc = subprocess.run(cmd, cwd=tr, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
        run = dict(row=row, exp=exp, cmd=cmd, rc=rc)
        if rc == 0 and p["score"].exists():
            s = json.load(open(p["score"]))
            assert f"training.seed={args.seed}" in s["argv"], s["argv"]
            run.update(npts=s["npts"], plain_name=s.get("plain_name"), plain={k: s["plain"][k] for k in RG.KEYS},
                       contrast=s["contrast"] and {k: s["contrast"][k] for k in RG.KEYS})
            shutil.copy2(p["score"], art / p["score"].name)
            c = f" / {s['contrast']['head_psnr']:.3f}" if s["contrast"] else ""
            log(f"===== {exp} done: head PSNR {s['plain']['head_psnr']:.3f}{c}, N={s['npts']}")
        else:
            failed.append(exp)
            log(f"===== {exp} FAILED rc={rc}; see {p['log']} (not echoed: trainer logs may carry clocks)")
        record["runs"].append(run)
        (art / f"record_seed{args.seed}_{args.study}_gpu{vis}{'_smoke' if args.smoke else ''}.json").write_text(json.dumps(record, indent=2))
    log(f"DONE {args.study}; failed rows: {failed or 'none'}")
    if failed:
        sys.exit(1)
    if args.queue and len(args.queue) > 1 and not stopped:
        log(f"going on with {args.queue[1]} ({len(args.queue) - 1} entries left)")
        sys.stdout.flush()
        os.execv(sys.executable, [sys.executable, "-u", str(Path(__file__).resolve()), "--seed", str(args.seed),
                                  *(["--tag", args.tag] if args.tag else []), "--queue", *args.queue[1:]])
    if args.then and not stopped and not args.smoke:
        assert args.then != args.study
        log(f"going on with study {args.then}")
        sys.stdout.flush()
        os.execv(sys.executable, [sys.executable, "-u", str(Path(__file__).resolve()), "--study", args.then, "--seed", str(args.seed)]
                 + (["--reverse"] if args.then_reverse else []))
    log("ALL_DONE" if not stopped else "STOPPED")


if __name__ == "__main__":
    main()
