"""Dry check (CPU, trains nothing) of the five finalisation commands of stage six (program.md section 14).

Keeper K9 = K8 + loss.lambda_dtv_rev 0.02, on the patched trainer copy trainer_s5rev. Same steps as stage five:
1. K9 rerun with volumes, AF16 and AF24 (doubles as a same-seed reproducibility check);
2. K9 at seed 7, AF16 (compared with the existing seed-7 single GS, ledger 68-69);
3. MC-GS without within-contrast regularization with the K9 joint terms, AF16 and AF24, volumes saved.
"""
import subprocess, sys
T = "autoresearch/ablation_coupling_tune_20261111/tune.py"
K9 = ("--set loss.ptv_guide_alpha=0.5 --edge_kappa 100 --lambda_dtv 0.01 --set loss.lambda_dtv_rev=0.02 "
      "--set loss.dtv_w_floor=-0.4")
RUNS = [("t1flair", "s6fin_full_vol", "full", ["--volumes"]),
        ("t1flair24", "s6fin_full_vol", "full", ["--volumes"]),
        ("t1flair", "s6_s7_full_keeper", "full", ["--seed", "7"]),
        ("t1flair", "s6fin_noprior", "noprior", ["--volumes"]),
        ("t1flair24", "s6fin_noprior", "noprior", ["--volumes"])]
bad = 0
for task, name, kind, extra in RUNS:
    r = subprocess.run([sys.executable, T, "--task", task, "--name", name, "--kind", kind, "--trainer_dir", "trainer_s5rev",
                        f"--ov={K9}", *extra, "--dry"], capture_output=True, text=True)
    print(f"--- {task} {name} {kind} rc={r.returncode}\n{(r.stdout + r.stderr)[-1800:]}", flush=True)
    bad += r.returncode != 0
print("DRY DONE failures", bad)
