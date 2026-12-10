"""Dry check (CPU, trains nothing) of the six round-1 commands of stage six (program.md section 14).

Base = K7 (stage-five keeper, patched trainer copy trainer_s5rev); each candidate changes one joint-only setting.
"""
import subprocess, sys
T = "autoresearch/ablation_coupling_tune_20261111/tune.py"
K7 = "--set loss.ptv_guide_alpha=0.5 --edge_kappa 100 --lambda_dtv 0.01 --set loss.lambda_dtv_rev=0.01"
CAND = {"s6_dtvfl_m04": f"{K7} --set loss.dtv_w_floor=-0.4",
        "s6_rdtvfl_m04": f"{K7} --set loss.dtv_rev_w_floor=-0.4",
        "s6_ekappa300": K7.replace("--edge_kappa 100", "--edge_kappa 300")}
bad = 0
for name, ov in CAND.items():
    for task in ("t1flair", "t1flair24"):
        r = subprocess.run([sys.executable, T, "--task", task, "--name", name, "--trainer_dir", "trainer_s5rev",
                            f"--ov={ov}", "--dry"], capture_output=True, text=True)
        print(f"--- {task} {name} rc={r.returncode}\n{(r.stdout + r.stderr)[-1800:]}", flush=True)
        bad += r.returncode != 0
print("DRY DONE failures", bad)
