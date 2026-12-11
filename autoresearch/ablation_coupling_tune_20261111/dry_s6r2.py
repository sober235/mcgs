"""Dry check (CPU, trains nothing) of later stage-six commands (program.md section 14).

Each candidate is given as one argument NAME=OVERRIDES (the full override string, base included); every candidate is
checked on both tasks (t1flair = AF16, t1flair24 = AF24) on the patched trainer copy trainer_s5rev.

    gpu.py run --cpu -- @python autoresearch/ablation_coupling_tune_20261111/dry_s6r2.py \
        "s6_k8_dtvfl_m08=--set loss.ptv_guide_alpha=0.5 ... --set loss.dtv_w_floor=-0.8"
"""
import subprocess, sys
T = "autoresearch/ablation_coupling_tune_20261111/tune.py"
assert len(sys.argv) > 1, "give at least one NAME=OVERRIDES"
bad = 0
for arg in sys.argv[1:]:
    name, ov = arg.split("=", 1)
    assert name.startswith("s6_"), name
    for task in ("t1flair", "t1flair24"):
        r = subprocess.run([sys.executable, T, "--task", task, "--name", name, "--trainer_dir", "trainer_s5rev",
                            f"--ov={ov}", "--dry"], capture_output=True, text=True)
        print(f"--- {task} {name} rc={r.returncode}\n{(r.stdout + r.stderr)[-1800:]}", flush=True)
        bad += r.returncode != 0
print("DRY DONE failures", bad)
