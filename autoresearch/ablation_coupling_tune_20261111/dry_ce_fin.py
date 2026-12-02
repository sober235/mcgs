"""Dry check (CPU, trains nothing) of the CE AF16 finalisation, steps 2-6 (program.md section 9; resumed by the
user on 2026-12-02 after the pause of 2026-11-12).

CE keeper (C6) = P3 + --lambda_edge 0 + edge-TV guide alpha 0.5 + phase-TV guide alpha 0.5 (joint-only settings).
Order = figure first: the three seed-42 runs with saved volumes (full, w/o anisotropy, w/o intra-contrast priors),
then the seed-7 check (independent post-contrast, then the full model against the two seed-7 independents).
The w/o-joint-modelling column of the figure is the registered seed-42 independents (fw_ce_nojoint_*), which the
keeper does not change (its settings exist only in the joint model).
"""
import subprocess, sys
T = "autoresearch/ablation_coupling_tune_20261111/tune.py"
K = "--ov=--lambda_edge 0 --set loss.edge_tv_guide_alpha=0.5 --set loss.ptv_guide_alpha=0.5"
RUNS = [("fin_full_vol", "full", K, ["--volumes"]),
        ("fin_iso", "iso", K, ["--volumes"]),
        ("fin_noprior", "noprior", K, ["--volumes"]),
        ("s7_nojoint_post", "nojoint_c", "--ov=", ["--seed", "7"]),
        ("s7_full_keeper", "full", K, ["--seed", "7", "--ref_p", "tn_ce_s7_nojoint_pre",
                                       "--ref_c", "tn_ce_s7_nojoint_post"])]
if __name__ == "__main__":
    bad = 0
    for name, kind, ov, extra in RUNS:
        r = subprocess.run([sys.executable, T, "--task", "ce", "--name", name, "--kind", kind, ov, *extra, "--dry"],
                           capture_output=True, text=True)
        print(f"--- {name} {kind} rc={r.returncode}\n{(r.stdout + r.stderr)[-2600:]}", flush=True)
        bad += r.returncode != 0
    print("DRY DONE failures", bad)
