# RECORD — framework ablation ("ablation"), stage-optimal result

Designated by the user on 2026-12-03 03:41 PST (session Ablation): "mark the result figure here as 'ablation' for the
stage-optimal of the framework. Then the results will be stored in the GPU server."

## The record

- Figure: `ablation_cetuned_three_planes_201_131_48.png` (+ `.pdf`, + `record_cetuned.json` with the panel numbers).
  Drawn by `abl_fig.py --tasks cetuned` (this folder).
- Data: CE AF16, pre-contrast (plain) + post-contrast (enhanced), September data (`CE_retro_cssense_af16`), seed 42.
- Planes: transverse 201, coronal 131, sagittal 48 (all through the lesion), zoom box on the lesion.
- Columns: ZF, Full MC-GS, w/o anisotropy, w/o joint modelling, w/o intra-contrast priors.
- Full MC-GS = tuned coupling keeper C6 (P3 + `--lambda_edge 0 --set loss.edge_tv_guide_alpha=0.5
  --set loss.ptv_guide_alpha=0.5`); iso and noprior use the same keeper settings; the joint-modelling comparator is
  the registered pair of independent single-contrast models (fw_ce_nojoint_pre / _post).

## Numbers (whole head, seed 42; PSNR dB / SSIM / HFEN / NMSE)

| Configuration | Pre-contrast | Post-contrast |
|---|---|---|
| Full MC-GS | 33.806 / 0.9068 / 0.2315 / 0.01382 | 35.852 / 0.9277 / 0.2197 / 0.01405 |
| w/o anisotropy | 33.780 / 0.9066 / 0.2315 / 0.01391 | 35.826 / 0.9276 / 0.2197 / 0.01413 |
| w/o joint modelling | 33.603 / 0.9033 / 0.2404 / 0.01443 | 35.563 / 0.9236 / 0.2319 / 0.01496 |
| w/o intra-contrast priors | 20.878 / 0.4095 / 0.6544 / 0.31809 | 25.403 / 0.5574 / 0.5035 / 0.18192 |

- Full first in all 18 whole-head cells (3 ablations x 2 contrasts x PSNR/SSIM/NMSE) and in all 18 figure panel
  cells (6 planes x PSNR/SSIM/NMSE). Smallest margin: vs w/o anisotropy, transverse pre-contrast +0.006 dB.
- Seed-7 check of joint vs independent: +0.201 / +0.292 dB (seed 42: +0.203 / +0.288).
- Limits: one subject; the coupling was tuned on this subject's own reference score; iso and noprior at seed 42 only.
- Details: RESULTS.md section 8; ledger rows 45–49 of `autoresearch/ablation_coupling_tune_20261111/experiments.jsonl`.

## Storage (GPU server, amax)

`/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_framework_ablation_record_20261203/`
(copies made 2026-12-03 ~03:40 PST, each compared byte for byte with its source in
`codex_artifacts/mcgs_framework_ablation_20261110/`; this RECORD.md is not in SHA256SUMS)

| File | sha256 |
|---|---|
| figure/ablation_cetuned_three_planes_201_131_48.png | 89e0f83c2ab1305b4e5a0b1e59d6edf59bfab2e64a0600d7fe5ccf9642ae5dae |
| figure/ablation_cetuned_three_planes_201_131_48.pdf | 8017b9e905a7af56add9a0f21756ad78a5e82b393d56e8412db9ea9d11274dee |
| figure/record_cetuned.json | 82f5a135bf9426e306dee15cd751cd145bf1fb76c9bde7199e1d437c3e796743 |
| recon_data/tn_ce_fin_full_vol_volumes.npz | 4cf3014c098ce11a9691bb0aa23b4577f26138080f7645b89ac82714da3047e3 |
| recon_data/tn_ce_fin_iso_volumes.npz | 5f850e76279eda04f5226dfd5792ca6f746a01cb3f767f6da8de155d9e265b56 |
| recon_data/tn_ce_fin_noprior_volumes.npz | 8b611b71e740bee16c39dff51f0df8f8325989fc23711b62c95709d3d247f0c7 |
| recon_data/fw_ce_nojoint_pre_volumes.npz | 6603da11f4a98b17546170156cc9495406f9312a4464e9966ed090938d836860 |
| recon_data/fw_ce_nojoint_post_volumes.npz | aae3bf21acdd97f51b355ad5f387dd08e15e14535a977634f720440ec8f37be2 |
| scores/tn_ce_fin_full_vol_score.json | 80b529a50053acd7c1ee99547dd0c687413c26fc90a2787a89640ec160926d30 |
| scores/tn_ce_fin_iso_score.json | 4c32c4bddce40a32343f3cfeb74b0651194927cfbb33c4e21a6a1278437a0b85 |
| scores/tn_ce_fin_noprior_score.json | 97b0a9fbc820f1d1aaee60db1e34315d5fbafcfcbf327c08d68914ca55ac7ed5 |
| scores/fw_ce_nojoint_pre_score.json | 656c405ee046cf75ab0ec77aedd38389b2c8fc5bc84cc2600721e5056165ca00 |
| scores/fw_ce_nojoint_post_score.json | 4dc710a92b243dabfa2b0b2d90ba4d4c5fe249a1e0f1b04d114141b4c274596d |
| seed7_check/tn_ce_s7_full_keeper_score.json | 081f428c2231cbb1f833fd6289973f0775906171382450afdcbb871ba7304091 |
| seed7_check/tn_ce_s7_nojoint_pre_score.json | ebb5d91e9b9b9de98949eee9ecc653bc333367ce7076cac8a06562a4dbae2c97 |
| seed7_check/tn_ce_s7_nojoint_post_score.json | db00629e04b6c5a0a134b2842e05eff012d24e4b91323eb822e9324dcec3caf9 |
| experiments_ledger.jsonl (49 rows, tuning ledger) | 3c47cb72f453b2e0db04723da2bb8d2578d778eae83f0e8bd85bc5f88040892e |

The figure and volumes stay on the server, not in git. Local viewing copy of the PNG (same sha256):
`../results/j-20261202T111609-cb7160f4-d05fe7/artifacts/ablation_cetuned_three_planes_201_131_48.png`.

The earlier framework-ablation figure `ablation_ce_three_planes_201_131_48` (before tuning, RESULTS.md section 2)
is kept unchanged as history; it is not the record.

## Supplement: CE 2x2 (2026-12-03, user request; not part of the record figure)

Joint MC-GS / single-contrast GS x with / without within-contrast regularization (RESULTS.md section 9).
Figure `ablation_ce2x2_three_planes_201_131_48.png/.pdf` (same format and planes as the record): MC-GS with
regularization best in 18/18 panel cells and in all four whole-head metrics of both contrasts.
Server: `mcgs_framework_ablation_record_20261203/supplement_2x2/` (figure/, scores/ and recon_data/ of the new
cell single GS w/o regularization, ledger rows 50-51; own SHA256SUMS, verified; the record's SHA256SUMS above
unchanged and still verified). PNG sha256 f93e08c85b81ef3537d1b7fe9f789fcdb30ff39ab1d2a45dc208ba715b00bf24.

## Supplement: T1+FLAIR 2x2 (2026-12-03, user: "switch to T1 and FLAIR"; not part of the record figure)

The same 2x2 on T1+FLAIR AF16 (jiangyizhou, registered untuned P3 runs + the new cell single GS w/o
regularization, ledger rows 52-53; RESULTS.md section 10). Figure `ablation_t1flair2x2_three_planes_180_124_76`
(planes 180 / 124 / 76): MC-GS with regularization best in 18/18 panel cells and in all four whole-head metrics of
both contrasts. Server: `mcgs_framework_ablation_record_20261203/supplement_2x2_t1flair/` (own SHA256SUMS,
verified; the other checksum lists unchanged and still verified). PNG sha256
72e0516c53d223e6c28c6e192a63e657c211c56df6d08289ca720eac45b5cf64. The CE 2x2 above is kept.

## Supplement: T1+FLAIR 2x2 at AF24 (2026-12-03, user: "adjust the acceleration factor to 24-folds"; not the record)

All four cells run again at AF24 (same subject and k-space; only the mask differs; recipe P3 unchanged; RESULTS.md
section 11). Figure `ablation_t1flair24_2x2_three_planes_180_124_76`: MC-GS with regularization best in 18/18 panel
cells and in all four whole-head metrics of both contrasts (+0.108 / +0.075 dB over single GS with regularization).
Server: `mcgs_framework_ablation_record_20261203/supplement_2x2_t1flair_af24/` (figure, scores and volumes of all six
runs; own SHA256SUMS, verified; the other checksum lists unchanged and still verified). PNG sha256
473364baf1442611f664dceec02d9c71e056d296b3d689c596f87ad4310da651.
