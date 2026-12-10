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

## Supplement: T1+FLAIR 2x2 after coupling tuning, AF16 + AF24 (2026-12-04, user: "Start the autoresearch parameter adjustment, and the MCGS effect should be the best."; not the record)

Stage four of `ablation_coupling_tune_20261111` (program.md section 12; RESULTS.md section 13). Only joint-only
coupling settings were tuned, one setting for both acceleration factors; keeper = P3 + `loss.ptv_guide_alpha=0.5`
(cross-contrast guide of the phase TV). Only the cell "MC-GS with regularization" is new (`tn_t1flair_fin_full_vol`,
`tn_t1flair24_fin_full_vol`); the other three cells are the runs of the two supplements above.

- PSNR margin of MC-GS over single GS, both with regularization (dB, T1 / FLAIR): AF16 +0.091 / +0.045 ->
  +0.137 / +0.070; AF24 +0.108 / +0.075 -> +0.158 / +0.093. Seed-7 check at AF16: +0.135 / +0.069.
- Whole head: MC-GS with regularization best in all four metrics of both contrasts at both acceleration factors.
- Figures `ablation_t1flair_tuned_2x2_three_planes_180_124_76` and
  `ablation_t1flair24_tuned_2x2_three_planes_180_124_76`: best in 17/18 panel cells at AF16 (lost: coronal 124
  FLAIR SSIM, 0.91963 vs 0.91974 of single GS; the untuned AF16 figure above is 18/18) and 18/18 at AF24.
- Limits: one subject; the setting was chosen on this subject's own reference score; seed 7 at AF16 only.
- **Figure in use (user decision, 2026-12-05 20:33 PST):** asked which AF16 figure to use — the tuned one (larger
  margin over single GS, 17/18 panel cells) or the untuned one of the supplement above (smaller margin, 18/18) —
  the user answered "Use the larger one." The T1+FLAIR 2x2 figure to use at AF16 is therefore the tuned
  `ablation_t1flair_tuned_2x2_three_planes_180_124_76`. The question named AF16 only; AF24 is taken the same way
  (`ablation_t1flair24_tuned_2x2_three_planes_180_124_76`: same setting, also the larger margin, 18/18) — this
  extension is the session's reading, not the user's words. The untuned figures of the two supplements above are
  kept unchanged as history. The designated record of the framework ablation stays the CE figure at the top.
  SUPERSEDED 2026-12-09 (user: "Replace it with the figure from Stage 5."): these stage-four figures are history now;
  the figures in use are the stage-five ones of the next supplement.

Server: `mcgs_framework_ablation_record_20261203/supplement_2x2_t1flair_tuned/` (figure/, recon_data/ = the two new
volumes, scores/, seed7_check/, experiments_ledger.jsonl with 72 rows; own SHA256SUMS, each copy compared byte for
byte with its source; the other four checksum lists unchanged and still verified, 2026-12-04 PST). PNG sha256:
AF16 5a250862fdd094c5bcbf56f1f5a886916e396f958a4252924a5496d87f2ff673, AF24
f180e840bdd2180412eb0d0a7627c29e78cd2f89452c3bae3f2e12809f6e7dbb.

## Supplement: T1+FLAIR 2x2, coupling tuning stage five, AF16 + AF24 (2026-12-06, user: "Start the "autoresearch" function, which will widen the gap between the "mcgs" and "gs-single" values."; not the record)

Stage five of `ablation_coupling_tune_20261111` (program.md section 13; RESULTS.md section 14). Again only joint-only
settings were tuned, one setting for both acceleration factors. Final keeper K7 = the stage-four keeper +
`--edge_kappa 100` + `--lambda_dtv 0.01` + `loss.lambda_dtv_rev=0.01` (mirrored directional TV, FLAIR guides T1; this
last term is not in source commit 54f8a2a and runs from the patched trainer copy `trainer_s5rev`). New cells:
"MC-GS with regularization" (`tn_t1flair_s5fin_full_vol`, `tn_t1flair24_s5fin_full_vol`) and "MC-GS w/o
regularization" rerun with the K7 joint-only terms (`tn_t1flair_s5fin_noprior`, `tn_t1flair24_s5fin_noprior`); the
two single-GS cells are the runs of the supplements above.

- PSNR margin of MC-GS over single GS, both with regularization (dB, T1 / FLAIR): AF16 +0.137 / +0.070 ->
  +0.230 / +0.141; AF24 +0.158 / +0.093 -> +0.281 / +0.201. Seed-7 check at AF16: +0.227 / +0.140.
- Whole head: MC-GS with regularization best in all four metrics of both contrasts at both acceleration factors.
- Figures `ablation_t1flair_s5_2x2_three_planes_180_124_76` and `ablation_t1flair24_s5_2x2_three_planes_180_124_76`:
  best in 18/18 panel cells at both acceleration factors (stage four: 17/18 at AF16).
- Control (AF16, seed 42 only): single GS with `--lambda_geo` 0.125 instead of the registered 0.10 gains +0.019 /
  +0.023 dB (HFEN worse). Against that control the AF16 margins of K7 are +0.211 / +0.118 dB. The figures and tables
  keep the registered single GS as the comparator.
- The cell "MC-GS w/o regularization" changed meaning: with the cross-contrast directional TVs on it is 3.4-4.8 dB
  above the registered run without regularization (the two command lines differ only in the K7 terms; which of edge_kappa 100 and the two directional TVs carries the gain was not separated).
- Limits: one subject; the setting was chosen on this subject's own reference score; seed 7 and the control at AF16
  only; margins of 0.1-0.3 dB; the last term of K7 needs the patched trainer copy.
- **Figure in use (user decision, recorded 2026-12-09 22:09 PST):** asked whether the stage-four T1+FLAIR 2x2
  figures in use (AF16 + AF24) should be replaced by the stage-five ones, the user answered "Replace it with the
  figure from Stage 5." The T1+FLAIR 2x2 figures to use are now `ablation_t1flair_s5_2x2_three_planes_180_124_76`
  (AF16, 18/18) and `ablation_t1flair24_s5_2x2_three_planes_180_124_76` (AF24, 18/18). The stage-four and untuned
  figures are kept unchanged as history. MC-GS in these figures is K7, including the mirrored directional TV that
  only exists in the patched trainer copy; whether that patch may stay in the recipe is still the user's to decide.
  The designated record of the framework ablation stays the CE figure at the top.
- **Figure in use, display version (user decision, 2026-12-10 PST):** after the user said MC-GS and single GS look
  the same in these figures, the session drew a display version: error maps kept at jet [0, 0.1] (the user: "the
  colorbar range of the [ablation] experiment is 0, 0.1") plus a last column (|Single GS w/ reg - GT| - |MC-GS w/ reg
  - GT|) / max(GT), RdBu [-0.01, +0.01], with the share of head / box pixels where MC-GS has the lower error
  (53.8-57.2 % / 57.4-59.8 %). Asked whether it replaces the stage-five originals, the user answered "yeah". The
  T1+FLAIR 2x2 figures to use are now `ablation_t1flair_s5_2x2_three_planes_180_124_76_err0.1_gain` (AF16) and
  `ablation_t1flair24_s5_2x2_three_planes_180_124_76_err0.1_gain` (AF24): same volumes and panel numbers as the
  originals (checked item by item), only the extra column added. Copy with PDF and record JSON in
  `supplement_2x2_t1flair_stage5/figure_in_use_err0.1_gain/` (own SHA256SUMS, each file compared byte for byte with
  `fig_ablation/`). PNG sha256: AF16 4721c7231b4797cf3c17b7465fb376c1e1fd706c8cab5d7d3617abdc22ff7930, AF24
  aadd385d855ed15850599419730c25e8fcbfede0be23d9b933d9fe5dbdc06199. The originals without the column stay in
  `figure/` as history.

Server: `mcgs_framework_ablation_record_20261203/supplement_2x2_t1flair_stage5/` (figure/, recon_data/ = the four new
volumes, scores/, seed7_check/, control/, experiments_ledger.jsonl with 97 rows, trainer_s5rev_PATCHED.json; own
SHA256SUMS, each copy compared byte for byte with its source; the other checksum lists unchanged and still verified,
2026-12-06 PST). PNG sha256: AF16 f4d5185d27c26c841ade2c4c4d823fb0be5b1d8c256427c33bfad9e76ad2896f, AF24 34f22f41ea450b6ee77cd20174fad31b55c2e2a9098f56846892042d2c9cb3fd.
