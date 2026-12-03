# Pediatric MC-GS tuning loop (autoresearch), started 2026-11-30 18:13 PST

User, 2026-11-30 (session "Children"): "Start Karpathy's autoresearch to perform parameter tuning. The goal is to
improve the metrics and image quality of mcgs compared to the other 11 comparison methods, especially the sagittal
T1W mentioned here." ("here" = the pediatric optimal figure, version 3: on sagittal 174 T1w MC-GS leads the drawn
GS-single by 0.001 dB and is 0.010 dB behind another GS-single run.)

- **Data:** one 16-year-old patient (TSC), T1w + T2*, AF12; topic `Results_20260908/Peds_TSC_MTP_AF12_retro` on amax.
- **Question:** which trainer settings raise the MC-GS (joint T1w + T2*) reconstruction on this exam, above all T1w?
- **Start:** `gs_joint_p5` (stage 5 of September: 9.6M points, union guide x0.5, wavelet 0.06 / 0.10, edge-TV
  0.03 / 0.10, phase TV 0.01 / 0.02, 8000 iterations): T1w 39.003 dB / 0.9693 / HFEN 0.0758, T2* 34.323 / 0.9111 /
  0.1765 (head inside partitions 12..92). Best other arm: T1w 38.993 (GS-single) and 38.998 (a GS-single run that is
  not registered), T1w HFEN 0.0679 (L1-SPIRiT); T2* 34.175 / 0.9052 / 0.1855 (GS-single).
- **Metric (one number): m = T1w head PSNR in the topic's primary region** (`scripts/score_candidate.py`, the gauge
  of the topic's table), seed 42. Two seeds of `gs_joint_p5` differ by 0.003 dB (39.0032 / 39.0006).
- **Watched beside it:** T1w SSIM / HFEN, the three T2* cells, and per slice (the figures' panel gauge, against the
  best other arm of the topic's per-slice record, every GS-single run counted): number of sagittal T1w slices where
  MC-GS is first, their mean margin, and the planes through nodule A (sagittal 172..176).
- **Keep rule:** one change per candidate against the current keeper; kept if m rises by more than 0.010 dB (three
  times the seed spread) and T2* head PSNR does not fall by more than 0.010 dB and no SSIM falls by more than
  0.0005. A kept change goes into `keeper.json`.
- **Stop:** three candidates in a row that are not kept -> stop and ask. Budget 12 trainings. The final keeper gets
  a second seed before it counts.
- **Comparison methods are not touched** (the topic's user rule of 2026-09-16: every registered GS-single counts,
  none receives the joint arm's later levers, no arm is tuned down). Consequence, to be said with every result: a
  gain from a setting that is not specific to joint modelling (learning rates, schedule) is a gain of the tuned
  MC-GS over the registered arms, not evidence for joint modelling, unless GS-single is re-run with it. Whether to
  run that control is the user's decision.
- **Never:** the reference or any ROI as a training input; changes to the evaluators, mask, reference or the
  registered volumes; overwriting a run.
- **Closed directions (September, not repeated):** T1w wavelet 0.03 / 0.12; shared edge-TV 0.03 / 0.06; T1w edge-TV
  0.015; capacity 3.6M / 6.0M / 19.2M (19.2M: T1w 38.924, below 9.6M); rotation_lr 0.008 (+0.005); T1w high-band
  weight 3.0 (-0.07); common edge 5e-4 (T2*-only); phase TV 0.02 / 0.03 on T1w; iterations 6000 / 8000 at the
  standard decay (+0.011 / +0.015); DTV, SGTV, vectorial TV (stage 4).
- **Machine:** trainer `arc/cycle.py` in the server worktree `/data0/congcong/code/GS/mcgs_peds_wt` (branch
  16yo-mtp, 69e9525, clean); one training holds about 39 GB, one job per card; project cap 3 cards for all sessions.
  Launch: `gpu.py run --gpu N -- @python autoresearch/peds_af12_tune_20261130/tune_peds.py --name <n> "--change=..."`.
  Runs are `p6_<name>` in the worktree's `results_arc/`; ledger on the server
  `codex_artifacts/mcgs_peds_af12_tune_20261130/experiments.jsonl`, copy here `experiments.jsonl`.

## Candidates (order = expected information)

1. `c0_control` — `gs_joint_p5` again, unchanged: does the trainer still give 39.003?
2. `g1_gamma99975` — learning-rate decay 0.9995 -> 0.99975 per iteration. At 8000 iterations the standard decay has
   brought every learning rate to 1.8 % of its start; September's "iterations saturate" (4000 -> 8000: +0.015 dB)
   may be the schedule running out, not the model.
3. `s1_scalelr004` — scale_lr 0.002 -> 0.004 (kept on the AF12 plain / enhanced pair and on T1 + T2).
4. `k1_khp18` — T1w high-band data weight 2.2 -> 1.8 (3.0 lost 0.07 dB; the other direction was never run).
5. `d1_diff0` — lambda_diff 0.01 -> 0 (the difference prior between the contrasts; never varied on this line).
6. `q1_kappaq090` — edge-TV kappa quantile 0.85 -> 0.90 on T1w's weight map (edges protected less often).
Later candidates are written here as the results come in.

## Results

Local wall time of one training: about 3 h 10 min (launch to the poll that saw it end, this Mac's clock).

| run | change | T1w PSNR / SSIM / HFEN | T2* PSNR / SSIM / HFEN | sagittal T1w: slices first, mean margin | verdict |
|---|---|---|---|---|---|
| gs_joint_p5 (September) | - | 39.0032 / 0.9693 / 0.0758 | 34.3229 / 0.9111 / 0.1765 | 89 / 226, -0.017 dB | start |
| c0_control | none | 39.0031 / 0.9693 / 0.0758 | 34.3233 / 0.9111 / 0.1765 | 86 / 226, -0.017 dB | reproduces the start (0.0001 dB); single slices move by up to 0.006 dB between the two runs |
| g1_gamma99975 | lr decay 0.9995 -> 0.99975 | 38.9967 / 0.9692 / 0.0760 | 34.3160 / 0.9110 / 0.1767 | 64 / 226, -0.022 dB | worse (-0.006): not kept. The saturation with iterations is not the schedule running out |
| s1_scalelr004 | scale_lr 0.002 -> 0.004 | 39.0080 / 0.9693 / 0.0758 | 34.3217 / 0.9111 / 0.1765 | 100 / 226, -0.011 dB | +0.005 dB, under the 0.010 threshold: not kept (candidate for a combined run) |

Batch 2, launched 2026-12-01 06:39 / 06:40 / 06:48 PST on cards 0 / 1 / 2: `k1_khp18` (T1w high-band data weight
2.2 -> 1.8), `d1_diff0` (lambda_diff 0.01 -> 0), `w1_wavT1_0045` (T1w wavelet 0.06 -> 0.045).
Two candidates in a row are not kept; if none of batch 2 is kept the loop stops by its rule and asks.

Cards, 2026-12-01 07:12 PST: a fourth candidate (`v1_tvvector`, `--tv_vector`: orientation-neutral TV, never run on
this line) was ready for card 3, but cards 3, 5, 6, 7 had just been taken by a job of another project (a language-model
server) and card 4 by the mcgs session motion (39 GB; a second 44 GB training does not fit on an 80 GB card). Nothing
launched; the loop stays on cards 0, 1, 2.

## Decision after batch 2 (written before its results)

- One or more of `k1_khp18`, `d1_diff0`, `w1_wavT1_0045` kept -> the best becomes the keeper; batch 3 = keeper +
  `scale_lr 0.004` (s1 was +0.005 alone), keeper + `--tv_vector`, keeper + edge-TV floor 0.10 -> 0.05
  (`--edge_tv_wfloor 0.05`, never varied: edges keep less residual smoothing).
- None kept -> five non-keepers in a row: the loop STOPS by its rule and asks the user, with these options:
  (a) the never-varied image-quality knobs (`--tv_vector`, edge-TV floor, Charbonnier eps `--tv_eps`);
  (b) one combined run of the small positives (scale_lr 0.004 + any batch-2 change with m > 0);
  (c) end here: on T1w the joint and the single reconstruction are tied within the run-to-run spread, which
      September's analysis explains (the second contrast carries little T1w information, r = 0.57).

## Batch 2 results (all three seen ended 2026-12-01 09:56 PST, local poll)

| run | change | T1w PSNR / SSIM / HFEN | T2* PSNR / SSIM / HFEN | sagittal T1w: slices first, mean margin | verdict |
|---|---|---|---|---|---|
| k1_khp18 | T1w high-band data weight 2.2 -> 1.8 | 38.7823 / 0.9687 / 0.0775 | 34.3254 / 0.9111 / 0.1765 | 0 / 226, -0.261 dB | much worse (-0.221): not kept. With 3.0 (-0.07) the high-band weight 2.2 is an interior optimum: closed |
| d1_diff0 | lambda_diff 0.01 -> 0 | 39.0025 / 0.9693 / 0.0758 | 34.3232 / 0.9111 / 0.1765 | 88 / 226, -0.017 dB | no effect (-0.0006): not kept; the difference prior is inert here: closed |
| **w1_wavT1_0045** | **T1w wavelet 0.06 -> 0.045** | **39.0781 / 0.9694 / 0.0747** | 34.3224 / 0.9112 / 0.1765 | **225 / 226, +0.066 dB** | **KEPT** (+0.075 dB, 25 x the seed spread; T1w SSIM and HFEN better; T2* unchanged) |

w1 per slice, T1w, against the best other arm (every GS-single run counted): transverse first 84 / 96 (was 51),
coronal 202 / 256 (was 95), sagittal 225 / 226 (was 86); the sagittal planes through nodule A, 172..176, now lead by
+0.041 / +0.040 / +0.043 / +0.039 / +0.033 dB (were -0.014 .. +0.002), i.e. 6 to 7 times the run-to-run wobble of a
single slice (0.006 dB). T1w HFEN 0.0747 is still behind L1-SPIRiT (0.0679).

Why September's "interior optimum 0.06" did not hold: it was found at 3.6M points without phase TV; at 9.6M points
with phase TV the T1w channel needs less wavelet smoothing. September's 0.03 is therefore not a closed direction on
the current keeper and is the next candidate.

Fairness, to be said with this result: the T1w wavelet weight is a per-contrast regulariser, not specific to joint
modelling. The registered GS-single runs keep their own settings (topic rule of 2026-09-16); a GS-single T1w run with
wavelet 0.045 might gain too. The gain is "tuned MC-GS over the registered arms", not evidence for joint modelling.

keeper.json since 2026-12-01 09:57 PST: `--set loss.lambda_wav_plain=0.045`.

## Batch 3 (on the keeper)

Cards 0..2 were empty at 18:26 PST but taken by another project's jobs (language-model runs) by the second check
(21:44 PST; this Mac was not running my checks in between); at 21:45 PST all eight cards carry other projects' jobs,
none can take an mcgs job. `launch_queue.py queue.json` (on this Mac) starts the queue as cards become available
(two empty checks 76 s apart before each launch, project cap 5, at most 3 jobs of this loop):
`w2_wavT1_003` (T1w wavelet 0.045 -> 0.03), `s2_scalelr004` (scale_lr 0.002 -> 0.004), `v1_tvvector` (`--tv_vector`).
Next after these: edge-TV floor 0.10 -> 0.05; second seed of the final keeper.

Batch 3 launched by `launch_queue.py` 2026-12-01 22:09 / 22:18 / 22:21 PST: `w2_wavT1_003` card 3, `s2_scalelr004`
card 0, `v1_tvvector` card 1. v1 died at start-up (CUDA out of memory: another project's 64 GB process took card 1
between the second empty check and the data loading) and is relaunched as `v1b_tvvector`.

## Pre-registered chain (written 2026-12-02 00:08 PST, before any batch-3 result)

My session is sometimes not running for hours, so the rest of the loop is scripted (`chain.sh`, `next_batch.py`,
`launch_queue.py`), with these rules fixed now:
1. `v1b_tvvector` is launched (one job; a run that dies of CUDA OOM is relaunched once as `<name>r`).
2. Batch 3 decision against `w1_wavT1_0045` (the keeper's own seed-42 run) with the keep rule above. Best kept
   candidate -> keeper. Batch 4 = (if the best is `w2_wavT1_003`) `w3_wavT1_002` (T1w wavelet 0.02), then the other
   kept batch-3 changes on the new keeper, then from this list in order until 3: `f1_wfloor005` (edge-TV floor 0.05),
   `p1_ptvT1_0005` (T1w phase TV 0.005), `q1_kappaq090` (edge-TV kappa quantile 0.90), `e1_tveps002` (Charbonnier
   eps 0.02), `l1_densitylr003` (density lr 0.03). September's ledger shows none of these values was ever run.
   No batch-3 candidate kept -> three non-keepers in a row: the search stops; only the second seed of `w1` runs.
3. Batch 4 decision the same way -> final keeper (further kept batch-4 changes are listed, not combined: budget 12
   reached). Then the second seed (seed 7) of the final keeper (`z7_<name>`), the 13th training.
4. Report; the loop ends there and waits for the user. Every launch: two empty checks 76 s apart, project cap 5,
   explicit card through gpu.py, and the GPU section of the workspace CLAUDE.md unchanged (hash 42a473a8b75d7f32);
   a changed rules text stops the launches. `touch STOP` in this folder stops them too.
The decision script was checked on the batch 1 + 2 ledger rows: it reproduces my verdicts (w1 kept, the rest not).

Visual check of the keeper (`viz_keeper.py`, figure `figures/viz_p6_w1_wavT1_0045.png`, git-ignored; 2026-12-01
21:52 PST): T1w zoom boxes through nodule A. Slice PSNR candidate / control / best GS-single run: transverse 46
39.882 / 39.814 / 39.773, coronal 166 39.568 / 39.481 / 39.487, sagittal 174 39.355 / 39.308 / 39.312 dB. To the
eye the boxes are indistinguishable from the control (ring of nodule A unchanged, no new grain or ringing); the error
change (candidate - control) is a faint, spread-out blue (small error reductions everywhere), not a local
improvement at an edge. The gain is a small noise/bias reduction, not a visible change of the image.

## Batch 3 results (decided by `next_batch.py` 2026-12-02 03:24 PST, local poll; base = w1 seed 42)

| run | change on w1 | T1w PSNR / SSIM / HFEN | T2* PSNR / SSIM / HFEN | T1w first: tra / cor / sag (sag mean margin) | verdict |
|---|---|---|---|---|---|
| **w2_wavT1_003** | **T1w wavelet 0.045 -> 0.03** | **39.1060 / 0.9692 / 0.0738** | 34.3209 / 0.9112 / 0.1765 | 84/96, 217/256, **226/226** (+0.100) | **KEPT** (+0.028; T1w SSIM -0.0002, inside the rule) |
| s2_scalelr004 | scale_lr 0.002 -> 0.004 | 39.0841 / 0.9694 / 0.0747 | 34.3210 / 0.9111 / 0.1765 | 87/96, 209/256, 226/226 (+0.074) | +0.006, under the threshold: not kept (as on the September config, +0.005): closed |
| v1b_tvvector | `--tv_vector` (orientation-neutral TV) | 39.1585 / 0.9699 / 0.0739 | **34.2519** / 0.9108 / 0.1764 | 89/96, 234/256, 226/226 (+0.139) | T1w +0.080 (largest single gain) but T2* **-0.071**: not kept by the T2* guard. T2* sagittal first falls 215 -> 167 / 222 |

## Batch 4 results (decided 2026-12-02 06:43 PST, local poll; base = w2 seed 42)

| run | change on w2 | T1w PSNR / SSIM / HFEN | T2* PSNR / SSIM / HFEN | T1w first: tra / cor / sag (sag mean margin) | verdict |
|---|---|---|---|---|---|
| w3_wavT1_002 | T1w wavelet 0.03 -> 0.02 | 39.0657 / 0.9687 / 0.0734 | 34.3199 / 0.9112 / 0.1765 | 74/96, 185/256, 192/226 (+0.061) | -0.040: not kept. T1w wavelet optimum near 0.03 (0.045: -0.028, 0.02: -0.040): closed |
| **f1_wfloor005** | **edge-TV weight floor 0.10 -> 0.05** | **39.1359 / 0.9694 / 0.0736** | **34.3282 / 0.9116 / 0.1758** | **90/96, 220/256, 226/226 (+0.130)** | **KEPT** (+0.030; T2* +0.007, both SSIM up). Final keeper of the budget |
| p1_ptvT1_0005 | T1w phase TV 0.01 -> 0.005 | 39.0465 / 0.9687 / 0.0744 | 34.3207 / 0.9111 / 0.1765 | 77/96, 171/256, 219/226 (+0.045) | -0.060: not kept; with September's higher values worse too, 0.01 is an interior optimum: closed |

Final keeper (12 trainings used): `--set loss.lambda_wav_plain=0.03 --edge_tv_wfloor 0.05` on gs_joint_p5.
Against the start (gs_joint_p5 39.0032): T1w +0.133 dB (44 x the seed spread), T1w HFEN 0.0758 -> 0.0736, T2* +0.005.
Per slice, T1w first against the best other arm (every GS-single run counted): transverse 50 -> 90 / 96, coronal
95 -> 220 / 256, sagittal 89 -> 226 / 226 (mean margin -0.017 -> +0.130, smallest +0.034); the planes through nodule A,
sagittal 172..176, lead by +0.060 / +0.035 / +0.054 / +0.060 / +0.053 dB (were -0.013 .. +0.002).
Side effect to report: T2* sagittal slices first 213 -> 202 / 222 (head T2* PSNR still up by 0.007).
Second seed: `z7_f1_wfloor005` launched by the chain 2026-12-02 06:45 PST on card 1 (13th training).

Open lead, outside the budget: `--tv_vector` gives the largest T1w gain of the loop (+0.080 on w1, nodule A +0.09 to
+0.12 dB) but costs T2* 0.07 dB; the trainer applies it to both contrasts. A T1w-only variant would need a code
change in the edge-TV term (not done; the user decides on more trainings).

Visual check of the final keeper (`viz_keeper.py --cand p6_f1_wfloor005`, figure `figures/viz_p6_f1_wfloor005.png`,
git-ignored, sha256 eb34bff7...; 2026-12-02 06:51 PST). Slice PSNR keeper / control / best GS-single run: transverse
46 39.925 / 39.814 / 39.773, coronal 166 39.626 / 39.481 / 39.487, sagittal 174 39.366 / 39.308 / 39.312 dB. To the
eye the zoom boxes still look like the control (nodule A's ring and the ventricle wall unchanged, no new grain or
ringing). Unlike w1, the error change is no longer spread evenly: it is blue mainly along edges (ventricle wall on
transverse 46, around nodule A on coronal 166 and sagittal 174) with a few red pixels beside them, which fits the
change (a lower weight floor smooths less across edges).

## Seed check and end of the loop (chain ended 2026-12-02 09:52 PST, local poll)

`z7_f1_wfloor005` (seed 7 of the final keeper, card 1, local wall time 06:45 -> 09:52 PST): T1w 39.1347 / 0.9693 /
0.0736 (seed 42: 39.1359, difference -0.0012), T2* 34.3260 / 0.9115 / 0.1759 (-0.0022). T1w first per slice:
transverse 90/96, coronal 220/256, sagittal 226/226 (mean margin +0.129, smallest +0.028); nodule A sagittal 172..176
+0.073 / +0.048 / +0.054 / +0.047 / +0.049 dB. T2* sagittal first 200/222. The gain over the start (+0.13 dB) holds at
both seeds; the two seeds differ by about the known spread (0.003 dB).

The loop ends here (budget of 12 trainings + seed check used; 14 ledger rows incl. the OOM start-up failure). Final
setting: gs_joint_p5 + `--set loss.lambda_wav_plain=0.03 --edge_tv_wfloor 0.05`. The registered comparison arms and the
topic record were not changed. Further work is the user's decision: (a) GS-single T1w / T2* runs with the same two
settings (fairness control), (b) a T1w-only `--tv_vector` (code change), (c) stop.
