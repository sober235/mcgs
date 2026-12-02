# Plain-scan / enhanced test set — progress

State of 2026-12-01 22:55 PST (clock of the local Mac; no server time is recorded anywhere).
Session `plain-enhan`. Plan and pipeline: [README.md](README.md).

## 1. Task

User, 2026-11-24: use the plain-scan / enhanced subjects of `/data2/congcong/data/3D/3D_PE_20261119` (on amax) as
test sets for the AF12 study. Order of work confirmed by the user: first a traditional reconstruction gives the
complete image (truth), then the 12-fold downsampling is simulated from it.

Choices made by the user:

| question | choice |
|---|---|
| which subjects | start with the subjects whose multi-coil k-space is readable for both scans |
| MC-GS setting | the tuned final config of `../ce_af12_tune_20261122`, seed 42 |

## 2. Status at a glance

| step | state |
|---|---|
| 0. probe of the data (CPU) | done |
| 1. k-space, prospective mask, coil maps (CPU) | done for all three subjects |
| 2. truth = CS-SENSE of all acquired lines, lambda on held-out lines (GPU) | done for all three subjects |
| 3. AF12 mask + simulated k-space per subject | done for all three (232 x 176: mask identical to the record's AF12 mask; 232 x 190: 3673 points, AF 12.001; truth residual reproduced in all) |
| 4. eleven methods | all three test subjects complete (9003136585, 9002944080, 9000103445): eleven methods in both scans; all GPU work of the study finished 2026-11-29 06:59 PST |
| 5. tables and figures | `tables/table_9003136585.md`, `tables/table_9002944080.md`, `tables/table_9000103445.md` (`subject_table.py`); MC-GS (tuned) first on head PSNR, SSIM, NMSE and HFEN in both scans of all three; per-subject three-plane figure in the record format (section 8g) |
| 6. statistics over subjects | `stats_fig.py`: mean ± SD of head PSNR / SSIM / NMSE per method, n = 3 (section 8d) |
| 7. lesions and subtraction image | lesion found by eye in all three test subjects (section 8e); lesion-region scores, subtraction image and cross-scan leak for the record subject and all three test subjects (section 8f) |

## 3. Subjects

| subject | plain scan | enhanced | grid (x, ky, kz) | coils | acquired points | prospective AF | ACS |
|---|---|---|---|---|---|---|---|
| 9003136585 | 16886147050000 | 16886147050050 | 256 x 232 x 176 | 18 | 7663 | 5.328 | 24 |
| 9002944080 | 16886244540000 | 16886244540050 | 256 x 232 x 176 | 50 | 7663 | 5.328 | 24 |
| 9000103445 | 16884476230000 | 16884476230050 | 256 x 232 x 190 | 42 | 8234 | 5.353 | 24 |
| 9003135093 (record) | 16887049370010 | 16887049370060 | 256 x 232 x 176 | 42 | 7663 | 5.328 | 24 |

- The enhanced series carry `<IsInjection>1</IsInjection>` in `scanparam.xml`; plain scan and enhanced share one
  prospective mask in every subject.
- The record subject is the one MC-GS was tuned on. It is reported apart from the three test subjects.
- Not usable yet (UIH `.raw` only, or only one scan converted to cfl; no UIH reader was found on the server):
  9003065128, 9003122771, 9003128786, 9003141620, 9003145528, 9003137160, 9003137288.

## 4. Checks before the reconstruction

| check | result | consequence |
|---|---|---|
| zero-filled images (`probe/probe_<subject>.png`) | normal anatomy and orientation in all three | data usable |
| k-space peak along the readout | index 126 of 256 in all three, and also 126 in the record subject | same convention as the record, nothing to correct |
| 9000103445: `Echo_1` vs `rawdata_T1_turmor` | identical up to a factor sqrt(2) (relative difference after scaling below 1e-5) | `rawdata_T1_turmor` is used |
| house ESPIRiT (`bart ecalib -t 0.001 -c 0.0 -r 24 -m 1`) on the record's plain-scan k-space vs the record's maps | per-voxel agreement in the head: median 0.99999, 5th percentile 0.9993 | the house recipe stands in for the record's maps |
| support of the record's maps | zero outside 61.2 % of the volume; an eigenvalue threshold of 0.8 (BART's default crop) gives Dice 0.989, not an exact match | new subjects' maps are cropped at eigenvalue 0.8 (decision of this session, not of the user) |

## 5. Preparation (step 1)

`prep_cases.py` writes, for each subject and scan,
`codex_artifacts/mcgs_ce_prepost_testset_20261124/subjects/<subject>/work_<pre|post>/`:

| file | content |
|---|---|
| `ksp_full.npy` | (coil, x, ky, kz) complex64, the source cfl, exact zeros off the acquired points |
| `mask2d.npy` | (x, ky, kz) float32, the prospective mask repeated along the readout |
| `csm.npy` | ESPIRiT maps, uncropped |
| `ev.npy` | ESPIRiT eigenvalue map (used for the crop) |
| `prep.json` | source, shapes, points, AF, ACS, readout peak, sha256 of the files |

A complete directory is skipped, an incomplete one is an error, nothing is overwritten.

## 6. Truth (step 2)

`truth_cssense.py` runs the record subject's own code (`Results_20260908/CE_pre_post_contrast/scripts`:
`ce_tv_sense.py`, `ce_common.py`) from a per-subject copy in which one line (the topic path) is changed.

| item | rule |
|---|---|
| solver | CS-SENSE, ADMM, 200 outer iterations, 8 CG steps, mu 0.1, Tikhonov 0.01 |
| normalisation | P99.9 of the zero-filled SENSE combine of this subject's scan |
| lambda | per scan: lowest residual on 5 % held-out acquired lines (95 / 5 split, seed 0) over 2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3; a minimum on an end of the range extends it by a factor 2 (at most 3 times); then a refit on all lines |
| coil maps | house ESPIRiT, cropped at eigenvalue 0.8 |

No truth or other reference enters the lambda choice.

Result for 9003136585 (job `j-20261126T092259-9993259a`, card 4):

| scan | 2.5e-4 | 5e-4 | 1e-3 | 2e-3 | 4e-3 | chosen lambda | k-space residual after the refit on all lines |
|---|---|---|---|---|---|---|---|
| plain scan | 0.23968 | 0.23492 | 0.23058 | **0.22856** | 0.23170 | 0.002 | 0.12767 |
| enhanced | 0.23222 | 0.22849 | **0.22566** | 0.22585 | 0.23316 | 0.001 | 0.11670 |

(columns 2.5e-4 ... 4e-3: residual on the held-out lines). Both minima lie inside the range, so no extension was
needed. Maps kept after the crop: 61.0 % (plain scan) and 58.3 % (enhanced) of the volume.

All three subjects (card 4, one job each):

| subject | job | lambda plain scan / enhanced | k-space residual after the refit, plain scan / enhanced | note |
|---|---|---|---|---|
| 9003136585 | `j-20261126T092259-9993259a` | 0.002 / 0.001 | 0.12767 / 0.11670 | minima inside the range |
| 9002944080 | `j-20261126T100150-3456372d` | 0.004 / 0.004 | 0.20783 / 0.20562 | minimum on the upper end, range extended to 0.008, 0.004 stays the minimum |
| 9000103445 | `j-20261126T113155-ab2a2ad5` | 0.002 / 0.002 | 0.17402 / 0.13998 | minima inside the range |

Truths viewed by eye (`view_truth.py`, three central planes of plain scan, enhanced and difference):

- 9003136585: clean; an enhancing lesion behind the cerebellum.
- 9000103445: clean, fine cortical and cerebellar detail; sinus and meningeal enhancement; no obvious enhancing lesion
  in the central planes; a small wrapped region at the top left of the sagittal plane.
- 9002944080: normal anatomy and clear enhancement, but visibly smoother than the other two (larger lambda, higher
  residual: noisier acquisition). A bright wrapped region outside the head in the upper-left corner of the sagittal
  plane, in both scans. Caveat for the scores: a smooth truth favours smooth methods on this subject; whether the
  wrapped region falls inside the head mask is checked when the scores are made.

## 7. Next steps

1. `subject_topic.py` per subject: AF12 Poisson-disc mask by the September generator (seed 0, ACS 24 x 24; on the
   232 x 176 plane it must reproduce the record's AF12 mask bit for bit, 3403 points; 232 x 190 gets 3673 points),
   simulated k-space by the September simulator (noise level from the residual on the prospective mask, seeds
   100 / 200, gate: scale 1 and the truth run's residual reproduced), byte copies of the AF12 topic's method
   scripts, trainer configs with only paths and names replaced.
2. Eleven methods with the frozen settings of the AF12 topic (`run_subject.py`: the AF12 study's own `run_af12.py` and
   `af12_cmp_support.py` with only the topic path, grid, names and output folder replaced; 3D-DIP / 3D-INR = the
   output-support versions of the optimal figure); MC-GS = tuned final config, seed 42, stored as `gs_joint_tuned`;
   MC-GS with the registered recipe is kept beside it.
3. Head-masked PSNR / SSIM / NMSE / HFEN against the truth; table and figure per subject.

## 8. Results: 9003136585 at AF12 (all eleven methods)

Head-masked scores against the subject's truth, PSNR (dB) / SSIM / NMSE. Classical methods: best lambda of the frozen
grid by head PSNR, as in the AF12 study (all optima lie inside the grids). One seed (42) for the Gaussian models.

| method | plain scan | enhanced |
|---|---|---|
| ZF | 23.922 / 0.6673 | 25.811 / 0.6532 |
| CG-SENSE | 30.685 / 0.8389 | 32.948 / 0.8726 |
| CS-SENSE | 33.150 / 0.9149 (lambda 0.001) | 35.356 / 0.9267 (lambda 0.0007) |
| Joint SENSE | 33.094 / 0.9136 (lambda 0.0014) | 35.189 / 0.9238 (lambda 0.001) |
| L1-SPIRiT (kernel 5) | 32.839 / 0.9040 (lambda 0.002) | 35.243 / 0.9176 (lambda 0.001) |
| ZS-SSDU | 33.370 / 0.9248 / 0.01063 | 34.446 / 0.9276 / 0.01576 |
| MC-INR | 29.037 / 0.7591 / 0.02882 | 31.634 / 0.8048 / 0.03010 |
| GS-single | 34.528 / 0.9303 / 0.00814 | 36.677 / 0.9415 / 0.00942 |
| MC-GS, registered recipe | 34.701 / 0.9331 / 0.00782 | 36.864 / 0.9438 / 0.00903 |
| **MC-GS, tuned final config** | **34.824 / 0.9356 / 0.00760** | **37.038 / 0.9459 / 0.00867** |
| 3D-DIP (support version) | 30.815 / 0.8880 / 0.01914 | 32.475 / 0.8734 / 0.02480 |
| 3D-INR (support version) | 33.520 / 0.9180 / 0.01027 | 35.556 / 0.9267 / 0.01220 |

- MC-GS (tuned) is first on PSNR, SSIM and NMSE in both scans among all eleven methods; over GS-single
  +0.30 dB (plain scan) and +0.36 dB (enhanced); over the registered recipe +0.12 / +0.17 dB.
- MC-INR is below CG-SENSE on this subject; not yet compared with its level on the record subject.
- Full table with NMSE and HFEN: [tables/table_9003136585.md](tables/table_9003136585.md). MC-GS (tuned) is first on
  all four head metrics in both scans (HFEN: second is 3D-INR with support). The figure is still to be made.

## 8b. Results: 9002944080 at AF12 (all eleven methods)

Full table: [tables/table_9002944080.md](tables/table_9002944080.md). Head PSNR (dB) / SSIM:

| method | plain scan | enhanced |
|---|---|---|
| CS-SENSE | 35.781 / 0.9378 | 35.157 / 0.9286 |
| ZS-SSDU | 35.235 / 0.9316 | 35.333 / 0.9323 |
| 3D-INR (support version) | 35.803 / 0.9353 | 35.226 / 0.9291 |
| GS-single | 36.588 / 0.9407 | 36.222 / 0.9384 |
| MC-GS, registered recipe | 36.841 / 0.9448 | 36.398 / 0.9412 |
| MC-GS, tuned final config | 36.788 / 0.9447 | 36.340 / 0.9408 |

- MC-GS (tuned) is first among the eleven methods on head PSNR, SSIM, NMSE and HFEN in both scans; over GS-single
  +0.20 dB (plain scan) and +0.12 dB (enhanced).
- The tuned config does NOT improve on the registered recipe here: -0.05 dB (plain scan) and -0.06 dB (enhanced) in
  PSNR, SSIM and NMSE slightly worse, HFEN better. On 9003136585 it was +0.12 / +0.17 dB. One seed each.
- Joint SENSE: optimum on the upper grid end (0.002), one extension step (0.0028) was lower; 0.002 stands.

## 8b2. Results: 9000103445 at AF12 (all eleven methods)

Full table: [tables/table_9000103445.md](tables/table_9000103445.md). Head PSNR (dB) / SSIM:

| method | plain scan | enhanced |
|---|---|---|
| CS-SENSE | 35.026 / 0.9347 (lambda 0.001) | 35.902 / 0.9419 (lambda 0.0007) |
| Joint SENSE | 34.929 / 0.9307 (lambda 0.001) | 35.693 / 0.9388 (lambda 0.001) |
| L1-SPIRiT (kernel 5) | 34.584 / 0.9195 (lambda 0.001) | 35.856 / 0.9382 (lambda 0.001) |
| ZS-SSDU | 34.428 / 0.9394 | 35.102 / 0.9460 |
| 3D-DIP (support version) | 31.393 / 0.8940 | 31.966 / 0.8872 |
| 3D-INR (support version) | 34.618 / 0.9266 | 35.518 / 0.9368 |
| MC-INR | 31.048 / 0.8127 | 32.256 / 0.8430 |
| GS-single | 36.239 / 0.9466 | 37.153 / 0.9546 |
| MC-GS, registered recipe | 36.301 / 0.9479 | 37.280 / 0.9562 |
| **MC-GS, tuned final config** | **36.502 / 0.9503** | **37.641 / 0.9595** |

- MC-GS (tuned) is first among the eleven methods on head PSNR, SSIM, NMSE and HFEN in both scans; over GS-single
  +0.26 dB (plain scan) and +0.49 dB (enhanced); over the registered recipe +0.20 / +0.36 dB.
- All swept optima lie inside the grids (no grid-end flag). One seed (42).
- How it was run: section 10. The chain job reports exit 1 for this subject only because its two 3D-DIP / 3D-INR
  stages met methods that a parallel job of this study had already started (`refusing to overwrite`, the script's own
  guard); every method has exactly one result, written by the job that started it.

## 8c. Head mask and wrapped tissue (`view_headmask.py`)

The scorer's head mask (`diag_artefact.headonly.head_mask`, unchanged) is a foreground mask of the truth. Share of the
volume inside it (plain scan / enhanced): 9003136585 0.398 / 0.404, 9000103445 0.482 / 0.487, 9002944080
0.538 / 0.549. In 9002944080 the bright wrapped tissue at the volume's edges (seen in the
truth picture) lies INSIDE the mask, so the "head" scores of this subject include it. It is acquired signal (present in
the k-space of both scans), the same for every method, and the evaluator is the study's fixed one, so nothing is
changed; the scores of this subject are therefore less purely "brain" than those of the others. A brain-only score
would need a new mask and is not part of the fixed evaluation.

## 8d. Statistics over the test subjects (`stats_fig.py`)

Asked by the user on 2026-11-28: a figure of the statistical table, PSNR ± SD, SSIM ± SD, NMSE ± SD. `stats_fig.py`
reads `tables/table_<subject>.json` (nothing is rescored), takes only subjects whose eleven methods are complete in
both scans, and draws mean ± sample SD over subjects (ddof 1) per method and scan, every subject as a dot. The record
subject is left out (MC-GS was tuned on it). Output on the server: `<OUT>/stats/stats_methods.png` / `.pdf` (600 dpi,
183 mm), numbers in `stats/stats_methods.md` / `.json` here. State: n = 3 (9003136585, 9002944080, 9000103445),
redrawn 2026-11-29. One figure per scan as well (`stats_fig.py --split`, 2026-12-02): `<OUT>/stats/stats_methods_plain.png`
and `stats_methods_enhanced.png` (+ `.pdf`), same numbers and the same y-axes as the two-scan figure, which stays
unchanged.

Table figure (user, 2026-12-02: draw it like the statistics figure of the different acceleration factors, table with
charts on the right; `stats_table_fig.py --save`): a = one block per metric (PSNR, SSIM, NMSE %), 11 methods x plain
scan | enhanced, mean ± s.d. over the 3 test subjects, best mean in bold (MC-GS in 6 of 6 columns); b = beside each block,
MC-GS, GS-single and the best of the nine other methods (CS-SENSE for PSNR and NMSE, ZS-SSDU for SSIM, both scans), and
below it the paired gain of MC-GS over GS-single. Gate: every mean and s.d. equals `stats_methods.json` (difference 0).
Server: `<OUT>/stats/stats_table_mean_sd.png` (sha256 f41078eb…) / `.pdf`; numbers and legend here in
`stats/stats_table_mean_sd.csv`, `_gain_vs_gs_single.csv`, `_legend.txt`.

| paired gain of MC-GS over GS-single (mean ± s.d., n = 3) | PSNR (dB) | SSIM | NMSE (% points) |
|---|---|---|---|
| plain scan | +0.25 ± 0.05 | +0.0043 ± 0.0008 | −0.046 ± 0.009 |
| enhanced | +0.32 ± 0.19 | +0.0039 ± 0.0013 | −0.060 ± 0.031 |

| | plain scan: PSNR (dB) / SSIM / NMSE | enhanced: PSNR (dB) / SSIM / NMSE |
|---|---|---|
| MC-GS | 36.04 ± 1.06 / 0.9435 ± 0.0074 / 0.00765 ± 0.00013 | 37.01 ± 0.65 / 0.9487 ± 0.0097 / 0.00804 ± 0.00113 |
| GS-single | 35.78 ± 1.10 / 0.9392 ± 0.0082 / 0.00811 ± 0.00019 | 36.68 ± 0.47 / 0.9448 ± 0.0086 / 0.00863 ± 0.00098 |
| CS-SENSE | 34.65 ± 1.35 / 0.9291 ± 0.0124 / 0.01055 ± 0.00090 | 35.47 ± 0.39 / 0.9324 ± 0.0083 / 0.01142 ± 0.00136 |
| 3D-INR | 34.65 ± 1.14 / 0.9266 ± 0.0086 / 0.01058 ± 0.00131 | 35.43 ± 0.18 / 0.9309 ± 0.0053 / 0.01148 ± 0.00064 |
| ZS-SSDU | 34.34 ± 0.94 / 0.9319 ± 0.0073 / 0.01132 ± 0.00108 | 34.96 ± 0.46 / 0.9353 ± 0.0095 / 0.01294 ± 0.00250 |

- MC-GS has the best mean in all six columns and is first inside every subject in all six (18 of 18).
- The spread between subjects (SD about 1.1 dB in the plain scan) is far larger than the gap between the means of
  MC-GS and GS-single, so the error bars of the two overlap; the comparison that carries the result is the paired
  one: MC-GS minus GS-single per subject = +0.30 / +0.20 / +0.26 dB in the plain scan (mean +0.25, SD 0.05) and
  +0.36 / +0.12 / +0.49 dB in the enhanced scan (mean +0.32, SD 0.19), positive in 3 of 3 for PSNR, SSIM and NMSE.
- Three subjects and one seed: no significance test is given, the numbers are descriptive.

## 8e. Lesions in the test subjects (`lesion_find.py`, `lesion_roi.py`)

There is no annotation or report for these exams. `lesion_find.py` (truth volumes only) brings the two scans to one
gauge (reference level = 75th percentile of the truth in the inner region of the head), draws transverse montages of
plain scan, enhanced scan and their difference D, and lists enhancing blobs. Found by eye on the montages
(2026-11-28); not a diagnosis, to be confirmed by the user:

| subject | what is seen | seed (S-I, A-P, L-R) | region written by `lesion_roi.py` |
|---|---|---|---|
| 9003136585 | strongly and homogeneously enhancing mass at the posterior midline, with a dark rim of oedema | 174, 188, 79 | D > 1.0 around the seed: 22 398 voxels (about 22 mL), mean D 3.03 |
| 9002944080 | large T1-dark lesion in the frontal lobe, no visible enhancement | 160, 71, 125 | dark core (smoothed plain scan 0.30 to 0.42): 20 725 voxels, mean D -0.01 |
| 9000103445 | T1-dark lesion beside the falx in the frontal lobe, no visible enhancement | 188, 93, 100 | dark core (0.30 to 0.48): 10 765 voxels, mean D 0.09 |
| record (9003135093) | T1-dark lesion with a weakly enhancing rim (record study) | 201, 131, 48 | the record study's lesion core (`enhance_rois_cssense.npz`) |

So one of the three test subjects has an enhancing lesion; the other two (and the record subject) are T1-dark lesions
that hardly enhance. The two T1-dark regions are the dark CORE, not the full extent (thresholds chosen on the
`--explore` pictures; the receive field is darker in front, so the level differs per subject). Alignment of the two
scans (phase correlation): at most 0.22 voxel (9002944080, A-P). Raw bright-tissue level, enhanced / plain: 1.03 to
1.10, so the subtraction uses the reference gauge, not raw units. Regions: `<OUT>/subjects/<subject>/lesion/`.

## 8f. Lesion fidelity and the subtraction image (`lesion_subtraction.py`)

Question: is the lesion kept, is its enhancement kept, and does the joint model carry signal from one scan into the
other? The saved volumes of the tables are read (gate: the head PSNR recomputed from each volume equals its table
value within 0.01 dB; passed for 18 + 24 + 24 + 24 volumes). Definitions are in the script's header: lesion region LR =
lesion + 8 voxels around it; D = enhanced / ref - plain / ref (unit: the bright-tissue level); E = strongly enhancing
voxels of the head (smoothed truth D > 0.5: vessels, sinuses, enhancing tumour); leak into the plain scan = mean
plain-scan error on E / mean truth D on E; GS-single (two separate reconstructions) is the no-coupling control.

MC-GS (tuned) against GS-single and the best of the other nine, and its rank among the eleven:

| subject | lesion | LR PSNR plain / enhanced (dB): MC-GS, GS-single, best other | rank | D-RMSE in LR (%): MC-GS, GS-single, best other | rank |
|---|---|---|---|---|---|
| record (development case) | T1-dark | 40.46 / 43.87, 39.74 / 43.00, CS-SENSE 40.07 / 42.71 | 1 / 1 | 5.86, 6.39, CS-SENSE 6.06 | 1 |
| 9003136585 | enhancing mass | 36.13 / 36.54, 35.90 / 36.27, ZS-SSDU 35.33 / 3D-INR 35.26 | 1 / 1 | 13.44, 13.77, 3D-INR 15.39 | 1 |
| 9002944080 | T1-dark | 41.27 / 40.72, 40.62 / 40.45, 3D-DIP 42.56 / 41.02 | 5 / 5 | 8.11, 8.48, Joint SENSE 6.62 | 5 |
| 9000103445 | T1-dark | 40.98 / 42.15, 40.61 / 41.60, 3D-DIP 40.64 / ZS-SSDU 40.72 | 1 / 1 | 6.81, 7.21, CS-SENSE 7.42 | 1 |

Cross-scan leak and enhancement (truth: recovery 100 %, leak 0 %):

| subject | recovery of the enhancement on E (%): MC-GS / GS-single | leak into the plain scan (%): MC-GS / GS-single | loss in the enhanced scan (%): MC-GS / GS-single | mean D in the lesion (%): truth / MC-GS / GS-single |
|---|---|---|---|---|
| record (development case) | 97.3 / 97.2 | -1.1 / -1.6 | -3.8 / -4.4 | 2.0 / 1.6 / 1.5 |
| 9003136585 | 96.9 / 96.7 | -0.8 / -1.4 | -3.9 / -4.7 | 315.8 / 314.7 / 314.5 |
| 9002944080 | 96.9 / 96.9 | -0.6 / -1.3 | -3.7 / -4.4 | -0.9 / -0.8 / -1.0 |
| 9000103445 | 98.0 / 97.9 | -1.2 / -1.7 | -3.1 / -3.8 | 8.3 / 8.2 / 8.2 |

Reading (four cases: the record subject and the three test subjects):
- No sign of enhancement being carried into the plain scan: on the strongly enhancing voxels the plain scan of MC-GS
  is off by -0.6 to -1.2 % of the true enhancement, closer to zero than GS-single in every case (-1.3 to -1.7 %). If
  the whole difference to GS-single were counted as leak, it would be 0.5 to 0.7 % of the enhancement.
- The enhancement is not weakened by the coupling: MC-GS loses 3.1 to 3.9 % in the enhanced scan, GS-single 3.8 to
  4.7 %; the enhancing mass keeps 99.6 % of its mean enhancement (314.7 of 315.8), and the non-enhancing lesions stay
  non-enhancing (2.0 -> 1.6, -0.9 -> -0.8, 8.3 -> 8.2).
- Lesion-region image quality: first of eleven in the record subject, in 9003136585 and in 9000103445 (PSNR, SSIM
  and NMSE of both scans, and the subtraction error), but only FIFTH in 9002944080 (behind 3D-DIP, Joint SENSE,
  CS-SENSE and 3D-INR by up to 1.3 dB in the plain scan), although MC-GS is first on the whole head there. That
  lesion lies in the dark frontal part of the receive field, where the image is noise-dominated: the smoothing
  methods score higher there and the two GS reconstructions show grain. Caveat for this comparison: the truth is
  itself a CS-SENSE reconstruction, so in low-signal regions its texture is nearest to the CS-type methods.
- One seed (42) per subject; four cases, one of them the development case; only one case (9003136585) has a
  clearly enhancing lesion.

Figures (one transverse plane through the lesion, truth + eleven methods; rows: plain scan, enhanced, subtraction,
subtraction error; 600 dpi PNG and PDF): `<OUT>/lesion_analysis/sub_<subject>.png`. Tables and numbers:
`lesion/lesion_<subject>.md` / `.json`, `lesion/lesion_summary.md`.

Paper-format figure of the enhancing-mass case (asked by the user on 2026-11-30; `fig_subtraction_paper.py
--subject 9003136585 --shift_y -6`): a = reference whole plane (plain scan, enhanced, subtraction) with the box;
b = the box for the reference and the eleven methods (plain scan, enhanced, subtraction, subtraction error; PSNR and
SSIM of the lesion region on the weighted panels; arrows on the lesion rim, same place in every weighted panel;
bottom-left cell = lesion and lesion region); c = RMSE of the subtraction in the lesion region per method; d = bias
of the mean lesion enhancement per method. The bars are recomputed from the volumes and gated against
`lesion_9003136585.json`. Server: `<OUT>/lesion_analysis/paper/sub_paper_9003136585.png` / `.pdf` (600 dpi, 183 x
88 mm), with the drawn planes (`_data.npz`); legend and record: `lesion/sub_paper_9003136585_legend.txt`,
`_record.json`. The other three cases are not drawn in this format; their numbers stay in the tables above
(9002944080 and 9000103445 are test subjects and are part of the statistics of section 8d; the record subject is
not, MC-GS was tuned on it).

## 8g. Per-subject figure in the record format (`fig_testset_prepost.py`)

Step 5 of the README ("per-subject table and figure"), drawn 2026-12-01 22:55 PST. One figure per test subject, in
the format of the designated plain-scan / enhanced figure of the AF12 study (the clinical-verification figure,
`../ce_af16_lesion_figs_20261107/fig_lesion_plane_prepost.py` in topic mode, the same script file): truth + ZF +
nine methods + MC-GS (tuned, seed 42) in columns; rows = transverse, coronal and sagittal plane through the lesion
centre of section 8e, plain scan and enhanced; under each image row the magnified box (image | error map, inferno
[0, 0.08] of max GT) and, in the GT column, the box of the truth and the sampling mask of that plane; slice PSNR /
SSIM / NMSE in every panel. 3D-DIP and 3D-INR are the support versions, as in the tables.

`fig_testset_prepost.py` does not change that script file; it reads it, applies 17 text replacements (each must
occur exactly once, otherwise it stops) and runs the result. Differences from the record figure:

| point | record figure | test-subject figure |
|---|---|---|
| mask | AF12 mask of the record topic | the subject's own AF12 mask (`sim/mask/mask_af12_3d.h5`) |
| method settings | `logs/summary.json` | the subject's table (`tables/table_<s>.json`); a gate stops the run unless all 22 drawn volumes reproduce their table head PSNR within 0.01 dB |
| lesion | lesion core of the record topic | the lesion region of section 8e (`lesion_roi.npz`) |
| arrow | one rim point per row | one rim point per plane, the same in plain scan and enhanced: largest summed gap (median error of the other nine methods minus MC-GS) over both scans; patient-figure rule of 2026-11-29 |
| box | 48 voxels | 64 voxels (the lesions are 35 to 57 voxels across) |
| magnified image window | row window (slice P99.9) | the same, except a box where more than 2 % of the lesion pixels of the truth are above the row window: there P99.7 of those pixels (only the three enhanced boxes of 9003136585, 1.48 to 2.93 x the row window; otherwise the mass is a flat white patch); the caption names them |

Result: all 66 panel numbers of every plane match the evaluator. MC-GS has the best panel value in 53 of 54
(subject, plane, scan, metric) cells. The exception is coronal 72 of 9002944080, plain scan, SSIM: CS-SENSE 0.9360,
MC-GS 0.9332. MC-GS keeps the best PSNR and NMSE in that panel.

MC-GS margin over the second-best method, slice PSNR (dB):

| subject | plane | plain | enhanced |
|---|---|---|---|
| 9003136585 | transverse 178 | +0.37 | +0.42 |
| | coronal 194 | +0.20 | +0.32 |
| | sagittal 78 | +0.35 | +0.33 |
| 9002944080 | transverse 162 | +0.21 | +0.11 |
| | coronal 72 | +0.17 | +0.07 |
| | sagittal 116 | +0.23 | +0.17 |
| 9000103445 | transverse 188 | +0.31 | +0.54 |
| | coronal 94 | +0.30 | +0.46 |
| | sagittal 94 | +0.30 | +0.45 |

The rim gap at the arrow is positive in every row. In 9002944080 the error of fewer of the nine methods is above
MC-GS there (5 or 6 of 9 in some rows), in line with its lesion-region rank 5 of section 8f.

Files: server `<OUT>/figures_record_format/<s>/v3/` (600 dpi PNG and PDF, preview, drawn planes `_data.npz`, the
patched script as run, the record). The record of each figure is kept here as
`figures_record/record_<s>_three.json`. Two earlier drafts are superseded and kept on the server: the files directly
in `<s>/` (no own window for the enhancing mass) and `<s>/v2/` (own window decided on the whole box, which also
brightened plain-scan boxes because of the skull). The panel numbers and arrows are the same in all three.

PNG sha256 (first 16 hex digits): 9003136585 `6fa4d2147cac0144`, 9002944080 `62d21c1c9547c4cf`, 9000103445
`4df30c31ba12b1f1`.

## 9. Server power-off announced on 2026-11-27, and how to resume

Update 2026-11-27 11:35 PST: the server was still on; the job finished 9003136585 completely, built the topic of
9002944080 and started its 51-job worker. The text below was written at 06:20 PST; its resume steps hold with
"9003136585 complete" (its support results exist, so that stage is skipped).

The user powers the GPU server off. Job `j-20261127T034454-326e0b09` (card 3, `chain.py`, started 2026-11-26 19:44 PST,
local clock) was inside `--support pre` of 9003136585 (3D-DIP, about iteration 9200 of 12000) when this was written;
the power-off ends it there.

On disk on the server (`codex_artifacts/mcgs_ce_prepost_testset_20261124/subjects/`):

| subject | work, truth | AF12 topic | worker (51 jobs) | tuned MC-GS | support DIP / INR |
|---|---|---|---|---|---|
| 9003136585 | done | done | done, all exit 0 | done (`gs_joint_tuned`) | pre: 3D-DIP interrupted; rest not started |
| 9002944080 | done | not started | - | - | - |
| 9000103445 | done | not started | - | - | - |

Resume after power-on:

1. Check that the server paths and the GSTMI Python are back; count the project's cards (cap 3), two empty checks.
2. Look at `subjects/9003136585/cmp_support/` for partial files of the interrupted 3D-DIP run before relaunching
   (`run_subject.py --support` skips a scan only when both `logs/record_dip_<scan>.json` and
   `logs/record_inr_<scan>.json` exist; how the ported `af12_cmp_support.py` treats a partial run has not been tested).
3. Relaunch the same command:
   `gpu.py run --gpu ID -- @python autoresearch/ce_prepost_testset_20261124/chain.py --subjects 9003136585,9002944080,9000103445 --csm_crop 0.8`.
   An existing topic is only verified; the tuned run is skipped when its score and volumes exist. Whether the worker
   skips its 51 finished jobs on a rerun was not tested on these topics: watch the first lines of the log.
4. Then tables and figures per subject; check on 9002944080 whether the wrapped region lies inside the head mask.

### Suspension, 2026-11-27 19:10 PST

The user suspended the task at about 19:05 PST: the server seems to have lost power. Two SSH checks (port 2222) at
19:07 and 19:09 PST timed out. Nothing is launched until the user says so.

Last state seen from here, 17:01 PST (local clock), job `j-20261127T034454-326e0b09`, subject 9002944080:
8 of the worker's 51 jobs had ended with exit 0 (ZF and CG-SENSE of both scans, MC-GS with the registered recipe,
GS-single of both scans, ZS-SSDU of both scans, CS-SENSE plain scan lambda 2.5e-4); the CS-SENSE grid was running.
What ended between 17:01 PST and the loss of power is not known and has to be read from the topic's `logs/` after
power-on.

Interim head PSNR / SSIM of 9002944080 read at 17:01 PST (not a table of record):

| method | plain scan | enhanced |
|---|---|---|
| ZF | - | 26.026 / 0.6955 |
| CG-SENSE | - | 32.199 / 0.8411 |
| ZS-SSDU | 35.235 / 0.9316 | 35.333 / 0.9323 |
| GS-single | 36.588 / 0.9407 | 36.222 / 0.9384 |
| MC-GS, registered recipe | - | 36.398 / 0.9412 |

After power-on, before the relaunch of step 3 above: check the files of the job that was running when the power
went (a half-written result of a classical run, or a trainer folder without a score), and that the three finished
blocks are intact (`subjects/9003136585` complete; truths of all three subjects; topic of 9002944080).

### Resumption, 2026-11-28 05:42 PST

The user said to continue; the server was back. Checks before the relaunch:

| check | result |
|---|---|
| saved files open and are complete (all of `subjects/`: 197 npy, 5 npz, 10 h5, 239 json; npz of 9002944080 CRC-tested; its trainer outputs) | no damaged file |
| output of the job that was running when the power went (Joint SENSE lambda 0.002 of 9002944080) | only a short log and its claim; no result file, no partial volume |
| cards | no compute process on any card in two checks; the project held none |

Relaunch with the same command: job `j-20261128T134216-fb611315`, card 3. As seen in its log, a rerun is safe:
9003136585 was skipped completely (51 worker jobs, tuned MC-GS, both support stages), the topic of 9002944080 was
only verified, its 25 finished jobs were skipped, and the interrupted job was reclaimed and started again.

## 10. GPU use

Rule of 2026-11-25 20:06 PST (user, workspace `CLAUDE.md`): all mcgs sessions together hold at most 3 amax cards, and
a card that already carries a task gets no further job. The sessions queued by waiting time; this study holds one
card and runs its jobs there one after another (truth: card 4; steps 3 and 4: card 3).

Temporary rule of 2026-11-28 21:37 PST (user, workspace `CLAUDE.md`): at most 6 cards until the user ends it. motion
kept one card and released its second share; multi-part took cards 5 and 6. Since 21:45 PST this study runs
9000103445 on three cards (project total 6 of 6): card 3 = the chain job (`j-20261128T134216-fb611315`, worker),
card 7 = a second worker of the same queue (`j-20261129T054432-f98b0455`; jobs are claimed one by one, so two workers
do not collide), card 0 = `run_subject.py --rest` (`j-20261129T054524-b5e75f68`: tuned MC-GS, then 3D-DIP / 3D-INR
of both scans; the chain job skips these stages when it finds them finished). If the chain's worker stage ends
while the second worker still runs a grid-edge job, the table is made only after both have ended.

Hand-over, 2026-11-28 22:20 to 23:50 PST: diff-mask had 54 trainings waiting (four active studies, cap 6), so this
study went back to two cards. `stop_at_boundary.py` (CPU job `j-20261129T062039-1058d153`) waited for the running
job of the card-7 worker (ZS-SSDU plain scan, exit 0, result kept) and then ended that worker; card 7 was empty at
about 23:50 PST and went to multi-part / diff-mask. The job the worker had started in that second was ended with it
(its claim is taken over by the card-3 worker). State 23:52 PST: card 3 = chain worker in the CS-SENSE grid of the
enhanced scan; card 0 = tuned MC-GS done (head PSNR 36.502 / 37.641, SSIM 0.9503 / 0.9595; registered recipe
enhanced 37.280 / 0.9562), 3D-DIP / 3D-INR running.

End of the GPU work, 2026-11-29: the card-0 job finished the tuned MC-GS and the plain-scan 3D-DIP / 3D-INR and was
released (empty at 05:21 PST). The chain's worker finished its queue; its own support stages then met the methods
the card-0 job had started and stopped with `refusing to overwrite` (exit 1, nothing overwritten), and it ran the
enhanced-scan 3D-DIP on card 3. The enhanced-scan 3D-INR ran beside it on card 4
(`j-20261129T132532-3ab0fdde`, `run_subject.py --support post inr`, launched 05:25 PST after two checks; card
agreed with diff-mask). Both ended by 06:59 PST; since then this study holds no card.
New rule (user, 2026-11-29 05:25 PST, workspace `CLAUDE.md`): the project cap is 3 cards again and jobs of the mcgs
project may share a card. The two jobs above were running rows and finished under the transition clause; nothing
was relaunched.

## 11. Files of this folder

| file | purpose |
|---|---|
| `README.md` | plan: user's request, subjects, pipeline |
| `PROGRESS.md` | this report |
| `probe_cases.py`, `probe/` | read-only probe of the data; its json and zero-filled images |
| `prep_cases.py` | k-space, mask, coil maps; the record and echo checks |
| `truth_cssense.py` | truth reconstruction with held-out lambda |
| `subject_topic.py` | AF12 mask, simulation, scripts and configs per subject |
| `run_subject.py` | the eleven methods on one subject's topic |
| `chain.py` | one job: `subject_topic.py` then `run_subject.py --all` for each subject |
| `subject_table.py`, `tables/` | (CPU) eleven-method table per subject from the finished result files; its output |
| `view_headmask.py` | (CPU) the scorer's head mask drawn on a subject's truth |
| `stats_fig.py`, `stats/` | (CPU) mean ± SD over the test subjects per method: figure, table, numbers |
| `stats_table_fig.py` | (CPU) table of mean ± s.d. with bar plots beside it, in the layout of the acceleration-factor statistics figure |
| `lesion_find.py` | (CPU) truth montages and enhancing blobs, to find a lesion by eye |
| `lesion_roi.py` | (CPU) the lesion region of each test subject from the truth (seed + threshold) |
| `lesion_subtraction.py`, `lesion/` | (CPU) lesion-region scores, subtraction image, cross-scan leak; tables and numbers |
| `fig_subtraction_paper.py` | (CPU) paper-format figure of the subtraction image of one test subject (reference planes, magnified comparison, two bar panels) |
| `fig_testset_prepost.py`, `figures_record/` | (CPU) three-plane plain-scan / enhanced figure of one test subject in the record format (the record script, patched in memory); the records of the three figures |
| `stop_at_boundary.py` | (CPU) ends one of this study's own workers when its running job has finished, to hand a card over |
| `view_truth.py` | three-plane picture of a subject's truth |
