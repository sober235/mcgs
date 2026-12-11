# Progress — 3T VWI pre / post study (times are this Mac's clock, PST)

## 1. Probe of V01 (`probe_vwi.py`, CPU job j-<id>, 2026-12-09 06:25–06:34 PST)

- 32 coils, DHL v4, readout 896 -> 448 (oversampling removed), partitions cropped 444 -> 296 (acquired extent
  74..369 of the vendor grid), k-space peak exactly at (224, 186, 148) = grid centre.
- 14,614 lines; AF 7.535 on the 372 x 296 grid (11.30 on the vendor 372 x 444 grid); same mask pre and post.
- Fully sampled calibration region: rows 171-201 (ky) x cols 138-158 (kz); largest centred square 20 x 20.
- Zero-filled images: head-and-neck coverage (x = head-foot from the vertex to the neck, ky = anterior-posterior,
  kz = left-right); the object fills the field of view on every axis, so no readout crop (it would cut the neck,
  i.e. the carotid segment). Slight wrap of the face in ky, as acquired.
- 324 phase-correction lines and 32 noise lines are not used (as in the vendor-independent reader).

## 2. Preparation of V01 (`prep_vwi.py`, CPU job j-<id>, 06:38–06:51 PST)

| scan | coils -> virtual | calibration energy kept | map SoS in object (p1/p50/p99) | eigenvalue > 0.8 | phase step between adjacent x slices, p99 |
|---|---|---|---|---|---|
| pre | 32 -> 24 | 0.99760 | 1.000 / 1.000 / 1.000 | 0.886 of the volume | 0.23 rad |
| post | 32 -> 24 | 0.99737 | 1.000 / 1.000 / 1.000 | 0.860 | 0.13 rad |

K rule: smallest multiple of 4 with >= 99.5 % calibration energy, clipped to [12, 24] (24 here: 20 coils are below
99.5 %). SENSE-combined zero-filled images look right (figures in `../results/j-<id>-*/artifacts/`).

## 3. Truth of V01 (`truth_vwi.py`)

Solver copy with two memory edits (CHUNK 14 -> 4, in-place normalisation; same values) so that the job (~40 GB) fits
beside another mcgs job. Launched through `gpu_claim.py run --allow-share --mem-mib 42000` (project at its 3-card
cap at 06:52 PST: cards 0, 2 = Downstream_segmentation, 4 = held for mcgs-43).

Result (job j-<id> on card 4, exit 0; launched 06:55:49 PST, end seen by a 5-min local poll at
10:49:21 PST, i.e. about 3 h 54 min local wall time for both scans):

| scan | maps kept (ev > 0.8) | scale (P99.9 of ZF) | held-out relative residual, lambda 2.5e-4 / 5e-4 / 1e-3 / 2e-3 / 4e-3 / **8e-3** / 1.6e-2 | lambda | refit kres (all lines) | |alpha| |
|---|---|---|---|---|---|---|
| pre | 0.8856 | 5.1788e5 | 0.17022 / 0.16472 / 0.16003 / 0.15692 / 0.15498 / **0.15431** / 0.15550 | 0.008 | 0.16961 | 1.0133 |
| post | 0.8602 | 8.0106e5 | 0.15095 / 0.14752 / 0.14442 / 0.14167 / 0.13953 / **0.13924** / 0.14150 | 0.008 | 0.15239 | 1.0141 |

Split 14,614 lines -> 13,883 fit / 731 held out (seed 0). Minimum first at the high end of the 5-point grid (4e-3),
one extension each side added 8e-3 and 1.6e-2; 8e-3 is interior after that (not at an edge). The curve is flat near
the minimum (8e-3 vs 4e-3: -0.4 % pre, -0.2 % post). Residuals are in the range of the CE test set
(`../ce_prepost_testset_20261124/PROGRESS.md`: held-out 0.226-0.229 for 9003136585, refit 0.117-0.208 over the three
subjects); the chosen lambda is 2-8x larger than there (CE: 0.001-0.004), i.e. a smoother truth (0.52 mm voxels).

## 4. Waiting (2026-12-09)

- `fig_truth.py` (truth QC figure, CPU) was started at about 10:53 PST, but amax stopped answering over SSH from
  about 10:56 PST (Tailscale relay "sfo", ping no reply, rx 0 at 13:57 PST), so the job probably never launched.
  A local poller retries every 4.5 min for up to about 12 h.
- Open questions to the user: problem size of the method comparison (recommended: x-slab of ~160 slices around the
  circle of Willis with 24 coils; alternatives full volume with ~8 coils, or 224 slices with 12 coils; the CE test set
  ran all methods at 50 coils x 256 x 232 x 176 = 5.2e8 coil-voxels) and AF12 vs AF16.

## 5. amax back (19:12 PST); truth figures; slab; simulation (2026-12-09)

- amax answered again at 19:12 PST (down about 10:56-19:12 PST: control plane showed the node online, but no
  WireGuard handshake, disco / TSMP pings and TCP 2222 failed; the Mac side, DERP sfo / lax and routes were fine).
  The 10:53 PST `fig_truth.py` launch had never reached the server; rerun as CPU job j-<id>.
- Truth QC figure `../results/j-<id>-c2f7d3/artifacts/truth_qc_V01.png`: noise and undersampling
  artefacts removed, enhancing neck / skull-base vessels clear; at lambda 0.008 some TV patchiness in the neck axial.
- Slab localiser (`fig_slab.py`, j-<id>, `../results/j-<id>-9647e8/artifacts/
  slab_localiser_V01.png`): suprasellar cistern / circle of Willis at about x 320-335, pons / petrous ICA at 290-305.
- The user answered "continue" without choosing; my recommended defaults are used and stated as such: AF12, readout
  slab x 245..404 (160 slices, 83 mm: upper neck / C1-C2 to the bodies of the lateral ventricles; MCA, ACA, PCA,
  basilar, distal ICA), 24 coils. The scripts take the slab as an argument, so another choice only needs a new topic.
- `vwi_topic.py` (port of subject_topic.py; gate on the full volume, then slab, same sigma) and `run_vwi.py` (port of
  run_subject.py; --slab 245-404) written. The run_af12 worker waits for a card with NO process, so a held card must be
  released and noguarded for it (a yielded placeholder keeps a CUDA context).

## 6. V01 topic and method runs

- Topic (`vwi_topic.py --subject V01 --x0 245 --nx 160`, job j-<id>, card 0, launched 19:30 PST,
  end seen 19:40 PST): SETUP OK. Gate on the full volume: alpha 1.00000 both scans, kres 0.16961 / 0.15239 = the
  truth run's; sigma 8.497e3 (pre) / 1.031e4 (post). Mask 372 x 296, 9176 points, AF 12.000, BART density 2.713,
  1 point trimmed. Grid 160 x 372 x 296, 24 coils. Topic `subjects/V01/topic_af12_x245-404`, prefix vwiV01_af12.
- Card 0: `gpu_claim.py noguard 0` + `release 0` (the worker needs a card with no process), empty at two checks
  (19:42 / 19:43 PST), then worker `run_vwi.py --subject V01 --slab 245-404 --worker` = job
  j-<id> (launched 19:43 PST; 51 jobs). Undo `noguard 0 --off` when the worker has ended.
- `--rest` (tuned MC-GS, 3D-DIP / 3D-INR with support) through `gpu_claim.py run` on a held card (requested 19:45 PST).
- Rest job j-<id> (card 2, launched 19:47 PST): the tuned MC-GS stopped at once with
  `RuntimeError: quantile() input tensor is too large` (trainer dataset.py `_normalize_intensity_scale`,
  torch.quantile over the whole volume; torch refuses more than 2**24 = 16,777,216 elements; 160 x 372 x 296 =
  17,617,920; CE had 10.4-11.3 M). Both GS trainers (September snapshot and framework-ablation copy) call
  torch.quantile on the whole volume in several places (dataset.py, trainer.py, gaussian_model.py, cycle.py), so the
  registered MC-GS and GS-single of the worker would fail too. The frozen trainers are not changed; the slab is cut to
  152 slices (152 x 372 x 296 = 16,737,024), x 249..400, still centred on the circle of Willis (~x 325).
  The method scripts (t1t2_common.py) fall back to numpy for large tensors, so only the GS trainers are affected.
- Both 160-slice jobs stopped by `stop_own.py` (CPU job j-<id>; 5 processes in 2 own trees,
  SIGTERM, no SIGKILL; exit -15 for both jobs). Their partial outputs stay in `topic_af12_x245-404`,
  `cmp_support_x245-404` and the trainer's results_arc (`vwiV01_af12_tuned.log`); not used.
- Experiment prefix now carries the slab (vwi<S>_x<x0>_<x1>_af12), so slabs cannot collide; vwi_topic.py refuses a
  grid above 2**24 voxels. 152-slice topic launched on card 0 (empty at 19:54 / 19:55 PST): job
  j-<id>.
- 152-slice topic (j-<id>, card 0, 19:55-20:05 PST): SETUP OK, same gate values (alpha 1.00000,
  kres 0.16961 / 0.15239), same mask (9176 points), prefix vwiV01_x249_400_af12, truth P99.9 6.776e5 / 9.921e5.
- Worker `run_vwi.py --subject V01 --slab 249-400 --worker`: job j-<id>, card 0 (empty at 20:05 /
  20:06 PST, noguard 0 still on), launched 20:06 PST, 51 jobs.
- Rest `--rest`: job j-<id> via gpu_claim.py run on held card 1, launched 20:11 PST; the tuned
  MC-GS passed its data setup and is iterating (4000 iterations).
- Cap: the claimer reported 4/3 cards (hold loop had seized empty card 1 while card 0 was empty between my jobs);
  `gpu_claim.py release 4` (jobless placeholder) at 20:11 PST -> 3 cards (0, 1, 2). Downstream_segmentation told.

## 7. Interim results of V01 (run logs, not yet recomputed by `--table`) and the second outage (2026-12-10)

Head PSNR / SSIM printed by the jobs, all rc=0, as read at 04:17 and 06:32 PST:

| method | pre | post |
|---|---|---|
| ZF | 30.905 / 0.8502 | 29.833 / 0.8263 |
| CG-SENSE | 32.877 / 0.7568 | 33.600 / 0.7932 |
| GS-single | 38.638 / 0.9260 | 39.687 / 0.9435 |
| MC-GS registered recipe | (post only) | 40.374 / 0.9528 |
| MC-GS tuned | 38.808 / 0.9312 | 40.003 / 0.9506 |
| ZS-SSDU | 39.590 / 0.9500 | 40.084 / 0.9582 |
| 3D-DIP (support) | 41.844 / 0.9779 | running at 06:32 |
| 3D-INR (support) | 41.316 / 0.9689 | queued |
| CS-SENSE pre, lambda 2.5e-4 / 3.5e-4 / 5e-4 / 7e-4 | 31.983 / 33.683 / 35.316 / 36.668 | queued |

- On pre the tuned MC-GS is below 3D-DIP (-3.0 dB), 3D-INR and ZS-SSDU; on post the registered recipe is above the
  tuned one. Cause not examined.
- CS-SENSE head PSNR still rises with lambda at 7e-4; the frozen rule (best by head PSNR, one step x1.4 outwards at the
  grid edge, at most two extensions) stops at about 3.9e-3, below the truth's 0.008, so the table may mark GRID EDGE.
  Protocol not changed during the run.
- First monitor ended after its 10 h limit at 06:32 PST with no problem seen; second monitor (12 h) ended at 19:16 PST
  with empty logs: amax unreachable again (TCP 2222 timeout, Tailscale peer online on the control plane, relay sfo,
  tx > 0, rx 0; same pattern as 2026-12-09). Start of the outage not known (between 06:33 and 19:16 PST). Server jobs
  are detached and are expected to keep running; their state is unknown until amax answers. noguard 0 left on.
- 19:44 PST: still unreachable. Written while waiting: `cpu_chain.py` (one CPU job: probe_vwi.py then prep_vwi.py per
  subject, V13 refused). Plan when amax answers: (1) state of the two V01 jobs; (2) free space on /data2 (prep +
  crop copies are roughly 60 GB per subject, ~1.1 TB for 18); (3) CPU chain for V02-V12, V14-V20. Truths (GPU) after
  that; per-subject slab from a localiser (fig_slab.py), since the object fills the field of view on every axis and
  the probe's head extent gives no anchor. V17 has 36 coils pre / 32 post: check the joint methods' coil handling
  before its topic.

## 8. V01 complete (2026-12-10)

- amax answered again at 19:55 PST (second outage; start between 06:33 and 19:16 PST). Both jobs had ended with exit 0:
  worker 57 jobs (51 + grid-edge extensions cs 0.0028 / 0.0039, joint 0.0028 / 0.0039 / 0.0055), all rc=0; rest:
  tuned, support_pre, support_post rc=0. noguard 0 lifted at 19:55 PST.
- Table `vwi_table.py` (port of subject_table.py; CPU job j-<id>): `tables/table_V01.md` /
  `.json`, server `<OUT>/subjects/V01/tables/`. No arm is at a grid edge (CS-SENSE pre 0.0028, post 0.002; Joint
  SENSE 0.0039 / 0.0028 interior after the extensions).

| head PSNR / SSIM | pre | post |
|---|---|---|
| CS-SENSE | 40.139 / 0.9658 | 40.023 / 0.9672 |
| Joint SENSE | 40.064 / 0.9655 | 39.857 / 0.9657 |
| L1-SPIRiT | 38.049 / 0.9265 | 38.436 / 0.9398 |
| ZS-SSDU | 39.590 / 0.9500 | 40.084 / 0.9582 |
| 3D-DIP (support) | **41.844 / 0.9779** | **41.821 / 0.9793** |
| 3D-INR (support) | 41.316 / 0.9689 | 41.530 / 0.9727 |
| MC-INR | 33.286 / 0.7746 | 32.566 / 0.7501 |
| GS-single | 38.638 / 0.9260 | 39.687 / 0.9435 |
| MC-GS registered recipe (extra) | 39.301 / 0.9361 | 40.374 / 0.9528 |
| MC-GS tuned (the MC-GS row) | 38.808 / 0.9312 | 40.003 / 0.9506 |

  MC-GS (tuned) is not first on any head metric in either scan; 3D-DIP is first on all four in both scans
  (margins of MC-GS: PSNR -3.04 / -1.82 dB). MC-GS over GS-single: +0.17 / +0.32 dB. Cause not examined.
- Figure (record format, `fig_vwi_record.py` = text-patch wrapper of fig_t1flair_af_record_format.py; CPU job
  j-<id>): `figures/vwiV01_x249_400_af12_three_planes_72_150_148_record_format_zoomsel.png`
  (git-ignored; server copy `<OUT>/figures/`, sha256 a672f340d50e92d7...). Slices slab-local transverse 72 (global
  x 321), coronal ky 150, sagittal kz 148; one 48-voxel box per plane on the circle of Willis / supraclinoid ICA,
  chosen by anatomy on `fig_pick.py` (j-<id>), not by the error. Gate: all 22 volumes reproduce
  their table head PSNR (largest difference 0.00000 dB). MC-GS ranks 3rd-6th on PSNR per row; 3D-DIP first in all
  six rows. Coronal / sagittal rows look bright: house window rule (slice P99.9; sagittal at the other planes'
  in-head median) on slices without scalp.
- 20:06 PST: CPU chain for the 18 other subjects launched (`cpu_chain.py`, job j-<id>).
  /data2 had 6.5 TB free; V01 uses 97 GB.

## 9. Other 18 subjects: preparation and truths (2026-12-10)

- The user answered "continue" without choosing between running the remaining subjects now and examining the MC-GS
  deficit first; I continue the original plan (all subjects, all methods), stated as my default.
- `truth_chain.py` (one card, truth_vwi.py per subject in turn, waits for each subject's prep.json). Chain B
  (V03, V05, V07, V09, V11, V14, V16, V18, V20): job j-<id> on card 4 (shared with Ablation's
  stage-6 run, project 3/3), launched 21:02 PST; Ablation told.
- Chain A was started at the same moment by a second share-claimer and ALSO landed on card 4 (j-<id>
  ): two ~40 GB truths on a card with 48 GB free. Stopped at 21:05 PST with stop_own.py before it touched the
  GPU (its child was in a disk read; gone by 21:07 PST). Its incomplete `V02/work_pre_crop0.8` (no crop.json) was
  removed by CPU job j-<id>. Chain A requeued at about 21:12 PST without --allow-share (only an
  empty or held card; card 2 was then held by an idle placeholder). Launched on held card 2 at 21:13 PST: job j-<id>.
- 22:47 PST: Ablation started a second stage-6 training on card 4 beside chain B (mcgs sharing rule). nvidia-smi
  showed that job at 36.7 GB and my V03 truth at 31 GB (refit phase; its fit phases run at about 36 GB and it peaks
  at about 40 GB). The card has 81.1 GB, so with both jobs at peak about 78 GB is in use. Ablation was told; nothing
  of theirs touched. If the V03 truth fails, the chain moves on and V03 is rerun later.
- Truth λ, held-out criterion (rule set before the runs: an end minimum doubles λ, at most 3 times per side):
  V03 pre: the held-out residual falls monotonically from 0.313 (λ 0.00025) to 0.292 (λ 0.032), so λ = 0.032 sits
  at the high edge after 3 extensions (flagged at_edge = high). V01 had interior minima at 0.008 with held-out
  0.154 / 0.139; V03 pre's held-out residual is about twice as large (noisier data), so its truth is about 4x
  more smoothed than V01's. V02 pre also had its minimum at the high end (0.008 → 0.016 under test). The truths
  continue under the rule; the edge flags will be listed per subject. Note: a smoother truth may favour the
  TV-regularised comparators (3D-DIP / 3D-INR); this is untested.
- After the notice, Ablation stopped its own card-4 training and moved that study's remaining runs to card 1 only;
  card 4 again carries only chain B plus the placeholder.

## 10. Coil maps and channel images of the V01 truth (user request 2026-12-10)

- `fig_coils.py` (CPU, job j-<id>, about 3 min): for pre and post, transverse x 321 (the record
  figure's transverse slice) and coronal ky 150. Blocks: a |S_c| (24 virtual coils, cropped at eigenvalue 0.8),
  b arg S_c, c |S_c x| of the CS-SENSE truth, d |x|, RSS of the channel images, sum |S_c|^2, ESPIRiT eigenvalue,
  ZF-SENSE. Two versions: `_own` (each channel its own P99.9 window, value printed) and shared windows.
  600-dpi PNG + PDF on the server (`<OUT>/figures/coils/`), 300-dpi copies in `figures/coils/` (git-ignored).
- Checks: sum |S_c|^2 = 1.0000 inside the map support (min 0.99999); RSS of the channel images = |x| to 2e-7;
  transverse slice keeps 0.93 / 0.94 of the pixels (FOV corners zeroed), coronal 0.9995. Channel 1 (first SVD
  component) carries 51 % / 43 % of the channel-image energy on the transverse slice (pre / post), channels 17-24
  under 0.3 % each.
- Seen in the coronal views: horizontal stripes (slice-to-slice changes along the readout) in the map phase and,
  weaker, the map magnitude of the weak channels, strongest below the slab (neck, x < ~200); a consequence of the
  2-D ESPIRiT per readout slice. Truth magnitude and RSS look clean. Not quantified yet.

## 11. Reference (truth) figure of V01 (user request 2026-12-10)

- `fig_reference.py` (CPU, job j-<id>): rows pre reference, pre ZF-SENSE of the acquired
  data, post reference, post ZF-SENSE; columns transverse x 321, coronal ky 150, sagittal kz 148 (full grid) and the
  record figure's three 48-voxel boxes magnified; slab x 249-400 dashed; one window per row (volume P99.9) on all
  planes. 600 dpi PNG + PDF in `<OUT>/figures/reference/`, 300-dpi copy in `figures/reference/` (git-ignored).
- Seen: the reference removes the noise and blur of ZF-SENSE; post-contrast enhancing structures in the boxes are
  sharp; in the pre-contrast boxes the flat regions look patchy (piecewise-constant, the TV prior at lambda 0.008).

## 12. Can the reference be clearer? lambda series of V01 (user question 2026-12-11)

- `fig_lambda.py` (CPU, j-<id>): 64-voxel boxes, pre and post, rows ZF-SENSE, the existing
  lambda-selection runs 0.0005-0.004 and 0.016 (fit on 95 % of lines) and the reference (0.008, all lines); window
  per column = P99.9 of the reference box. `figures/reference/lambda_series_V01.png`, server `<OUT>/figures/reference/`.
- Held-out residual is flat near the minimum: pre 0.1569 / 0.1550 / 0.1543 / 0.1555 and post 0.1417 / 0.1395 /
  0.1392 / 0.1415 at lambda 0.002 / 0.004 / 0.008 / 0.016; 0.004 is worse than 0.008 by 0.45 % (pre), 0.21 % (post).
- Seen: below 0.004 noise dominates (pre worst); 0.004 sharper vessel walls with fine grain; 0.008 patchy; 0.016 blurred.
- Options given to the user (none started): display window only; lambda one step lower (refit ~15 min GPU per scan,
  all fit runs are kept so the running truth chains are not wasted; the V01 method comparison would be redone);
  another prior (TGV or TV + wavelet; new solver code, truths redone); not recommended: a joint pre/post prior for
  the reference (it would build joint modelling into the truth and favour the joint methods).

## 13. Preparation done; truths V02, V03 (2026-12-11, seen 01:37 PST)

- CPU chain j-<id> ended: probe and prep rc=0 for all 18 subjects (V02-V12, V14-V20).
  Virtual coils (rule: smallest multiple of 4 keeping >= 99.5 % calibration energy, clipped to 12-24): 24 for all
  but V03 (32 -> 20) and V17 (pre 36 -> 20, post 32 -> 20), so V17's pre and post have the same coil count.
- Truths (rc=0): V02 lambda 0.016 pre and post (interior minimum after one extension; held-out 0.2197 / 0.2413);
  V03 lambda 0.032 pre and post, both at the high edge after 3 extensions (held-out still falling, 0.2924 /
  0.3149). Selected lambda so far: V01 0.008, V02 0.016, V03 0.032 -- the noisier the subject, the smoother the
  truth. The truth rule is with the user (section 12); chains continue under the current rule meanwhile.
- New monitor on the two truth chains (stops on a problem or when a chain ends).
