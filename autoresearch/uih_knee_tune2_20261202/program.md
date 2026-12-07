# Knee MC-GS tuning loop 2 (autoresearch), started 2026-12-02 PST

User, 2026-12-02 (session multi-part): "OK, start the parameter tuning. The MCGS method should outperform all the
comparison methods using Karpathy's autoresearch."

- **Question:** which settings make MC-GS (joint T1 + T2) beat every comparison method on the UIH knee at AF12?
  The comparison methods are the 9 of the acceleration-factor study (CG-SENSE, CS-SENSE, Joint SENSE, L1-SPIRiT,
  ZS-SSDU, 3D-DIP, 3D-INR, MC-INR, GS-single), plus ZF shown as the input.
  User, 2026-12-03 22:31 PST: "The methods that should be used are: zs, cg-sense, cs-sense, jont-sense, l1-espirit,
  zs-ssdu, 3d-dip, 3d-inr, mc-inr, gs-single." This replaces the 12-method set of 2026-12-02. The 3 added methods
  (L1-wavelet SENSE, MC-LLR, PnP-BM4D) are no longer in the comparison; their results stay on the server.
  Read as: zs = ZF, jont-sense = Joint SENSE, l1-espirit = the L1-SPIRiT arm of the AF study.
  MC-GS already leads every non-GS method by 0.8 to 1.8 dB on all four subjects. The open contest is GS-single:
  the first loop (`../uih_knee_tune_20261126/`) left MC-GS level with it (+0.04 / +0.02 dB on S06; mixed sign on
  S07 / S14 / S15).
- **Development subject:** S06 only, as in loop 1. S07, S14 and S15 are held out. They are used only once, for the
  final check with frozen settings, and nothing is tuned on them. The reference is used only for scoring.
- **Metric (one number):** m = min over T1 and T2 of (MC-GS head PSNR − best GS-single head PSNR on S06).
  The GS-single pool on S06 at seed 42 is T1 33.703 (lambda_geo 0.00875) and T2 31.562 (lambda_geo 0).
  Baseline = the loop-1 keeper (`r5_edge0005`): 33.743 / 31.578 → m = min(+0.040, +0.016) = **+0.016**.
  Also reported: SSIM margins (baseline T1 +0.0010, T2 −0.0009) and NMSE margins.
- **Fairness (Rule A of the project's trainer notes):** only joint-only settings may differ between MC-GS and
  GS-single. These are settings the single-contrast trainer does not read, such as cross-contrast coupling,
  cross-contrast guides and contrast-private Gaussians. A per-contrast setting may be tried only together with a
  GS-single re-run under the same setting, and the best GS-single stays the comparator. Private Gaussians come out
  of the shared budget, so each contrast still has at most 2.4 M Gaussians, as GS-single does.
- **Keep rule:** one change per candidate against the current keeper. Keep if m rises by at least 0.01 dB and
  neither contrast's PSNR margin falls by more than 0.02 dB. The seed-to-seed spread of one setting is about
  0.01 dB.
- **Goal on S06:** m ≥ +0.10 dB, with SSIM and NMSE also ahead on both contrasts. Then a seed-7 check. Then one
  frozen run on S07 / S14 / S15.
- **Success:** MC-GS first in all 18 held-out cells (3 subjects × T1 / T2 × PSNR / SSIM / NMSE) against all
  9 comparison methods of the user list above (ZF shown, not counted). Results are reported as they come; cells where MC-GS is not first are listed.
- **Stop:** goal reached; three rounds in a row without a kept change; 24 development trainings; or any failure.
  Then report.
- **Already tried on S06 in loop 1 (not repeated):**
  - wavelet weight ×0.5 and ×1.5;
  - lambda_geo 0.07 → 0 (kept);
  - 3.6 M Gaussians; 6000 iterations; warm-up 1 / 1000;
  - lambda_edge 0 / 0.00025 / 0.0005 (kept) / 0.00075 / 0.001 / 0.004;
  - edge_kappa 30;
  - lambda_dtv 0.01 / 0.03 / 0.1 (0.01 was +0.011 on the older keeper and is retried here on the current one);
  - lambda_vtv 0.01;
  - edge-TV floor 0.2; tv_eps 0.02; kspace_high 3.0.
- **Files:**
  - `tune2.py`: one candidate per job.
  - `rounds/<round>.json`: the keeper and the candidates.
  - `experiments.jsonl`: the ledger.
  - Server results: `<OUT>/trainer/results_arc/knee_s06_<round>_<name>_full_score.json`.
- **GPU:** project cap of 4 cards for all mcgs sessions together (user, 2026-12-03 22:38 PST; was 5). Before each launch, check twice about 75 s apart.
  One candidate per free card.

## Round k2r1: joint-only mechanisms not yet tried on the knee

| name | change | why |
|---|---|---|
| priv120k | 2.28 M shared + 120 k T2-private Gaussians | the shared geometry costs T2; private residuals let T2 keep its own detail |
| priv240k | 2.16 M shared + 240 k T2-private Gaussians | second level of the same mechanism |
| gtv05 | lambda_geo 0.00875 + edge-TV cross-contrast guide α 0.5 | guided TV helped on CE (+0.10 dB) and brain T1 + T2 (T2 +0.045); TV at GS-single T1's best level |
| dtv01 | lambda_dtv 0.01 | +0.011 on the older keeper (T2 +0.021) |

Prior evidence against private Gaussians: they are on the closed list of the brain T1 + FLAIR pair. They have not
been tried on the knee.

Ran on cards 0–3, launched 21:09–21:14 PST and read 21:48 PST. All rc = 0, about 20 min per training.
Margins are MC-GS minus best GS-single, T1 / T2.

| name | PSNR margin (dB) | m | SSIM margin | decision |
|---|---|---|---|---|
| baseline | +0.040 / +0.016 | +0.016 | +0.0010 / −0.0009 | |
| priv120k | +0.043 / +0.016 | +0.016 | +0.0011 / −0.0009 | not kept (inert on T2) |
| priv240k | +0.047 / +0.016 | +0.016 | +0.0011 / −0.0009 | not kept (inert on T2) |
| gtv05 | +0.059 / +0.005 | +0.005 | +0.0013 / −0.0023 | not kept (trades T2 for T1) |
| dtv01 | +0.040 / +0.038 | **+0.038** | +0.0008 / −0.0028 | **kept** |

Keeper after k2r1: lambda_geo 0 + lambda_edge 0.0005 + lambda_dtv 0.01. T2 SSIM is the weakest cell.

## Round k2r2: around the dTV keeper, and two coupling terms not yet tried

| name | change | why |
|---|---|---|
| dtv02 | lambda_dtv 0.02 | slope of the kept term (0.03 lost 0.045 dB on the older keeper) |
| dtvfl03 | dTV weight floor 0.1 → 0.3 | less directional smoothing where the T1 guide has no edge; aimed at T2 SSIM |
| edgep05 | edge_p 0.75 → 0.5 | shape of the common-edge prior; never tried on the knee |
| dtvp001 | structure-guided dTV (Ehrhardt–Betcke) 0.01 | the other directional-TV form; never tried on the knee |

Ran on cards 0–3, launched 21:50–21:55 PST and read 22:33 PST. All rc = 0.

| name | PSNR margin (dB) | m | T2 SSIM margin | decision |
|---|---|---|---|---|
| keeper dtv01 | +0.040 / +0.038 | +0.038 | −0.0028 | |
| dtv02 | +0.037 / −0.003 | −0.003 | −0.0064 | not kept |
| dtvfl03 | +0.029 / −0.038 | −0.038 | −0.0053 | not kept |
| edgep05 | −0.011 / +0.006 | −0.011 | −0.0031 | not kept |
| dtvp001 | −0.021 / −0.033 | −0.033 | −0.0059 | not kept |

No kept change (rounds without one: 1).

Why the k2r1 private Gaussians were inert: the trainer does optimise them, with the same learning rates as the
shared cloud. But they start at shared positions with 0.1 of the shared T2 amplitude, and each shared Gaussian
already carries its own T2 amplitude. So unless they move, they add nothing.

## Round k2r3: the other side of each step, and private Gaussians that can move

| name | change | why |
|---|---|---|
| dtv005 | lambda_dtv 0.005 | 0.02 lost; check below the kept 0.01 |
| dtvfl003 | dTV weight floor 0.1 → 0.03 | 0.3 lost on both; the other direction (more directional) |
| edgep10 | edge_p 0.75 → 1.0 | 0.5 lost; the other direction |
| privmob | 120 k T2-private, position lr 0.0075 (5×), init amplitude factor 0.5 | can private geometry help T2 at all? |

Ran 2026-12-02 from 22:37 PST. dtv005 was not launched: the launcher's card list had an empty first entry, so
gpu.py refused it (rc 2) and no training ran. The other three ran on cards 0, 2 and 3, all rc = 0.

| name | PSNR margin (dB) | m | T2 SSIM margin | vs keeper T1 / T2 | decision |
|---|---|---|---|---|---|
| keeper dtv01 | +0.040 / +0.038 | +0.038 | −0.0028 | | |
| dtvfl003 | +0.044 / +0.063 | +0.044 | −0.0019 | +0.004 / +0.025 | not kept (m +0.006 < 0.01) |
| edgep10 | −0.001 / −0.013 | −0.013 | −0.0046 | −0.040 / −0.051 | not kept |
| privmob | +0.042 / +0.035 | +0.035 | −0.0028 | +0.002 / −0.003 | not kept (inert) |

No kept change (rounds without one: 2; trainings used: 11 of 24). edge_p 0.75 is best of 0.5 / 0.75 / 1.0.
Private Gaussians stay inert even when they can move, so that direction is closed. The one hopeful sign is the
lower dTV floor: 0.03 lifted T2 by 0.025 dB and T2 SSIM by 0.0009. It missed the keep rule because m is now
limited by T1.

## Round k2r4: the dTV floor direction, and the edge scale of the T1 guide (last round unless something is kept)

The dTV term acts on T2 only and is guided by T1. Its weight is w = floor + (1 − floor) · exp(−|∇T1| / η),
with η = eta_scale × mean |∇T1|. A lower floor frees T2 at T1 edges. A smaller η counts more voxels as edges.

| name | change | why |
|---|---|---|
| dtvfl0 | dTV floor 0.1 → 0 | further along the only direction that helped T2 |
| dtvfl001 | dTV floor 0.1 → 0.01 | between 0.03 and 0 |
| dtv005 | lambda_dtv 0.005 | carried over from k2r3 (not run) |
| eta05 | dtv_eta_scale 1.0 → 0.5 | the other edge-weight knob; more voxels treated as edges |

Ran on cards 0–3, launched 2026-12-03 22:05–22:09 PST and read 22:42 PST. All four finished.

| name | PSNR margin (dB) | m | T2 SSIM margin | vs keeper T1 / T2 | decision |
|---|---|---|---|---|---|
| keeper dtv01 | +0.040 / +0.038 | +0.038 | −0.0028 | | |
| dtvfl0 | +0.044 / +0.074 | +0.044 | −0.0015 | +0.005 / +0.036 | not kept (m +0.007) |
| dtvfl001 | +0.044 / +0.070 | +0.044 | −0.0017 | +0.005 / +0.032 | not kept (m +0.006) |
| dtv005 | +0.041 / +0.038 | +0.038 | −0.0015 | +0.000 / +0.001 | not kept |
| eta05 | +0.040 / +0.040 | +0.040 | −0.0018 | −0.001 / +0.002 | not kept |

## Stop (2026-12-03 22:45 PST)

Three rounds in a row without a kept change, so the stop rule is met. 15 of 24 trainings used.

- Lowering the dTV floor raises T2 step by step (floor 0.1 / 0.03 / 0.01 / 0: T2 margin +0.038 / +0.063 / +0.070 /
  +0.074 dB). It does not raise m, because the dTV term acts on T2 only and m is now set by T1 (about +0.044 dB).
  None of the joint-only knobs tried moves T1 by more than 0.005 dB.
- Best S06 setting = keeper + dTV floor 0: T1 / T2 margin +0.044 / +0.074 dB. T2 SSIM is still 0.0015 behind
  GS-single. The goal (m ≥ +0.10 with SSIM and NMSE ahead) is not reached.
- The held-out check (S07 / S14 / S15) was not run.

## Frozen check (user chose "freeze and verify", 2026-12-04 PST)

Frozen recipe = knee recipe + `--lambda_geo 0 --lambda_edge 0.0005 --lambda_dtv 0.01 --set loss.dtv_w_floor=0.0`
(`rounds/k2fz.json`, tag `k2fz_frozen`). Four jobs, one each:
- S06 seed 7, no volumes;
- S07, S14, S15 seed 42, volumes kept on the server.

Comparators, all already on the server and not re-run:
- GS-single = the best of every GS-single run of that subject and seed:
  - S06 seed 7: `seed7_v7s_*`;
  - held-out: `gen_*` and `x1s_*`;
- the other 8 methods (ZF shown, not counted) = the generalisation-study arms.

### Frozen check results

All four jobs finished with rc = 0. The last score arrived at 01:47 PST. The scoring
(`frozen_check.py`, CPU) uses the same function and reference as the generalisation study.
Result: `frozen/frozen_check.json`.

S06 seed 7, margin over the best seed-7 GS-single:

| | T1 | T2 |
|---|---|---|
| PSNR margin (dB) | +0.049 | +0.074 |
| SSIM margin | +0.001 | −0.0015 |
| NMSE | ahead | ahead |

The seed-42 result is reproduced.

Held out, margin over the best GS-single of each subject. GS-single PSNR/SSIM is the best over the gen + x1s runs.

| subject | T1 PSNR | T1 SSIM | T2 PSNR | T2 SSIM |
|---|---|---|---|---|
| S07 | −0.010 | −0.0007 | +0.181 | +0.0029 |
| S14 | −0.024 | −0.0004 | +0.008 | −0.0036 |
| S15 | +0.081 | +0.0016 | +0.114 | −0.0001 |
| mean | +0.016 | | +0.101 | |

- MC-GS is first against all 9 comparison methods in **10 / 18** cells.
- Against the 8 non-GS methods it is first in 18 / 18 cells, by 0.89–1.77 dB PSNR.
- The 8 lost cells all go to GS-single: S07 T1 (all three metrics), S14 T1 (all three), S14 T2 SSIM, S15 T2 SSIM.
- Compared with the knee recipe of loop 1, the held-out T2 margin rises from about +0.03 to +0.10 dB on average.
  T1 stays level with GS-single, as on S06. The dTV term acts on T2 only.
- The success criterion (18 / 18) is not met.

## Part 2: a mechanism that lifts T1 (user, 2026-12-04: "First do 1, then do 2.")

- **Part 1:** the knee2 figures are done (see `../uih_knee_t1t2_20261125/PROGRESS.md`, stage eleven).
- **Part 2:** the frozen check left T1 level with GS-single on the held-out subjects, so look for a term that
  lifts T1. Example named in the option: T2-guided directional TV on T1. The trainer has no such term, so the code
  has to change.

**Facts first (S06, seed 42):**
- GS-single T1 gains only +0.015 dB from its own TV: TV 0 / 0.00875 / 0.0175 give 33.687 / 33.703 / 33.681.
- The joint model with TV on both contrasts also gained about +0.014 on T1 (loop 1), but lost T2.
- The S07 / S14 deficits (−0.010 / −0.024 dB) are not visible on S06, where MC-GS T1 is +0.044 ahead.

**Patched trainer copy `trainer_k2t1`:**
- Made by `patch_trainer.py` (CPU job) from the source worktree at 54f8a2a.
- One file changed: `paired_gs/trainers/joint_trainer.py`, sha256 89b602a5….
- The verified copy `trainer` is untouched.
- `run_knee.py --trainer_dir trainer_k2t1` checks PATCHED.json and every other file against the source.
- Results go to `<OUT>/trainer_k2t1/results_arc`.
- New keys, all off by default:
  - `loss.lambda_dtv_rev` (+ `dtv_rev_w_floor`, `dtv_rev_eta_scale`): T2-guided directional TV on T1, the mirror
    of R_dtv. Joint-only.
  - `loss.lambda_geo_plain` / `loss.lambda_geo_contrast`: per-contrast TV strength. Per-contrast, so it is used only
    at GS-single T1's own best value (0.00875). That makes MC-GS's T1 setting equal to GS-single's. Rule A holds.
  - `loss.geo_grad_scale_contrast`: scales the gradient that reaches the shared geometry (positions, scales,
    rotations) through the T2 render. The forward value is unchanged. Joint-only.

**Smoke (30 iterations, S06, card 3, launched 06:49 PST):**
- Keys off, patched copy against the original trainer: T1 30.766569 / 30.766569, T2 29.245582 / 29.245581
  (difference about 1e-6 dB). The code path is the same, so this is GPU nondeterminism.
- All three terms on: runs, prints the `[k2t1]` line, no error.

## Round k2t1 (keeper = frozen recipe, S06 seed 42: T1 33.7474, T2 31.6356; margin +0.044 / +0.074; m +0.044)

| name | change | why |
|---|---|---|
| geoT1 | T1-only edge-TV 0.00875 (T2 stays 0) | GS-single T1's own best TV; expected about +0.015 on T1 |
| rdtv | T2-guided dTV on T1, weight 0.01, floor 0 | mirror of the kept T2 term |
| rdtvfl01 | same, floor 0.1 | floor level of the T2 term before tuning |
| gsc05 | gradient from the T2 render into the shared geometry × 0.5 | geometry follows T1 more |

All four run on card 1, launched 06:57–07:02 PST. The project held 3 cards, so one card was free under the 4-card
cap. Trainings used: 15 + 4 = 19 of 24 (smoke not counted).

### Round k2t1 results (all four rc = 0; scores read 10:27 PST; four jobs on one card took about 3 h 25 min, local wall time)

Margins over the S06 GS-single pool (T1 33.703, T2 31.562); Δ = change against the keeper (33.7474 / 31.6356).

| name | T1 PSNR | T2 PSNR | ΔT1 | ΔT2 | margin T1 / T2 | m | SSIM margin T1 / T2 | decision |
|---|---|---|---|---|---|---|---|---|
| geoT1 | 33.7641 | 31.6293 | +0.017 | −0.006 | +0.061 / +0.067 | +0.061 | +0.0011 / −0.0019 | passes, dominated |
| **rdtv** | **33.9225** | **31.6446** | **+0.175** | **+0.009** | **+0.220 / +0.083** | **+0.083** | **+0.0042 / −0.0016** | **kept** |
| rdtvfl01 | 33.8674 | 31.6386 | +0.120 | +0.003 | +0.164 / +0.077 | +0.077 | +0.0032 / −0.0018 | passes, dominated |
| gsc05 | 33.7463 | 31.6265 | −0.001 | −0.009 | +0.043 / +0.065 | +0.043 | +0.0009 / −0.0017 | not kept |

- **T2-guided directional TV on T1 works:** +0.175 dB on T1. It is the largest single gain of loop 2 and lifts T1
  NMSE by 4.5 % (0.010436 → 0.009971). T2 also gains a little (+0.009). Floor 0 beats floor 0.1, as for the T2 term.
- m rises from +0.044 to **+0.083**. m is now bound by T2. T2 SSIM is still 0.0016 behind GS-single.
- Giving T1 its own TV (geoT1) adds only +0.017, about what GS-single T1 gains from it. Halving the T2 pull on the
  geometry (gsc05) does nothing.
- geoT1 and rdtvfl01 pass the keep rule but are below rdtv. They are not combined with it (an untested combination
  is not frozen).

## Frozen check 2 (k2t1fz: frozen recipe + T2-guided dTV on T1)

Recipe = k2fz + `--set loss.lambda_dtv_rev=0.01 --set loss.dtv_rev_w_floor=0.0`, patched trainer copy
`trainer_k2t1` (`rounds/k2t1fz.json`, tag `k2t1fz_frozen`). Same layout as the first frozen check:
- S06 seed 7, no volumes;
- S07, S14, S15 seed 42, volumes on the server (`<OUT>/trainer_k2t1/results_arc`).

Comparators and reference: unchanged, as in the first check. GS-single = best of the gen + x1s runs; seed 7 =
v7s runs.

Scoring: `frozen_check.py --tag k2t1fz_frozen --trainer_dir trainer_k2t1` (CPU), output
`frozen_check_k2t1fz_frozen.json`. The k2fz MC-GS of the same subject is listed beside it for the difference; it
does not count as a comparator.

- Regression test of the edited script (default arguments, 10:44 PST): identical to `frozen/frozen_check.json`
  apart from the two new keys `tag` and `trainer_dir`.
- Launch: cards 2 and 3 (two jobs each; cards 0 and 1 carried other mcgs sessions' jobs, so the project is at the
  4-card cap). Launched 10:30–10:35 PST.
- Development trainings: still 19 of 24 (frozen-check runs are not counted).

### Frozen check 2 results

All four jobs finished with rc = 0. The last score arrived about 12:13 PST, so about 1 h 40 min with two jobs per card
(local wall time). The CPU scoring ended at 12:28 PST. Result: `frozen/frozen_check_k2t1fz_frozen.json`.

S06 seed 7, margin over the best seed-7 GS-single:

| | T1 | T2 |
|---|---|---|
| PSNR margin (dB) | +0.225 | +0.084 |
| SSIM margin | +0.0043 | −0.0016 |
| NMSE | ahead | ahead |

The seed-42 result (+0.220 / +0.083) is reproduced.

Held out, margin over the best GS-single of each subject (gen + x1s runs). Δk2fz = MC-GS PSNR minus the first frozen
check's MC-GS.

| subject | T1 PSNR | T1 SSIM | T2 PSNR | T2 SSIM | Δk2fz T1 | Δk2fz T2 |
|---|---|---|---|---|---|---|
| S07 | +0.091 | +0.0013 | +0.185 | +0.0030 | +0.101 | +0.004 |
| S14 | +0.152 | +0.0033 | +0.021 | **−0.0036** | +0.176 | +0.013 |
| S15 | +0.307 | +0.0061 | +0.132 | **−0.0001** | +0.226 | +0.018 |
| mean | +0.183 | | +0.113 | | +0.168 | +0.012 |

- MC-GS is first against all 9 comparison methods in **16 / 18** cells (first check: 10 / 18).
- All six T1 cells of S07 and S14 turn into wins. NMSE is ahead in all six subject-contrast pairs.
- The two lost cells are T2 SSIM of S14 (−0.0036) and S15 (−0.0001), both to GS-single.
- This matches S06: no setting of loop 2 put T2 SSIM ahead there. The best was −0.0009, at the loop-1 keeper and with
  private Gaussians.
- The success criterion (18 / 18) is not met; the remaining gap is T2 SSIM only.

## Part 3: T2 SSIM (user, 2026-12-04 21:13 PST: "continue")

The report of part 2 ended with the open choice of going on with T2 SSIM, the only kind of cell still lost on the
held-out subjects. The user answered "continue". What this costs was stated in that report: S07 / S14 / S15 will be
checked a third time, so "held out, used once" no longer holds for this recipe. Every later report says so.

**Looked at first (CPU, S06 only, no training; `ssim_diag.py`, `guide_probe.py`):**
- Volumes used: the stored S06 MC-GS of the generalisation study (loop-1 keeper, T2 SSIM −0.0009) and GS-single.
- MC-GS T2 is slightly smoother than GS-single T2: local variance / reference variance 0.822 against 0.838,
  covariance / reference variance 0.854 against 0.862. The SSIM loss sits in the contrast-structure part (−0.0020;
  the luminance part is +0.0013), in the bone-marrow texture.
- T1 is the mirror image: MC-GS T1 has more local variance than GS-single T1 (0.843 against 0.839) and gains SSIM in
  the same marrow regions.
- Offline operators on the stored MC-GS T2 (analysis only, not a method):
  - guided filter with T1 as the guide (local affine model): worse at every setting (best −0.108 dB, −0.0030 SSIM).
    A local-affine cross-contrast prior is therefore not tried.
  - plain smoothing: much worse.
  - mild sharpening (+10 % of the detail above a 1.5-voxel Gaussian): +0.088 dB and **+0.0032 SSIM**. T1 behaves
    the same way (+0.155 dB, +0.0014).
- So T2 SSIM wants more edge / detail contrast, not more smoothing. This agrees with the dTV floor series of
  rounds k2r2–k2r4, which is linear from floor 0.3 down to 0: about −0.37 dB and −0.013 SSIM per unit of floor.

**Mechanism tried: edge-promoting directional TV (negative floor).** The T1-guided dTV weight on T2 is
w = floor + (1 − floor) · exp(−|∇T1| / η). With floor < 0 the weight is negative at strong T1 edges, so a T2 edge
at a T1 edge is rewarded, while T1-flat regions are still smoothed. Joint-only (GS-single has no guide). No code
change: `loss.dtv_w_floor` of the trainer copy `trainer_k2t1`. The mean weight stays positive for floor > −1.

**Rule for this part (fixed before the launch):**
- Keeper = the k2t1fz recipe (S06 seed 42: 33.9225 / 31.6446; margins +0.220 / +0.083; SSIM margins
  +0.0042 / −0.0016).
- The keep rule of the loop is unchanged (m up by at least 0.01 dB, neither contrast down by more than 0.02 dB).
- Among the candidates that pass it, the one with the highest T2 SSIM margin is taken. The aim is the S06 goal of the
  loop: PSNR, SSIM and NMSE ahead on both contrasts.
- 5 development trainings are left (19 of 24 used). 4 go into this round, 1 is kept for the setting that is frozen
  if it is not one of the four.
- A setting is frozen only if it was trained on S06 as such.

### Round k2s1 (trainer copy `trainer_k2t1`, volumes kept for S06)

| name | change | why |
|---|---|---|
| flm01 | dTV floor 0 → −0.1 | first step past 0 along the linear trend |
| flm02 | dTV floor 0 → −0.2 | linear trend predicts T2 SSIM about level with GS-single here |
| flm04 | dTV floor 0 → −0.4 | where does the trend break? |
| gsc4 | gradient of the T2 render into the shared geometry × 4 | the geometry follows T1 (× 0.5 changed nothing in k2t1); give T2 more pull, T1 has margin to spare |

Launched 2026-12-04 21:56–22:01 PST on cards 0–3 (all eight cards were empty at 21:54 and 21:56 PST). All four ended
with rc = 0; scores read 22:35 PST (about 35 min per training with its volume export, local wall time).
Margins over the S06 GS-single pool (T1 33.7025 / 0.9004, T2 31.5616 / 0.8603); Δ = change against the keeper.

| name | T1 PSNR | T2 PSNR | ΔT1 | ΔT2 | margin T1 / T2 | m | SSIM margin T1 / T2 | decision |
|---|---|---|---|---|---|---|---|---|
| keeper (k2t1fz) | 33.9225 | 31.6446 | | | +0.220 / +0.083 | +0.083 | +0.0042 / −0.0016 | |
| flm01 | 33.9304 | 31.6798 | +0.008 | +0.035 | +0.228 / +0.118 | +0.118 | +0.0043 / −0.0004 | passes, dominated |
| flm02 | 33.9380 | 31.7137 | +0.016 | +0.069 | +0.236 / +0.152 | +0.152 | +0.0045 / +0.0008 | passes, dominated |
| **flm04** | **33.9533** | **31.7760** | **+0.031** | **+0.131** | **+0.251 / +0.214** | **+0.214** | **+0.0047 / +0.0030** | **passes, best of the four** |
| gsc4 | 33.9153 | 31.6484 | −0.007 | +0.004 | +0.213 / +0.087 | +0.087 | +0.0041 / −0.0016 | not kept |

- **The negative floor works and the trend stays close to linear down to −0.4:** about +0.33 dB and +0.0115 SSIM on
  T2 per unit of floor (floor 0.3 → 0 gave 0.37 dB and 0.013). T1 rises a little too. NMSE is ahead on both contrasts
  in all four runs.
- **flm04 is the first setting of the loop with T2 SSIM ahead of GS-single on S06** (+0.0030), and it meets the S06
  goal of the loop (m ≥ +0.10 with SSIM and NMSE ahead on both contrasts).
- Giving T2 four times the pull on the shared geometry (gsc4) changes nothing, as × 0.5 did. The geometry balance is
  not what limits T2.
- Check of flm04 on its S06 volumes (`ssim_diag.py --label flm04`, `look_t2.py`): the error spectrum is below
  GS-single's in every radial frequency bin (ratio 0.90–0.98); T2 local variance is lower than GS-single's where the
  reference is flat (0.71 against 0.88 in the flattest tenth) and slightly higher at the strongest structure (0.92
  against 0.91). The crops show no halo or ringing at edges.

**Last development training (24 of 24): flm08, floor −0.8.** The trend has not bent at −0.4, and the held-out gap to
close is larger than S06's (S14 T2 SSIM −0.0036). If flm08 passes the keep rule against flm04 and its S06 volumes show
no edge artefact, it is frozen; otherwise flm04 is frozen.
Launched 2026-12-05 07:05 PST on card 0. Note: the two card checks before it were at 23:53 and 23:56 PST on
2026-12-04; the Mac then slept and the launch command went out about seven hours later without a fresh check.
A check at 07:10 PST showed card 0 carrying only this job and cards 1–5 empty, so no other job was affected.

### flm08 (read 2026-12-05 20:30 PST; rc = 0)

| name | T1 PSNR | T2 PSNR | ΔT1 | ΔT2 | margin T1 / T2 | m | SSIM margin T1 / T2 | decision |
|---|---|---|---|---|---|---|---|---|
| flm04 | 33.9533 | 31.7760 | +0.031 | +0.131 | +0.251 / +0.214 | +0.214 | +0.0047 / +0.0030 | |
| **flm08** | **33.9822** | **31.8736** | **+0.060** | **+0.229** | **+0.280 / +0.312** | **+0.280** | **+0.0053 / +0.0069** | **kept, frozen** |

- From −0.4 to −0.8 T2 gains another +0.098 dB and +0.0039 SSIM. The PSNR slope is falling (0.33 → 0.24 dB per unit
  of floor); the SSIM slope is unchanged. m is now set by T1. NMSE ahead on both contrasts.
- S06 volumes of flm08: error spectrum below GS-single's in every radial bin (ratio 0.85–0.96); crops without halo or
  ringing.
- The floor series has not reached its optimum on S06, but the 24 development trainings are used up, so the loop
  stops here. Development budget: 24 of 24.

## Frozen check 3 (k2s1fz: k2t1fz recipe with dTV floor −0.8)

Recipe = knee recipe + `--lambda_geo 0 --lambda_edge 0.0005 --lambda_dtv 0.01 --set loss.dtv_w_floor=-0.8
--set loss.lambda_dtv_rev=0.01 --set loss.dtv_rev_w_floor=0.0`, trainer copy `trainer_k2t1`
(`rounds/k2s1fz.json`, tag `k2s1fz_frozen`). Layout as in the earlier checks: S06 seed 7 without volumes; S07, S14,
S15 seed 42 with volumes. Comparators and reference unchanged. Scoring: `frozen_check.py --tag k2s1fz_frozen
--trainer_dir trainer_k2t1 --prev_tag k2t1fz_frozen --prev_dir trainer_k2t1` (regression of the edited script on
2026-12-04 22:27 PST: the k2t1fz result is reproduced exactly).

**This is the third look at S07 / S14 / S15.** The recipe was chosen on S06 only, and no held-out number entered a
choice of setting. But the decision to keep tuning was made after seeing which held-out cells were lost (T2 SSIM), so
the held-out result of this recipe is not a once-only test. It is reported with this note.

**Launch (2026-12-05, local wall times in PST).** At 20:30 PST all eight cards carried jobs of other projects, and four
mcgs sessions were waiting. The cards are now taken with the workspace claimer `gpu-tools/gpu_claim.py` (two checks
75 s apart, project cap, shared claims file).
- S07 was launched by the claimer on card 4 at 22:01 PST; S14 and S15 followed on the same card (22:01, 22:03 PST).
- Another mcgs session's job (`tn_t1flair_s5_ekappa100`, about 33 GB) joined card 4 at about the same time. The S06
  seed-7 job, launched as the fourth at 22:05 PST, then ran out of memory (rc 1, before the first iteration). Its claim,
  log and run folder `knee_s06_seed7_k2s1fz_frozen_full` are left as they are.
- The seed-7 job is re-run under the tag `k2s1fz_frozen_r2` (same settings; only the name differs because an
  experiment name is never reused), through the claimer without sharing. `frozen_check.py --seed7_tag
  k2s1fz_frozen_r2` reads it.
- The re-run was launched by the claimer at 23:39 PST on card 3, sharing it with an mcgs job of the session Ablation
  (project at 4 of 4 cards, no empty card; the session was told). It ended with rc = 0.
- S07 / S14 / S15 ended with rc = 0 at about 02:12 PST on 2026-12-06 (about 4 h 10 min with four trainings on the
  card, local wall time). CPU scoring ended 02:26 PST.

### Frozen check 3 results

Result: `frozen/frozen_check_k2s1fz_frozen.json` (sha256 4a1d13531a184946…). The trainer's own score and this
script's score of the same volume agree (difference 0.0 dB in all six cases).

S06 seed 7 (re-run `k2s1fz_frozen_r2`), margin over the best seed-7 GS-single:

| | T1 | T2 |
|---|---|---|
| PSNR margin (dB) | +0.284 | +0.313 |
| SSIM margin | +0.0054 | +0.0069 |
| NMSE | ahead | ahead |

The seed-42 result of flm08 (+0.280 / +0.312; +0.0053 / +0.0069) is reproduced.

Held out, margin over the best GS-single of each subject (gen + x1s runs). Δk2t1fz = MC-GS PSNR minus the second
frozen check's MC-GS. NMSE = MC-GS / GS-single.

| subject | T1 PSNR | T1 SSIM | T1 NMSE ratio | T2 PSNR | T2 SSIM | T2 NMSE ratio | Δk2t1fz T1 | Δk2t1fz T2 |
|---|---|---|---|---|---|---|---|---|
| S07 | +0.122 | +0.0019 | 0.972 | +0.257 | +0.0075 | 0.936 | +0.031 | +0.072 |
| S14 | +0.191 | +0.0041 | 0.957 | +0.229 | +0.0044 | 0.947 | +0.039 | +0.209 |
| S15 | +0.388 | +0.0076 | 0.915 | +0.437 | +0.0098 | 0.904 | +0.080 | +0.305 |
| mean | +0.233 | +0.0045 | | +0.308 | +0.0072 | | +0.050 | +0.195 |

- **MC-GS is first against all 9 comparison methods in 18 / 18 held-out cells** (first check 10 / 18, second
  16 / 18). The two cells lost before, T2 SSIM of S14 and S15, are now +0.0044 and +0.0098.
- Against the 8 non-GS methods the PSNR lead is 0.97–1.90 dB.
- The success criterion of the loop (18 / 18) is met, **with the caveat stated above**: this is the third frozen
  recipe scored on S07 / S14 / S15. All settings were chosen on S06, and the held-out gains follow the S06 gains
  (S06 T2 +0.229 dB against the second recipe; held out +0.072 / +0.209 / +0.305), but the result is not a
  once-only test. An untouched subject would be needed for that; the other knee subjects have not been reconstructed
  with the comparison methods.
- Not explored for lack of budget: floors below −0.8 (the S06 trend had not flattened), and a negative floor for the
  T2-guided term on T1.

**Figures (edition knee4, 2026-12-06 04:13 PST).** `collect_gen.py` (knee3 collection saved as `stage12_knee3`),
`stats_table_fig.py --edition knee4` (gate against the frozen-check file: largest difference 0; MC-GS best mean in
6 of 6 columns; 18 / 18 cells) and `fig_gen_11methods.py {7,14,15} --edition knee4 --methods af`. PNG / PDF in
`../results/fetched/uih_knee_knee4_20261206/`; 17 files equal to the server copies
(`uih_knee_generalize_20261130/figures/SHA256SUMS_knee4_afaligned_all`). The legend states the three successive
frozen recipes. Summary in Chinese: `uih_knee_t1t2_20261125/PROGRESS.md`, stage thirteen.
