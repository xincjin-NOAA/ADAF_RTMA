
example experiment for ok as below:
training: 
bash submit_experiments_from_yaml.sh -  ocelot3_no_residual --version new_ok
prediction or test :  bash submit_predict.sh predict_configs.yaml --force
evluation: the same as aardvark 
config file for observaton: /scratch3/NCEPDEV/da/Xin.C.Jin/git/orca-common/src/orca_common/obs_config_urma_ok.py

now for new experiments with observation config file of /scratch3/NCEPDEV/da/Xin.C.Jin/git/orca-common/src/orca_common/obs_config_urma_2p5.py

similar with : /scratch3/NCEPDEV/da/Xin.C.Jin/git/aardvark-vs8/experiments/urma_2p5_vs8.md

---

# adaf_vs1: ADAF on URMA 2.5 km (CONUS), comparable with ORCA / Aardvark vs8

Plan written 2026-12-07. Status: **plan only. Nothing coded, configured or submitted.**

Goal: train ADAF (LowResEncDec, this repo) on the same Ocelot3 parquet data as the vs8 ORCA and
Aardvark runs (`obs_config_urma_2p5`, CONUS 1597 x 2345), and score it with the same `_cv03wf`
2025 test, so it goes into the same table as ORCA C3/K1/L1 and Aardvark A7 e10/KA-B.
The OK runs (`ocelot3_base`, `ocelot3_no_residual`, `obs_config_urma_ok`) are the template.

## Starting point

- **ADAF on OK** (`training_runs/ocelot3_{base,no_residual}/new_ok`): urma_ok grid 171 x 331, 2022
  train / 2023 valid, 500 epochs of 1,095 steps, ~0.15 s/step, 2 nodes x 2 H100.
- **ADAF already runs at full CONUS size:** upstream's `params_lowres_ges_goes.yaml` is 2345 x 1597
  (the URMA 2.5 km grid). adaf_vs0's MI300X smoke test: batch 2, 1.16 s/step, data-bound (78 of 96 s
  per epoch with 5 workers on 12 CPUs). So model size and memory are not the risk; data loading is.
- **Data:** `/scratch5/purged/Xin.C.Jin/data/v2/diag_urma_2p5` (as ORCA/Aardvark vs8), static
  `/scratch3/NCEPDEV/da/Xin.C.Jin/my_data/urma_2p5` (`urma2p5_terrain.npy`, `urma2p5_slmask_nolakes.npz`).
- **Reference scores** (held-out stations, URMA post CV style, 2025, t / q / u / v): A7 e10
  1.308 / 0.880 / 1.652 / 1.713; ORCA C3 (1 epoch) 1.311 / 0.884 / 1.621 / 1.673. vs8 KA-S, KA-B,
  K1, L1 will be added as they finish.

## 1. What differs from the OK setup (why it is not config only)

`utils/dataloader_ocelot3_parquet.py` was written for `obs_config_urma_ok`:

| | urma_ok | urma_2p5 | Effect on ADAF's loader |
|---|---|---|---|
| Config load | hard-coded `load_observation_config(exp_type="rtma_ok", config_name="urma_ok")` | needs `rtma_2p5` / `urma_2p5` | must become a parameter |
| Obs instruments | `surface_obs_t/q/u/v`, one feature (`t`, `q`, ...) | `diag_urma_t/q/u/v/ps` (GSI diag), features `observation, pressure, omb` | loader takes column 0, which is `observation`: right column, but see next rows |
| Obs normalization | obs stats ≈ ges stats (t 289.1/11.9 vs 289/11.95) | obs have their own stats (t obs 286.8/10.6, ges 286/12.2) | rasterized obs are in a different z-space from the background |
| Obs units | same as state | q obs mean 7.6 (g/kg) vs state spfh 0.008 (kg/kg); ps hPa vs Pa | must convert before mixing with the background |
| Obs filtering | none | `drop_rows analysis_use_flag -1` + `qc_filters` | done by orca_common's ParquetDataManager; also keeps URMA's held-out obs (cv03) out of the input, as for ORCA |
| Winds | — | obs earth-relative, URMA u/v grid-relative (Lambert) | obs should be rotated to grid-relative before rasterizing (the evaluator already rotates model winds) |
| Grid | 171 x 331 (57k cells) | 1597 x 2345 (3.74 M cells, 66x) | rasterizing 3 obs hours per sample and reading 2 full state grids per sample is the cost |

## 1a. What upstream's experiments tell us

From `/scratch3/BMC/wrfruc/aschein/ADAF_RTMA` (`stats_eval_project.md`, `training_runs/*/log_*.out`). Upstream
trains on its own NetCDF data (2021 train, 2022 valid, 2023 test; METAR/mesonet stations + GOES), full
2345 x 1597 grid, 2 nodes x 2 H100. Two recipes:

| | OLD (`params_lowres_ges_goes_old_loss.yaml`; current best `lowres_24482305_resume_25521854`) | EXP (`params_lowres_ges_goes.yaml`) |
|---|---|---|
| Held-out stations in training | none | random 5–30% of stations (sometimes 64–192-pixel blocks) removed from the input, scored with `heldout_loss_weight` 0.3 |
| Obs fit at the station (mean \|obs − analysis\|, u10 / v10 / q / t) | 0.17 / 0.20 / 0.13 g/kg / 0.54 C | 0.39 / 0.35 / 0.18 / 0.49 |
| Shape of the correction | a "needle": peak at the station pixel, small halo; alone, a smooth ~100 km correction | grainy, off-centre |
| Without the station | leans away from the obs (as it should) | still leans toward the obs (q 0.89, t 0.64): a learned station-specific offset |

Their own summary: neither behaves like conventional DA (stations treated independently, no discounting of
neighbours, no QC-like scepticism: OLD copies even obs that RTMA rejects).

What this means for adaf_vs1:

- **Unseen-station skill is the open question.** Our `_cv03wf` test scores exactly that (URMA's held-out
  stations are never model input). OLD's needle fits seen stations but may add little 10–50 km away;
  upstream never settled the bulk held-out comparison. So AD-B keeps `ocelot3_base`'s 10% input hold-out
  (held-out stations stay in the target, so the model must spread information to them), and AD-H (EXP's
  extra held-out loss) is worth running once AD-B is scored. EXP's random-ratio and block hold-out are
  NetCDF-loader features; the parquet loader has only the fixed ratio, so AD-H needs them ported (C8).
- **ORCA vs7 already answers whether AD-B needs the input hold-out: yes.** With the same station loss,
  H05 (20% of stations held out of the input) beat W05 (no hold-out) at URMA's held-out stations on 44–46 of
  46 days (post CV style T 1.291 vs 1.324, u 1.467 vs 1.579): without hold-out the model copies its input
  stations and that does not carry to unseen ones; validation ranked them the other way, because there
  every station is also input (`ocelot3-vs8-sobs/experiments/urma_2p5_vs7_results.md`). ADAF's `analysis_obs`
  loss has the same station term, so AD-B keeps the hold-out. The cost seen in ORCA: analyses drift from
  URMA's grid (H05 T +6%, u +29% RMSE vs C3), so read AD-B's grid scores with that in mind.
- **Bad stations get memorized.** Upstream's EXP learned a −17 C pixel from one bad Rhode Island station and
  needed a station QC pass. Our parquet obs carry GSI's QC (`analysis_use_flag -1` dropped, plus
  `qc_filters`), which should cover this; check AD-B's grid maps for isolated spikes.
- **GOES adds little** to how stations are used (no-GOES model ≈ GOES model in every case study), so
  no satellite input for the parquet path.
- **Training budget:** OLD ran 1,000 epochs (260 steps of 8 samples, `train_sample_fraction` 0.5,
  `localsgd_h` 50, ~240 s per epoch, ≈67 h in all), but its validation loss was already 0.000384 at epoch 292
  and 0.000378 at 1,000. So ≈300 epochs (≈20 h) gets nearly all of it: AD-B fits the 33 h vs8 budget
  without local SGD tricks. 0.85–1.4 s/step with 5 workers, as adaf_vs0, so data loading matters (C6).
- **t is their weakest variable** (equal loss weights in min–max units). The parquet path uses z-scores, so
  this may differ; `loss_channel_weights` is there if t lags.
- **Mountains:** both recipes show blocky ±4–5 C terrain-locked t errors at Boulder, attributed to the
  lowres architecture's coarse (~10 km, downscale 4) body. Expect it in the grid scores against URMA.
- **Tools to reuse:** `stats_case_eval.py` (single-station denial: fit, gain, spread, lean) can diagnose
  AD-B the same way once C4 exists.

## 1b. Wind direction (u, v frame) in ORCA and Aardvark

Found while planning C3 (2026-12-07); recorded here, **no action yet** (user).

Station winds are earth-relative; URMA's background and analysis u, v are grid-relative (Lambert, LoV 265°,
latin 25°). The angle between them is sin(25°) x (lon − 265°): 0 along −95°, ±4° at −105/−85 (0.37 m/s on a
5 m/s wind), ±8.5° at −115/−75 (0.74 m/s), −13° on the West Coast and +15° in New England (1.15 / 1.32 m/s).
Neither `ocelot3` nor `aardvark` rotates winds anywhere; only orca-common's evaluator does
(`_grid_to_earth_wind`, `URMA_LAMBERT = (265.0, 25.0)`).

| Where | ORCA | Aardvark | Status |
|---|---|---|---|
| Station scores (`_cv03wf`, post CV style) | evaluator rotates model winds to earth-relative | same | correct (checked against URMA's own CV wind scores) |
| Grid scores against URMA | both grid-relative | same | correct |
| Station obs as model input | earth-relative u, v next to the grid-relative background | same | inconsistent; the model sees positions and could learn it, but nothing forces it |
| Station loss (`obs_consistency`: H05, H1, H2, vs8 K2, K4, L2, L4) | target = earth-relative ob − grid-relative background (`ocelot/models/obs_consistency.py`, `VARS` u, v, no rotation) | no station loss | **wrong frame**, up to ~25% of the wind speed at the coasts |

Possible effects, untested: part of the station-term runs' wind cost against URMA's grid (H05 u +29%), part
of Aardvark's wind gap to C3; or a larger gain from the station term once fixed. ADAF avoids it through C3.

Follow-ups, not started:

- **W1 check:** on a CPU node, (ob − grid background at the station) minus GSI's `omb` (earth frame) for u, v,
  binned by longitude; a frame mismatch shows as a gap growing with |lon + 95| as above.
- **W2 docs:** note it as a known issue in the vs8 ORCA and Aardvark docs.
- **W3 ORCA fix** on a new branch (the vs8 worktrees stay untouched while their jobs run): rotate the obs to
  grid-relative in the input and in the station loss; test after vs8 finishes.

## 2. Code changes (on a branch from `main`, e.g. `feature/urma_2p5`)

- **C0 sync fix (needed by every run, including the OK ones):** since the upstream sync (7ce3329) the training
  loop unpacks 11 items per sample, with a `heldout_mask` (`train_ges_goes.py` `prepare_batch`), but the parquet
  loader still returns 10 (`dataloader_ocelot3_parquet.py` `_load_bin`). Return the hold-out mask it already
  builds (`obs_mask`), so the parquet path trains again; check by rerunning a short OK `ocelot3_smoke`.
- **C1 config:** `ocelot3_exp_type` / `ocelot3_obs_config` params (default `rtma_ok` / `urma_ok`, so the
  OK runs are unchanged); new `config/params_lowres_ocelot3_2p5.yaml` with the 2p5 paths, dates and
  `img_size` 1597 x 2345.
- **C2 obs into the background's space:** per variable, observation -> physical (obs stats) -> unit
  conversion (q g/kg -> kg/kg, to be confirmed on the data) -> ges z-score. Unit test on one bin:
  station obs minus the background at the station cell ≈ the parquet's `omb` (also checks units and sign).
- **C3 wind rotation:** rotate (u, v) obs earth -> grid-relative with orca_common's `URMA_LAMBERT`
  before rasterizing; unit test that rotated obs minus background ≈ `omb` for u and v.
- **C4 test output in the ORCA/Aardvark format:** a predict mode writing
  `predictions/<run>/test_outputs/<tag>/bins/date=<bin>.pt` (`y_hat`, `y_target` as normalized
  increments, `ges`, `valid_mask`) plus `<bin>_raw.pt` with `urmacv_<inst>_*` (URMA's held-out obs),
  reusing aardvark's `urma_cv03_arrays` (`aardvark/predict_ocelot.py`). Same test selection as vs8:
  2025, `--test_day_stride 8`, hours 0/6/12/18 (184 bins), `urma_cv03_data_path
  /scratch5/purged/Xin.C.Jin/data/v2_errinv/diag_urma_2p5`.
- **C5 evaluator (orca-common):** `AdafEvaluator` today reads only `fields/<date>.pt`, t only, in
  Celsius (the NetCDF path). Add an ADAF reader for the C4 format (as `AardvarkEvaluator`, other
  `base_dir`), so `ORCA_EVAL_EXPS="adaf@<run>:<tag>:0:0"` gives the same post-CV-style tables.
- **C6 data loading speed:** profile first (ADP); likely fixes: more workers/CPUs, cache the obs KD-tree
  and per-bin state reads, read each obs hour once per sample window.
- **C8 hold-out variants (for AD-H):** port the NetCDF loader's random hold-out ratio (5–30%) and block
  hold-out to the parquet loader.
- Optional **C7 ps:** add `ps` (`pres_surface`, `diag_ps`) to `STATE_FEATURE_NAMES`, since ORCA and the
  grid scores include ps. Phase 1 keeps ADAF's four variables (t, q, u10, v10).

## 3. Runs

Dates as vs8: train 2023, validate on a fixed subset of 2024 (`valid_sample_fraction`), test 2025
(`_cv03wf`). Hardware (decided 2026-12-07): 4 MI300X (`u1-mi300x`, `gpu-emc-ai`, qos `gpuwf`, env
`rocm_adaf_venv` with the `ld.lld` staging from adaf_vs0), 400G. Budget per run as vs8: ≈33 h of 4-GPU time.

| Run | What | Why |
|---|---|---|
| **AD0** smoke | 1 GPU, a few days of 2023, 2 epochs | C1–C3 run end to end; obs/background checks from C2/C3 on real batches |
| ~~**ADP** profile~~ | dropped: the 1-GPU C6 profile (job 28365576) gave s/step, data wait and memory | |
| **AD-B** baseline | `ocelot3_base` settings on 2p5: depths [4, 4], embed 64, patch 1, `learn_residual: true`, batch 2/GPU, lr 7e-4, ReduceLROnPlateau, `hold_out_obs` 10% of stations | the ADAF number for the vs8 table |
| **AD-H** | AD-B with upstream's EXP recipe: random 5–30% / block hold-out (C8), `heldout_loss_weight` 0.3 | does training on unseen stations help at URMA's unseen stations (section 1a) |

AD-H was to start after AD-B's score; it runs alongside AD-B instead (user, 2026-12-07).

**No no-residual run (dropped 2026-12-07).** `learn_residual: false` makes the model predict the full
analysis instead of the correction to the background. On OK it was already tested and lost: 2 m T RMSE
against the URMA analysis 0.756 K vs 0.733 K with the residual, bias −0.104 vs +0.015 K
(`orca-common/figures/adaf_ocelot3_{no_residual,base}_new_ok_incnorm0`). Their training losses (0.011 vs
0.017) are not comparable: they measure different targets. Each run: `_cv03wf` test (C4) and
evaluation (C5) on the best checkpoint, then a row in the vs8 tables next to A7 e10, C3, KA-B, K1, L1.

## 4. Order

1. C0 (+ OK smoke rerun), C1–C3 + unit tests, AD0 smoke.
2. ~~ADP profile~~; C6 (done: 3.5 s/step on 1 GPU); the 33 h budget ends training (max_epochs 999).
3. C4 + C5 (test output and evaluator), checked on AD0's checkpoint (scores need not be good, only
   the pipeline).
4. AD-B (submitted) and AD-H (submitted, after its smoke test); test and score both with C4/C5.

## 5. Decisions needed

- Include ps (C7) now or later.
- ~~Whether AD-H runs~~: yes, alongside AD-B (user, 2026-12-07).

## 5b. Where the code and runs live (2026-12-07)

| Checkout | Branch / commit | Used by | Notes |
|---|---|---|---|
| `git/adaf_rtma` | `feature/urma_2p5` (e3c1fc7: C0–C6, AD-B script) | AD-B chain 28389485–87 (reloads code each job) | do not edit while AD-B runs; its copy of this log stops at AD-B |
| `git/adaf_rtma-adh` | detached at 0011c07 (C8 config key, AD-H scripts) | AD-H smoke 28389886, chain 28389887–89 | frozen; never edit |
| `git/adaf_rtma-eval` | `feature/urma_2p5_eval` (from e3c1fc7; 0011c07 + uncommitted C4) | C4 tests (`predict_urma_cv03.py`) | **current copy of this log**; development happens here |
| `git/orca-common-adaf` | `feature/adaf_urma_eval` (from `develop` 11d6310; uncommitted C5) | ADAF evals (`ORCA_COMMON_DIR=` this path) | `orca-common` itself stays on `develop` for the vs8 evals |

Uncommitted until the AD0 pipeline check (test 28389909 -> eval 28389910) passes: `predict_urma_cv03.py`,
`experiments/adaf_vs1/test_cv03wf_mi300x.sh`, this log (adaf_rtma-eval); `AdafUrmaEvaluator` (orca-common-adaf).
Nothing pushed. After AD-B and AD-H finish: merge `feature/urma_2p5_eval` into `feature/urma_2p5`, and
`feature/adaf_urma_eval` into orca-common `develop` (both need the user's OK), then remove the worktrees.

Run outputs (rstprod, mode 750): `/scratch3/NCEPDEV/da/Xin.C.Jin/my_data/adaf/adaf_vs1/` — `ad_b/`, `ad_h/`,
`ad_h_smoke/`, `ad0/`, `c6prof_6w/`, `logs/`, and test outputs in `<run>/test_outputs/<tag>/`. Eval figures:
`orca-common/figures/urma_2p5/adaf_urma_<run>_<tag>_incnorm0/`.

## 6. Log

- 2026-12-07: plan written. Nothing submitted.
- 2026-12-07: section 1a added from upstream's experiments (OLD vs EXP recipes, budget, GOES, bad stations); AD-H defined as the EXP recipe.
- 2026-12-07: section 1b: ORCA/Aardvark wind frame issue recorded (W1–W3), left for later (user).
- 2026-12-07: found C0: the parquet loader no longer matches the synced training loop (10 vs 11 items).
- 2026-12-07: AD-NR dropped: the OK runs already showed the residual is better (see section 3).
- 2026-12-07: hardware: MI300X (user). The upstream run sees ~4,160 samples/epoch (260 steps x 8 ranks x 2, `train_sample_fraction` 0.5); AD-B starts at fraction 0.5, ~30 epochs, extend from the validation curve.
- 2026-12-07: step 1 started on `feature/urma_2p5` (user: MI300X, ps later, AD-B first). C0: the parquet loader returns
  `heldout_mask` (built by the NetCDF loader's `GetDataset._heldout_mask`, so C8 is config only); the OK config's
  `heldout_metric_source: metar` (rejected by the synced trainer) set to `all`, and its hold-out pinned to the fixed
  10% the parquet path always used. C1: `ocelot3_exp_type` / `ocelot3_obs_config` / `ocelot3_obs_space` /
  `ocelot3_rotate_wind`, new `config/params_lowres_ocelot3_2p5.yaml`. C2/C3 in `_rasterize_obs_background`.
- 2026-12-07: the full-domain `urma2p5_terrain.npy` is labelled (2345, 1597) but laid out 1597 x 2345;
  `load_static_grid` now reshapes it to the slmask's shape (as ocelot's `grid_layout`).
- 2026-12-07: **orca_common's `exp_type="rtma_ok"` loads `diag_t` only** (q, u, v commented out since the option
  was added, orca-common 3cfb992). So the OK parquet runs (`ocelot3_base` etc.) saw no q or wind obs: those
  channels were all zero. The 2p5 config uses `rtma_2p5` (t, q, u, v, ps), as vs8.
- 2026-12-07: C2/C3 check (`experiments/adaf_vs1/check_obs_space.py`, job 28362732, 6 bins of 2023):
  d = (ob - background) - omb at station cells, all bins:

  | var | frame | cells | mean d | rms d | std omb |
  |---|---|---|---|---|---|
  | t (K) | | 174,815 | -0.016 | 0.37 | 1.38 |
  | q (kg/kg) | | 152,381 | 5e-6 | 1.2e-4 | 9.4e-4 |
  | u10 (m/s) | unrotated | 62,601 | -0.19 | 0.77 | 1.80 |
  | u10 | rotated | 62,470 | -0.12 | 0.57 | 1.80 |
  | v10 | unrotated | 62,552 | 0.00 | 0.72 | 1.87 |
  | v10 | rotated | 62,470 | -0.09 | 0.61 | 1.85 |

  Units (q g/kg -> kg/kg), sign and scaling are right; rotation brings the winds closer to GSI's O-B (u rms 0.77 ->
  0.57). The remaining d is nearest-cell rasterization (2.5 km) against GSI's interpolation. 6-107 wind cells per
  bin have only one component and are dropped. The loader also keeps obs whose omb failed QC (their observation
  passed), which is why loader and check differ at a few cells.
- 2026-12-07: AD0 submitted (job 28363289, 1 MI300X, `experiments/adaf_vs1/ad0_smoke_mi300x.sh`).
- 2026-12-07: **AD0 passed** (job 28363289, 16 min, 1 MI300X, 6 workers, 12 CPUs): 2 epochs of 36 steps
  (2023-01-01..03, batch 2), validation on 24 bins of 2024-01-01, checkpoints written, no NaN or OOM.

  | epoch | train loss | valid loss | held-out MSE | held-out, GES | held-out, analysis | train s | data wait s |
  |---|---|---|---|---|---|---|---|
  | 1 | 0.02078 | 0.01523 | 0.05583 | 0.05706 | 0.03399 | 387 (compile) | 68 |
  | 2 | 0.01905 | 0.01484 | 0.05563 | 0.05815 | 0.03520 | 159 | 149 |

  Data loading dominates: epoch 2 spent 149 of 159 s waiting for data (≈4.1 s/step against ≈0.3 s of GPU),
  i.e. ≈25 s per batch per worker. Peak memory 142 GB with 6 workers. C6 (loader speed and memory) comes
  before AD-B: at this rate 4 GPUs x fraction 0.5 (548 steps/epoch) would need ≈40 min/epoch with 6 workers
  per GPU, which does not fit 400G. The missing 2022-12-31_22/23 partitions only blank the first two obs hours
  of 2023-01-01_00/01 (expected).
- 2026-12-07: C6 step 1-2 (`experiments/adaf_vs1/profile_loader.py`, CPU, one process, cold cache): one sample
  7.6 s -> 4.7 s by splitting the parquet managers (background / station obs / analysis; the obs window no longer
  re-reads the 3.7M-point background) and one KD-tree query per instrument. `--verify` (job 28364734): split
  managers give exactly the combined manager's arrays and the new rasterizer exactly `rasterize_points_to_grid`'s
  (PASS on 2 bins). Left: background + analysis reads ≈3.1 s, obs window ≈1.5 s per sample. Validation now
  built with train=False (fixed seeded hold-out per bin, unshuffled sampler, last batch kept).
- 2026-12-07: C6 step 3: `LeanStateManager` (subclass of orca_common's ParquetDataManager) reads ges/anal with only
  lat, lon and the state columns, fill values replaced in numpy, no debug column statistics or position/time
  features; the obs manager reads only the target_vars' instruments (no diag_ps). `--verify` PASS (values and
  dtypes identical to orca_common's manager, jobs 28365167 / 28365514 / 28365575). One sample (CPU, one process):
  7.6 s (start) -> 4.7 (split managers, one KD query) -> 4.0 (lean state read) -> 3.6 (numpy fill replace) -> 3.2 s
  (no ps). 1-GPU profile submitted (job 28365576, `experiments/adaf_vs1/c6_profile_mi300x.sh`, 6 workers).
- 2026-12-07: **C6 1-GPU profile** (job 28365576, 1 MI300X, 12 CPUs, 6 workers, batch 2, 4 days of 2023, 15 min):
  epoch 2 (48 steps) 3.48 s/step vs AD0's 4.42; data wait 2.33 s/step vs 4.14 (67% of the epoch vs 94%);
  GPU work ≈1.15 s/step; peak memory 106 GB vs 142 GB; validation 47 s vs 57 s. Still data-bound: 6 workers
  give ≈7 s per batch each (3.5 s/sample, as the CPU profile). AD-B estimate (4 GPUs, 48 CPUs, 6 workers/GPU,
  fraction 0.5 = 548 steps/epoch): ≈32 min/epoch at ≈420 GB (4 x 106), so --mem 450G.
- 2026-12-07: C0–C6 committed (486b7dd). **AD-B submitted** (user): `experiments/adaf_vs1/ad_b_mi300x.sh`, 1 x 4 MI300X,
  48 CPUs, 450G, 6 workers/GPU, `params_lowres_ocelot3_2p5.yaml` as is (fraction 0.5, ≈548 steps/epoch, 35 valid
  bins), max_epochs 999 so the ≈33 h budget ends it: chain of 3 x 11 h jobs 28389485 -> 28389486 -> 28389487
  (afterany, each resumes from `ckpt.tar`). Expect ≈32 min/epoch, ≈55–60 epochs. Run dir
  `my_data/adaf/adaf_vs1/ad_b`. Do not edit the adaf_rtma checkout while it runs.
- 2026-12-07: **AD-H submitted alongside AD-B** (user, option 4). C8 needs no loader code: the parquet loader
  already uses `GetDataset._heldout_mask` (C0), and EXP was tuned on the same 2345 x 1597 grid, so its
  64–192 px blocks carry over. Only `station_blocking_type` was added to the 2p5 config (default "universal",
  unchanged) so AD-H can override it. AD-H = AD-B + `--hold_out_ratio_min 0.05 --hold_out_ratio_max 0.30
  --hold_out_block_prob 0.3 --station_blocking_type centered --heldout_loss_weight 0.3`, run from the frozen
  worktree `adaf_rtma-adh` (detached at 0011c07): 1-GPU smoke 28389886 (1 epoch of 2 days; the held-out loss
  never ran on the parquet path) -> chain 28389887 (afterok) -> 28389888 -> 28389889. Run dir `adaf_vs1/ad_h`.
- 2026-12-07: C4/C5 written. Branch `feature/urma_2p5_eval` (worktree `adaf_rtma-eval`): `predict_urma_cv03.py`
  writes Aardvark's test format (bins/date=<bin>.pt: lon_deg, lat_deg, y_hat, y_target as normalized
  increments without increment_stats, ges physical, valid_mask; date=<bin>_raw.pt: urmacv_* copied from
  aardvark's `urma_cv03_arrays`) under `my_data/adaf/adaf_vs1/<run>/test_outputs/<tag>/`; job script
  `experiments/adaf_vs1/test_cv03wf_mi300x.sh`. orca-common branch `feature/adaf_urma_eval` (worktree
  `orca-common-adaf`): `AdafUrmaEvaluator(AardvarkEvaluator)`, model key `adaf_urma`, channels remapped from
  metadata.json (no ps), so `ORCA_EVAL_EXPS="adaf_urma@<run>:<tag>:0:0"` with
  `ORCA_COMMON_DIR=.../orca-common-adaf`. Pipeline check on AD0's checkpoint, 8 bins: test 28389909 -> eval 28389910.
- 2026-12-08: **AD-B raced on H100.** The MI300X partition is full (a 757-job queue of 1-GPU jobs from another
  account is backfilling every gap), so no 4-GPU job of ours has started there. Submitted an H100 twin of the AD-B
  chain: `experiments/adaf_vs1/ad_b_h100.sh` (gpu-ai4wp, 2 nodes x 2 H100 = 4 GPUs, same global batch, 24 CPUs and
  260G per node, 6 workers per GPU, env `test_adaf_rtma`, same checkout `git/adaf_rtma` and run dir `ad_b`),
  chain 28438941 -> 28438942 -> 28438943 (afterany, 11 h each). Upstream trains this model on the same grid on
  2 x 2 H100, so GPU memory should fit. Race rule (file `ad_b/.platform`): the first H100 segment to start holds
  the MI300X chain 28389485-87 if its first job is still pending, trains, and cancels it after 30 min of healthy
  training (releases it if training dies before that). If the MI300X job starts first, the H100 segment exits
  and cancels the rest of the H100 chain. AD-H stays MI300X-only for now.
- 2026-12-08: **H100 won the AD-B race.** 28438941 started 00:30 UTC on u20g09 + u23g08, held the MI300X chain,
  and after 30 min of healthy training cancelled it (28389485-87 CANCELLED 01:03). At 32 min all 4 H100 at 100%
  with ≈58 GB of 80 GB in use; only warnings are the expected missing 2022-12-31_22/23 obs partitions. AD-B now
  runs as the H100 chain 28438941 -> 28438942 -> 28438943.
- 2026-12-08: **AD-H and the C4 test moved to H100** (user). New scripts in this worktree:
  `experiments/adaf_vs1/ad_h_smoke_h100.sh` (1 H100), `ad_h_h100.sh` (2 x 2 H100, as `ad_b_h100.sh` without the race
  guard; runs the frozen `adaf_rtma-adh`), `test_cv03wf_h100.sh` (1 H100). Env `test_adaf_rtma`, gpu-ai4wp.
  AD-H smoke 28459841 -> chain 28459842 (afterok) -> 28459843 -> 28459844; test 28459845 (AD0 checkpoint,
  8 bins) -> eval 28389910 (re-pointed). MI300X jobs 28389886-89 and 28389909 held as a fallback.
  **Maintenance:** a system-wide `downtime` reservation starts 2026-12-08 12:00 UTC (all H100, MI300X and
  compute nodes). 28459842 was cut to 8:15 so it can run before it (it resumes from `ckpt.tar` after);
  AD-B's 28438941 ends by 11:30; later segments wait until after the maintenance.
- 2026-12-08: **AD-H smoke passed on H100** (28459841, 7 min, 1 H100): 1 epoch of 24 steps, train loss 0.0204,
  **training held-out loss 0.0956** (the held-out term runs on the parquet path), valid 0.0158, held-out MSE
  0.0573 (analysis 0.0342, GES 0.0575); checkpoints written, no NaN; only the expected missing 2022-12-31_22/23
  partitions. C4 test on H100 also passed (28459845: 8 bins in 89 s) -> eval 28389910. AD-H segment 1
  (28459842, 8:15) is queued.
- 2026-12-08: **C4/C5 pipeline check passed** (test 28459845 on H100 -> eval 28389910, AD0 checkpoint, 8 bins):
  all held-out sections written (post CV, GSI operator, nearest point) with background, URMA 03 and target rows.
  AD0 (2-epoch smoke model) is about the background, as expected: post CV RMSE T 1.523 (bg 1.520, URMA 03 1.260),
  q 0.446 g/kg (0.447, 0.376), u 1.825 (1.878, 1.761), v 1.849 (1.890, 1.754). The maps failed (`KeyError
  'obs_anal'`: ADAF's files carry only URMA's held-out obs, and `plot_map`'s caption read the all-obs RMSE
  unconditionally); fixed in `orca-common-adaf` `vis_0.py` (skip that line when missing), uncommitted.
- 2026-12-08 05:55 UTC: **pending segments merged into one job each** (user: one job long enough to finish, no
  resume segments). AD-B: 28438942/43 cancelled, replaced by 28481374 (22:00 = rest of the 33 h budget after the
  11 h segment 1; afterany:28438941, resumes from `ckpt.tar`). AD-H: 28459843/44 cancelled, replaced by 28481375
  (25:15 = 33 h minus the 7:45 segment 1; afterany:28459842). Both start after the 12:00 maintenance.
- 2026-12-08 ~13:00 UTC: **AD-B and AD-H moved to MI300X** (user: all jobs to MI300X). H100 jobs 28481374/75 and the held
  MI300X AD-H chain 28389886-89 cancelled; single jobs on gpu-ai4wp, 1 x 4 MI300X, `rocm_adaf_venv`, resuming from
  the H100 segment's `ckpt.tar`: AD-B `ad_b_mi300x.sh` 28517768 (22:00), AD-H `ad_h_mi300x.sh` 28517769 (25:15).
  MI300X is ≈4x slower per epoch than 2 x 2 H100 (≈32 vs 8.4 min), so the same 33 h budget gives fewer epochs.
- 2026-12-08 ~13:00 UTC: H100 segment 1 of AD-B (28438941, 11:00) and AD-H (28459842, 7:45) stopped at their limits
  before the maintenance, each leaving `ckpt.tar`. The held AD0 MI300X test 28389909 was cancelled (its H100 twin
  28459845 passed). Only AD-B 28517768 and AD-H 28517769 (MI300X) remain.
- 2026-12-08 22:21 UTC: **AD-H 28517769 failed** after 2:54 on MI300X: a DataLoader worker on rank 3 died with a
  segmentation fault (during the optimizer step). MaxRSS 472 GB against --mem 450G (AD-B 28517768 is at the same
  472 GB), so memory pressure is the likely cause. ckpt.tar from 22:19 (one epoch lost at most). Resubmitted as
  28526693 (700G, 22:20 = the rest of the 33 h budget, resumes from ckpt.tar).
- 2026-12-08 23:45 UTC: **interim tests of the running AD-B and AD-H** (user): their current `best_ckpt.tar` copied to
  `best_ckpt_20261208T2344.tar` (training keeps overwriting the original; AD-B's from 23:39, AD-H's from 23:31), full 2025
  `_cv03wf` test on 1 MI300X (gpu-ai4wp) -> eval (orca-common-adaf, `adaf_urma@<run>:best_ckpt_20261208T2344_2025-01-01_2025-12-31_day8_cv03wf:0:0`):
  AD-B test 28529329 -> eval 28529330; AD-H test 28529331 -> eval 28529332.
- 2026-12-09 00:47 UTC: **interim scores** (evals 28529330 / 28529332 done; added to ocelot3-vs8
  `experiments/urma_2p5_vs8_results.md`). Held-out post CV T/q/u/v: AD-B 1.439 / 0.853 / 1.588 / 1.654,
  AD-H 1.241 / 0.762 / 1.390 / 1.455 (URMA 03 1.317 / 0.885 / 1.697 / 1.746; K2 1.218 / 0.781 / 1.359 / 1.407).
  Nearest point: AD-B 1.904 / 0.952 / 1.766 / 2.061 (T worse than the background, 1.869), AD-H 1.602 / 0.842 /
  1.467 / 1.800. Grid t/q/u/v: AD-B 0.373 / 0.215 / 0.266 / 0.268, AD-H 0.444 / 0.273 / 0.315 / 0.316 (no ps).
  AD-H: best q of any run (post CV) and best T/q/u/v at the nearest point; AD-B: T at stations is its weak point.
- 2026-12-09: **Final tests queued** (user): `afterany` on the training jobs (`max_epochs` 999, so they end at their
  time limit), final `best_ckpt.tar`, tag `final_best_2025-01-01_2025-12-31_day8_cv03wf`, 1 MI300X gpu-ai4wp, 1:00:
  AD-B test 28541172 (after 28517768) -> eval 28541177; AD-H test 28541173 (after 28526693) -> eval 28541178
  (orca-common-adaf). These replace the interim rows in the vs8 results.
- 2026-12-09 12:02: **Second interim test** (user): `best_ckpt.tar` copied to `best_ckpt_20261209T1202.tar`
  (AD-B best from 10:06, AD-H from 10:36); AD-B test 28603182 -> eval 28603187, AD-H 28603183 -> 28603188
  (orca-common-adaf); tag `best_ckpt_20261209T1202_2025-01-01_2025-12-31_day8_cv03wf`.
- 2026-12-09 ~21:00: AD-B and AD-H trainings ended at their time limits (17:28, 20:50). Final tests moved from
  MI300X (28541172/3, est. start 2026-12-10 21:00) to H100 (`test_cv03wf_h100.sh`, ai4wp): AD-B 28638607,
  AD-H 28638608, same `best_ckpt.tar` and tag `final_best_2025-01-01_2025-12-31_day8_cv03wf`; evals 28541177/8
  re-pointed to them. Interim tests ran on MI300X, so final vs interim differences include the GPU type.
- 2026-12-09 ~21:50: **Final scores** (H100 tests, evals 28541177/8 done). Post CV T/q/u/v: AD-B 1.478 / 0.853 /
  1.586 / 1.657, AD-H 1.187 / 0.747 / 1.390 / 1.451. Nearest point: AD-B 1.976 / 0.953 / 1.765 / 2.063, AD-H
  1.549 / 0.822 / 1.469 / 1.801. Grid t/q/u/v: AD-B 0.370 / 0.214 / 0.264 / 0.266, AD-H 0.382 / 0.248 / 0.292 /
  0.294. AD-B's best checkpoint is still the 10:06 one (final vs second interim differs by <= 0.005, H100 vs
  MI300X); AD-H's moved to 20:34 and improved T and q. Results md, presentation md and vs8 charts updated.
