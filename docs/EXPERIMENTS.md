# Experiments

Frozen history of the SegFormer / RETFound / SwinUNETR runs: `test2` … `test18` and `test19` … `test34` (plus
`experiments/legacy_root/` with old root-level leftovers). Those snapshots are evidence: the older ones use the old
flat imports and are **never edited or refactored**. They are excluded from ruff/pytest (`pyproject.toml`). Commit
`0851b69` ("test19") removed `experiments/test2` … `test18` from the working tree; the last committed version of all of
them is in commit `4657305` (`git show 4657305:experiments/test18/experiment.log`,
`git checkout 4657305 -- experiments/test18`). Tracked now: `test19` … `test34`, `benchmarks/`, `reproduction_rtx3060/`, `legacy_root/` and the
`series_*.md` summaries.

## Numbering (chronological, since 2026-12-15)

Ids are assigned by the **start date of the run**, independent of the host: a higher number is always a later run.
Until 2026-12-15 the lab PC (zueps, RTX 3060) and the Tesla P100 numbered their runs independently, so `test19` …
`test22` existed twice, and commit `c196a76` ("experiments_sync_test19-22_from_lab_pc") merged the lab runs into the
directories of the P100 runs. The runs were separated and renumbered by date (`git mv` of the lab files, the P100 and
June files restored from `c196a76^`; file contents were not edited; the next free id is `test35`):

| id | was | run | started | host | mIoU / mDice |
|---|---|---|---|---|---|
| test19 | test19 | SegFormer-B2 base, flat pre-refactor pipeline | 2026-06-18 | lab PC | 0.7029 / 0.8150 |
| test20 | test19 (lab PC) | SegFormer-B2 base re-run, refactored package | 2026-10-08 | lab PC | 0.7125 / 0.8220 |
| test21 | test20 (lab PC) | RETFound + LoRA, 80 epochs | 2026-10-14 | lab PC | 0.6744 / 0.7936 |
| test22 | test21 (lab PC) | RETFound LoRA without detail branch — **FAILED** (disk full) | 2026-10-15 | lab PC | — |
| test23 | test22 (lab PC) | RETFound frozen encoder — **FAILED** (disk full) | 2026-10-15 | lab PC | — |
| test24 | test20 (P100) | SegFormer-B2 + SAM-AdamW | 2026-10-27 | P100 | 0.7035 / 0.8142 |
| test25 | test21 (P100) | SegFormer-B2 + stabilized ASAM | 2026-10-29 | P100 | 0.7005 / 0.8127 |
| test26 | test22 (P100) | Hybrid: base test24 + IRF expert | 2026-11-01 | P100 | 0.7233 / 0.8306 |
| test27 | test23 (P100) | RETFound + LoRA, 25 epochs | 2026-11-03 | P100 | 0.6868 / 0.8023 |
| test28 | test24 (P100) | Foundation hybrid: base test27 + IRF expert of test26 | 2026-11-04 | P100 | 0.7096 / 0.8211 |
| test29 | — (new) | Hybrid: base test19 + new IRF expert (`test19-expert`), replace | 2026-12-15 | lab PC | 0.7142 / 0.8238 |
| test30 | — (new) | RETFound + LoRA r=16 without detail branch, 25 epochs (ablation) | 2026-12-17 | lab PC | 0.6057 / 0.7333 |
| test31 | — (new) | RETFound frozen encoder (LoRA rank 0), detail branch kept, 25 epochs (ablation) | 2026-12-17 | lab PC | 0.5801 / 0.7125 |
| test32 | — (new) | SwinUNETR 3D, self-supervised pretrained encoder, 300 epochs | 2026-12-20 | lab PC | 0.5695 / 0.7009 |
| test33 | — (new) | SegFormer-B2, 2D input: test20 recipe with the centre slice repeated three times (ablation) | 2026-12-25 | lab PC | 0.7203 / 0.8277 |
| test34 | — (new) | Three binary MiT-B0 experts without a base: IRF of test26, new SRF and PED; Platt calibration, highest confidence wins | 2026-12-26 | lab PC | 0.7282 / 0.8324 |

`test26-calibrated` (2026-11-02) is a post-processing calibration of test26 and has no id of its own. The full mapping
(commits, run times, host run directories, checkpoint locations, notes) is `docs/results/test_numbering.csv`; per-record
provenance and the source of every number: `docs/results/all_experiments.csv` (regenerate with
`python scripts/build_results_csv.py`). Quote results by the new id; the old ids occur only in the mapping.

* **Host directories keep their old names.** `outputs/runs/<timestamp>_testN/` and `outputs/series/` on zueps and the
  P100, the log lines that mention them and the defaults in `octseg/calibrate_postprocess.py`,
  `octseg/pipeline_hybrid.py`, `run_*_p100.*` and the benchmark logs point at those host paths (e.g.
  `2026-10-27_14-57-10_test20` = test24); `test_numbering.csv` (`host_run_dir`) translates them.
* **Start new runs only after `git pull`.** `get_next_experiment_name()` counts the `experiments/testN` directories and
  the index below; a host that has not pulled still has the old directories and would promote into a wrong id.
* Failed runs keep their id (test22, test23). Runs that were never promoted have no id: the 80-epoch SegFormer-B2 run
  `outputs\runs\2026-10-03_15-38-25_run` (zueps, 2026-10-03, mIoU 0.7169 / mDice 0.8255, commit `784f4a9`). The IRF
  expert `outputs\runs\2026-12-15_16-46-09_test19-expert` keeps its host name (it belongs to the test19 base) but is part
  of `test29`, the hybrid built on it.


## Index

Final numbers come from the `experiment.log` of each run (the first log line names the original run directory and the
GPU: the Windows lab machine for `test2` … `test23`, the Tesla P100 for `test24` … `test28`, zueps RTX 3060 for
`test29` … `test34`; the test34 numbers come from `test/calibrated/metrics.yaml`). Column "original run" is
that run directory on the host (before the renumbering of 2026-12-15 its `_testN` suffix was the old id).

| dir | original run | backbone | final mIoU / mDice |
|---|---|---|---|
| test2 | run_2026-05-17_09-35-47 | mit-b2 | 0.7125 / 0.8220 |
| test3 | run_2026-05-18_11-08-54 | mit-b2 | 0.7149 / 0.8247 |
| test4 | run_2026-05-19_09-35-43 | mit-b2 | 0.6879 / 0.8047 |
| test5 | run_2026-05-19_22-53-23 | mit-b2 | 0.7322 / 0.8378 |
| test6 | run_2026-05-20_09-10-48 | mit-b3 | 0.6897 / 0.8047 |
| test7 | run_2026-05-20_19-17-35 | mit-b3 | 0.6850 / 0.7987 |
| test8 | run_2026-05-21_09-00-18 | mit-b3 | 0.7080 / 0.8189 |
| test9 | run_2026-05-22_09-53-35 | mit-b2 | 0.7409 / 0.8434 |
| test10 | run_2026-05-26_08-11-36 | mit-b3 | 0.6844 / 0.8014 |
| test11-gold | run_2026-05-29_13-59-49 | mit-b2 | 0.7529 / 0.8521 |
| test12 | run_2026-06-01_19-28-20 | — (only log + metrics.png) | — |
| test13 | run_2026-06-02_02-38-14 | mit-b2 | 0.7186 / 0.8273 |
| test14 | run_2026-06-02_22-51-11 | mit-b2 | 0.7405 / 0.8431 |
| test15 | run_2026-06-03_09-48-00 | mit-b2 | 0.7013 / 0.8147 |
| test16 | run_2026-06-06_07-58-47 | mit-b2 | 0.7037 / 0.8169 (first "Final" line) |
| test17 | run_2026-06-06_21-26-47 | mit-b3 | — (no "Final mIoU" line) |
| test18 | run_2026-06-08_10-31-03 | mit-b2 | 0.6990 / 0.8118 |
| test19 | run_2026-06-18_22-22-31 | mit-b2 | 0.7029 / 0.8150 (base only; its hybrid is test29) |
| test20 | 2026-10-08_21-54-27_test19 | mit-b2 (refactored package, `configs/base.yaml`) | 0.7125 / 0.8220 |
| test21 | 2026-10-14_15-33-33_test20 | RETFound-OCT ViT-L/16 + LoRA r=16 (MiT-B0 detail branch), 80 epochs | 0.6744 / 0.7936 |
| test22 | 2026-10-15_15-44-20_test21 | RETFound LoRA without detail branch — FAILED after epoch 1 (disk full) | — |
| test23 | 2026-10-15_16-02-22_test22 | RETFound frozen encoder — FAILED after epoch 1 (disk full) | — |
| test24 | 2026-10-27_14-57-10_test20 | mit-b2 (SAM-AdamW) | 0.7035 / 0.8142 |
| test25 | 2026-10-29_21-17-23_test21 | mit-b2 (Stabilized ASAM, decoupled post-proc) | 0.7005 / 0.8127 |
| test26 | 2026-11-01_15-44-27_test22 | Hybrid (Base test24 mit-b2 + IRF Expert mit-b0, replace) | 0.7233 / 0.8306 |
| test26-calib | 2026-11-01_15-44-27_test22 | Hybrid test26 + 3D Volumetric Consistency Filter ($z \ge 2$) | 0.7239 / 0.8310 |
| test27 | 2026-11-03_07-20-02_test23 | RETFound-OCT ViT-L/16 + LoRA r=16 (MiT-B0 detail branch), 25 epochs | 0.6868 / 0.8023 |
| test28 | 2026-11-04_12-25-58_test24 | Foundation Hybrid (Base test27 RETFound + IRF Expert mit-b0 from test26, replace, 3D filter $z \ge 2$) | 0.7096 / 0.8211 |
| test29 | 2026-12-15_16-46-09_test19-expert (expert); 2026-12-16_08-28-20_test19-sweep | Hybrid (Base test19 mit-b2 + new IRF Expert mit-b0, replace) | 0.7142 / 0.8238 |
| test30 | 2026-12-17_12-12-13_test30 | RETFound-OCT ViT-L/16 + LoRA r=16 without MiT-B0 detail branch, 25 epochs (ablation) | 0.6057 / 0.7333 |
| test31 | 2026-12-17_20-33-13_test31 | RETFound-OCT ViT-L/16 frozen encoder (LoRA rank 0, MiT-B0 detail branch kept), 25 epochs (ablation) | 0.5801 / 0.7125 |
| test32 | 2026-12-20_00-00-06_swin-unetr-3d | SwinUNETR 3D (MONAI, `feature_size` 48, pretrained `model_swinvit.pt`), 300 epochs | 0.5695 / 0.7009 |
| test33 | 2026-12-25_19-55-29_test33 | mit-b2, 2D input (centre slice repeated three times, `configs/base_2d.yaml`), 80 epochs (ablation of test20) | 0.7203 / 0.8277 |
| test34 | 2026-12-26_08-12-25_srf_expert; 2026-12-26_11-33-28_ped_expert; outputs/three_experts/{calibration_val,test,val} | Three binary mit-b0 experts without a base (IRF of test26, new SRF and PED), Platt calibration, `configs/three_experts.yaml` | 0.7282 / 0.8324 (calibrated, the registered main result) |

No checkpoint (`*.pth`) exists in this repository (they are gitignored). test11-gold, test18 and test19 can only be
re-evaluated on the lab machine that holds them; the locations of all later checkpoints (zueps `outputs\runs\` and
`outputs\p100_models\`, P100 `outputs/runs/`) are listed per run in `docs/results/test_numbering.csv`.

## New runs and promotion to history

New runs are written to `outputs/runs/<timestamp>_<name>/` (gitignored) by `python -m octseg.pipeline` /
`python -m octseg.train_expert`. Each run directory contains `config.yaml` (resolved config), `git.txt`
(commit + `git status --porcelain`), `src/` (code snapshot), `requirements.txt`, `splits/`, `experiment.log`,
`metrics.yaml`, `predictions.png`, `metrics.png`, `attention_maps/` (SegFormer only) and `best_model.pth`.

Promotion is automatic with `python -m octseg.pipeline --promote` (used by `scripts/run.sh` / `scripts/run.bat`
and by `python -m octseg.run_series`):

* without `--name`, the run is named by `octseg.runs.get_next_experiment_name()`: `test<N+1>`, where N is the
  highest `testN` found in this file's index table (rows starting with `| testN`) **or** among `experiments/testN*`
  directories (a promoted but not yet indexed run still counts). With `--name foo` the run is promoted to
  `experiments/foo`;
* after evaluation and archiving, `promote_run_to_experiment` copies the run directory to `experiments/<name>/`
  without `*.pth` / `*.pt` (and `__pycache__`).

Then add a row to the index table above. Keep the checkpoint outside git (lab disk) and note its path here. Planned
runs must **not** be written as `| testN` table rows before they exist: the auto-numbering would skip their numbers.

Manual promotion of an older run (Windows: `robocopy <run> experiments\<name> /E /XF *.pth *.pt`):

```bash
rsync -a --exclude '*.pth' --exclude '*.pt' outputs/runs/<run>/ experiments/<name>/
```

`python -m octseg.run_series --configs a.yaml b.yaml …` runs several configs one after another as consecutive
`testN` experiments and writes the summary table to `experiments/series_<first>-<last>.md`.

## test19 — SegFormer-B2 base (2026-06-18, lab machine)

Source: `experiments/test19/experiment.log` (old flat-import pipeline, NVIDIA GeForce RTX 3060, 12 GB;
original run directory `experiments\run_2026-06-18_22-22-31` on the lab machine, which also holds `best_model.pth`).
Snapshot `config.py`: `nvidia/mit-b2`, 2.5D, LR 5e-5, 80 epochs, 15 warm-up epochs, dropout 0.2, Focal (γ = 3,
dynamic weights) + Tversky (α = 0.1, β = 0.9), Boundary Loss off, TTA scales 0.8 / 1.0 / 1.2,
`CLASS_THRESHOLDS = {1: 0.30, 2: 0.40, 3: 0.40}`, `MIN_REGION_SIZE = 50` (the current `configs/base.yaml` uses
SRF/PED 0.80 and 80 px).

**Test split (674 slices), HD95 policy `skip`:** mIoU **0.7029** | mDice **0.8150** | mHD95 **73.75** |
mASD **25.62** | parameters 27.35 M

| class | IoU | Dice | HD95 | ASD | regions GT / pred |
|---|---|---|---|---|---|
| IRF (1) | 0.5335 | 0.6958 | 50.14 | 10.90 | 8.9 / 4.5 |
| SRF (2) | 0.6981 | 0.8222 | 94.33 | 37.60 | 1.3 / 1.5 |
| PED (3) | 0.6082 | 0.7564 | 76.77 | 28.37 | 1.3 / 1.6 |

**Training (validation, HD95 policy `penalty100`):** best val mIoU **0.7261** at epoch 69 (checkpoint kept);
val mIoU stays between 0.7039 and 0.7261 from epoch 52 on, i.e. the curve plateaus after ~epoch 55 (epoch 80:
0.7231). Compared with test18 (0.6990 / 0.8118) the base is +0.0039 mIoU; IRF stays the weakest class
(Dice 0.6958, under-segmented: 4.5 predicted vs 8.9 GT regions per slice).

**IRF expert and hybrid on this base:** see test29 (trained and evaluated on zueps, 2026-12-15 … 16).

## test20 — SegFormer-B2 base re-run in the refactored package (2026-10-08, lab machine)

Source: `experiments/test20/` (host run directory `outputs\runs\2026-10-08_21-54-27_test19` on the lab PC zueps, where
the run was still called `test19`; NVIDIA GeForce RTX 3060, 12 GB; recipe `configs/base.yaml` in the refactored `octseg`
package, repository commit `861adc6` at run time). The checkpoint stays on zueps.

Snapshot `config.yaml`: `nvidia/mit-b2`, 2.5D, LR 5e-5, weight decay 0.05, 80 epochs, 15 warm-up epochs, dropout 0.2,
batch 8 x 4 accumulation steps (effective 32, AMP), Focal (γ = 3, dynamic weights) + Tversky (α = 0.1, β = 0.9),
Boundary Loss off, TTA scales 0.8 / 1.0 / 1.2, thresholds IRF 0.30 / SRF 0.80 / PED 0.80, `MIN_REGION_SIZE = 80`.

**Test split (674 slices), HD95 policy `skip`:** mIoU **0.7125** | mDice **0.8220** | mHD95 **72.63** |
mASD **25.35** | parameters 27.35 M

| class | IoU | Dice | HD95 | ASD | regions GT / pred |
|---|---|---|---|---|---|
| IRF (1) | 0.5284 | 0.6914 | 51.09 | 10.08 | 8.9 / 3.9 |
| SRF (2) | 0.7065 | 0.8280 | 93.07 | 39.24 | 1.3 / 1.5 |
| PED (3) | 0.6426 | 0.7824 | 73.72 | 26.75 | 1.3 / 1.5 |

**Training (validation, HD95 policy `penalty100`):** best val mIoU **0.7233** at epoch 73; 11 h 24 min of training
plus about 3 min of test evaluation; peak training VRAM 9374 MB. Compared with test19 (0.7029 / 0.8150) it is
+0.0096 mIoU, but the post-processing differs (test19: SRF/PED threshold 0.40, 50 px), so the difference is not a
clean estimate of seed variance. No IRF expert or hybrid was run on this base.

Artifacts committed in `experiments/test20/`: `metrics.yaml`, `metrics.png`, `predictions.png`, `failures/`,
`attention_maps/` (MiT-B2 blocks 0..15 for slices 283 / 331 / 556), `config.yaml`, `git.txt`, `requirements.txt`,
`splits/`, `src/` snapshot, `experiment.log`.

## test21 — RETFound-OCT ViT-L/16 + LoRA, 80 epochs (2026-10-14, lab machine)

Source: `experiments/test21/` (host run directory `outputs\runs\2026-10-14_15-33-33_test20` on zueps; first run of the
series `outputs\series\2026-10-14_15-27-36_series`, summary `experiments/series_test21-test21.md`; recipe
`configs/retfound_lora.yaml` as of that date: `EPOCHS: 80`, `WARMUP_EPOCHS: 10`; NVIDIA GeForce RTX 3060; repository
commit `0fb89aa`). The checkpoint stays on zueps.

Model & training: `ARCH: retfound`, RETFound-MAE-OCT ViT-L/16 (`YukunZhou/RETFound_mae_natureOCT`), LoRA r = 16
(alpha 32, dropout 0.1, LoRA LR 2e-4), decoder dim 256, MiT-B0 detail branch; **308.40M parameters, 4.25M trainable
(1.4%)**; 2.5D, AdamW LR 1e-4, weight decay 0.05, batch 8 x 4, AMP; test thresholds IRF 0.30 / SRF 0.80 / PED 0.80,
min region 80 px. About 24 h of training (≈ 18 min per epoch) plus 11 min of test evaluation; peak training VRAM 5868 MB.
Validation: best mIoU **0.7151** at epoch 56 (checkpoint used for test), epoch 25: 0.6943, epoch 80: 0.7083.

**Test results (674 slices, Cirrus / Spectralis / Topcon, HD95 policy `skip`):**
* Overall: **mIoU 0.6744**, **mDice 0.7936**, **mHD95 71.52 mm**, **mASD 25.47 mm**
* Class 0 (Background): IoU 0.9684, Dice 0.9839
* Class 1 (IRF): IoU 0.5113, Dice 0.6767 (HD95: 48.02 mm, ASD: 13.13 mm, regions GT/pred: 8.9 / 4.5)
* Class 2 (SRF): IoU 0.6122, Dice 0.7595 (HD95: 89.02 mm, ASD: 34.17 mm, regions GT/pred: 1.3 / 1.7)
* Class 3 (PED): IoU 0.6057, Dice 0.7544 (HD95: 77.51 mm, ASD: 29.13 mm, regions GT/pred: 1.3 / 2.0)

**Key Takeaways:** the full 80-epoch schedule is **worse** on test than the same recipe interrupted after 25 epochs on
the P100 (test27: 0.6868 / 0.8023), and both stay below the SegFormer-B2 runs (test20: 0.7125, test24: 0.7035).

Artifacts committed in `experiments/test21/`: `metrics.yaml`, `metrics.png`, `predictions.png`, `failures/`,
`config.yaml`, `git.txt`, `splits/`, `src/` snapshot, `experiment.log`.

## test22 — RETFound LoRA without detail branch (2026-10-15, lab machine) — FAILED

Source: `experiments/test22/` (host run directory `outputs\runs\2026-10-15_15-44-20_test21` on zueps; second run of the
series `outputs\series\2026-10-14_15-27-36_series`; recipe `configs/retfound_lora_nodetail.yaml`: LoRA r = 16,
`RETFOUND_DETAIL_BRANCH: false`, 3.67M / 307.82M parameters trainable). Epoch 1 took about 17 min (val mIoU 0.1792);
saving the checkpoint then crashed (`RuntimeError: [enforce fail at inline_container.cc:672] . unexpected pos 735593280
vs 735593168`, full `C:` disk of the lab PC, see `docs/INFRASTRUCTURE.md`). No evaluation, no `metrics.yaml`; the partial
`best_model.pth` on zueps is unusable. The ablation was rerun as test30 (see "test30 / test31" below). Committed: `config.yaml`,
`experiment.log`, `git.txt`, `splits/`, `src/` snapshot.

## test23 — RETFound frozen encoder (2026-10-15, lab machine) — FAILED

Source: `experiments/test23/` (host run directory `outputs\runs\2026-10-15_16-02-22_test22` on zueps; third run of the
series; recipe `configs/retfound_frozen.yaml`: `RETFOUND_LORA_RANK: 0`, detail branch on, 1.89M / 306.04M parameters
trainable). Epoch 1 took about 7 min (val mIoU 0.0015); the checkpoint save crashed the same way (`unexpected pos
192203904 vs 192203792`). No evaluation, no `metrics.yaml`; rerun finished as test31 (see "test30 / test31" below). Committed: `config.yaml`, `experiment.log`, `git.txt`, `splits/`, `src/` snapshot.

## test24 — SegFormer-B2 + SAM-AdamW (2026-10-28, Tesla P100)

Source: `experiments/test24/` (host run directory `outputs/runs/2026-10-27_14-57-10_test20`; recipe
`configs/sam_adamw.yaml`, which the snapshot `config.yaml` reproduces; reproduced end-to-end under refactored
`octseg.pipeline --promote` on Tesla P100 16GB, Ubuntu 24.04, PyTorch 2.6.0+cu124).

Snapshot `config.yaml`: `nvidia/mit-b2`, 2.5D, LR 5e-5, 80 epochs, 15 warm-up epochs, dropout 0.2, Focal (γ = 3,
dynamic weights) + Tversky (α = 0.1, β = 0.9), `USE_SAM: true`, `SAM_RHO: 0.05`, `BATCH_SIZE: 10`,
`ACCUMULATION_STEPS: 3` (effective batch 30, saturated 15.1 GB / 16.0 GB VRAM), TTA scales 0.8 / 1.0 / 1.2,
clinical post-processing (thresholds: IRF 0.30, SRF 0.80, PED 0.80, `MIN_REGION_SIZE` 80).

**Test results (evaluation on test set, 674 slices across Cirrus, Spectralis, Topcon):**
* Overall: **mIoU 0.7035**, **mDice 0.8142**, **mHD95 73.58 mm**, **mASD 25.42 mm**
* Class 0 (Background): IoU 0.9714, Dice 0.9855
* Class 1 (IRF): IoU 0.5035, Dice 0.6698 (HD95: 51.87 mm, ASD: 12.12 mm)
* Class 2 (SRF): IoU **0.7216**, Dice **0.8383** (HD95: 93.25 mm, ASD: 36.83 mm) — *beats test19 (0.6967 / 0.8212)*
* Class 3 (PED): IoU **0.6174**, Dice **0.7634** (HD95: 75.63 mm, ASD: 27.31 mm) — *beats test19 (0.6111 / 0.7586)*

**Key Takeaway vs test19 Baseline:**
SAM-AdamW enforces loss surface flatness ($\min_w \max_{\|\epsilon\|_2 \le \rho} \mathcal{L}(w + \epsilon)$),
significantly improving boundary precision metrics (**mHD95 dropped from 75.31 mm to 73.58 mm**, **mASD dropped from 27.24 mm to 25.42 mm**)
and boosting SRF (+1.71% Dice) and PED (+0.48% Dice) generalization across scanner domains.

Artifacts committed in `experiments/test24/`: `metrics.yaml`, `metrics.png`, `predictions.png`,
`failures/` (top 5 worst slices), `attention_maps/` (MiT-B2 blocks 0..15 attention rollout overlays), `src/` snapshot.


## test25 — SegFormer-B2 + Stabilized ASAM & Decoupled Post-Processing (2026-10-29, Tesla P100)

Source: `experiments/test25/` (host run directory `outputs/runs/2026-10-29_21-17-23_test21`, recipe `configs/test25.yaml`
(named `configs/test21.yaml` before the renumbering), promoted via `octseg.pipeline --promote` on Tesla P100 16GB,
Ubuntu 24.04, PyTorch 2.6.0+cu124).

Snapshot `config.yaml`: `nvidia/mit-b2`, 2.5D, LR 5e-5, 80 epochs, 15 warm-up epochs, dropout 0.2, Focal ($\gamma = 2.0$,
static weights `[0.2, 5.0, 2.0, 2.0]`) + Tversky ($\alpha = 0.2, \beta = 0.8$), `USE_SAM: true`, `SAM_ADAPTIVE: true`,
`SAM_RHO: 0.5`, `SAM_ETA: 0.01`, `BATCH_SIZE: 10`, `ACCUMULATION_STEPS: 3` (effective batch 30, peak VRAM 11.76 GB),
TTA scales 0.8 / 1.0 / 1.2, decoupled post-processing (`CLASS_MIN_REGION_SIZES: {1: 20, 2: 80, 3: 80}`, `IRF_OPEN: false`,
thresholds: IRF 0.25, SRF 0.80, PED 0.80).

**Test results (evaluation on test set, 674 slices across Cirrus, Spectralis, Topcon):**
* Overall: **mIoU 0.7005**, **mDice 0.8127**, **mHD95 71.67 mm**, **mASD 25.33 mm** | Parameters: 27.35 M
* Class 0 (Background): IoU 0.9737, Dice 0.9867
* Class 1 (IRF): IoU **0.5451**, Dice **0.7056** (HD95: **47.34 mm**, ASD: **10.26 mm**, regions GT/pred: 8.9 / 5.3) — *beats test24 (0.5035 / 0.6698, HD95 51.87 mm)*
* Class 2 (SRF): IoU 0.7150, Dice 0.8338 (HD95: 90.99 mm, ASD: 40.66 mm, regions GT/pred: 1.3 / 1.5)
* Class 3 (PED): IoU 0.5681, Dice 0.7246 (HD95: 76.68 mm, ASD: 25.07 mm, regions GT/pred: 1.3 / 1.7)

**Key Takeaways & Analysis:**
- **IRF Recovery:** Scale-invariant ASAM perturbation ($T_w = |w| + \eta$, $\rho = 0.5, \eta = 0.01$) prevented over-smoothing of delicate micro-cyst representations. Combined with decoupled area filtering (20 px min region) and disabling destructive morphological opening (`IRF_OPEN: false`), IRF IoU jumped from 0.5035 to **0.5451** (+4.16%) and IRF Dice jumped from 0.6698 to **0.7056** (+3.58%).
- **Boundary Metric Record:** Achieved lowest **mHD95 (71.67 mm)** and IRF HD95 (**47.34 mm**) across all modern benchmark runs, with IRF predicted regions rising to 5.3 per slice (approaching ground truth 8.9).
- **Trade-off:** High clinical weighting for IRF (weight 5.0 vs 2.0 for SRF/PED, threshold 0.25 vs 0.80) slightly conservative on PED Dice (0.7246 vs 0.7634 in test24).

Artifacts committed in `experiments/test25/`: `metrics.yaml`, `metrics.png`, `predictions.png`, `failures/` (top 5 worst slices), `attention_maps/` (SRF, IRF, PED rollout overlays), `src/` snapshot.

## test26 — Turnkey Hybrid Ensemble: Base test24 + IRF Expert (2026-11-01, Tesla P100)

Source: `experiments/test26/` (host run directory `outputs/runs/2026-11-01_15-44-27_test22` generated and promoted by `octseg.pipeline_hybrid --base-weights outputs/runs/2026-10-27_14-57-10_test20/best_model.pth --promote` — that base directory is test24 — on Tesla P100 16GB, Ubuntu 24.04, PyTorch 2.6.0+cu124).

Pipeline & Architecture:
* **Base Model:** Frozen test24 SegFormer-B2 (SAM-AdamW, 80 epochs).
* **IRF Specialist Expert:** Dedicated binary `nvidia/mit-b0` SegFormer (2.5D, LR 5e-5, 60 epochs, batch 16 x accum 2, class weights `[1.0, 8.0]`, Focal $\gamma = 2.0$ + Tversky $\alpha = 0.3, \beta = 0.7$, IRF threshold 0.25).
* **Validation Sweep (`sweep.yaml`):** Automated 14-variant sweep across blending modes (linear weights 0.3..0.6, confidence-based, max, hard, replace) on validation split. `select_best` selected mode **`replace`** (val mIoU 0.7329, mDice 0.8325, val IRF Dice 0.6439 vs base 0.5823: +6.16% improvement with zero degradation to SRF/PED).
* **Test Policy (`replace`):** Retains base test24 predictions for SRF and PED unchanged; discards base IRF; writes expert IRF (threshold 0.25, min region 12 px) over background only.

**Test results (evaluation on test set, 674 slices across Cirrus, Spectralis, Topcon):**
* Overall: **mIoU 0.7233**, **mDice 0.8306**, **mHD95 73.82 mm**, **mASD 24.24 mm**
* Class 0 (Background): IoU 0.9756, Dice 0.9877
* Class 1 (IRF): IoU **0.5786**, Dice **0.7331** (HD95: 52.60 mm, ASD: **8.59 mm**, regions GT/pred: 8.9 / 5.7) — *+6.33% Dice over test24, +2.75% over test25*
* Class 2 (SRF): IoU **0.7216**, Dice **0.8383** (HD95: 93.25 mm, ASD: 36.83 mm, regions GT/pred: 1.3 / 1.6) — *100% preserved peak from test24*
* Class 3 (PED): IoU **0.6174**, Dice **0.7634** (HD95: 75.63 mm, ASD: 27.31 mm, regions GT/pred: 1.3 / 1.5) — *100% preserved peak from test24*

**Key Takeaways & Significance:**
- **Best-of-Both-Worlds Performance:** Solves the multi-class trade-off by decoupling macro-lesion detection (SRF Dice 0.8383, PED Dice 0.7634 preserved exactly from test24) from micro-cystic IRF detection.
- **Massive IRF Breakthrough:** IRF Dice jumped from 0.6698 (test24) to **0.7331** (+6.33% absolute) and IRF IoU rose to **0.5786** (+7.51% absolute). IRF predicted regions rose to 5.7 per slice (closest to 8.9 GT of all runs).
- **New Project Milestone:** Overall mIoU reached **0.7233** and mDice reached **0.8306**, establishing the highest overall multi-class metric scores across all reproducible modern pipeline runs at that time (test34 is higher since 2026-12-26: 0.7282 / 0.8324).

Artifacts committed in `experiments/test26/`: `metrics.yaml`, `sweep.yaml`, `predictions.png`, `expert/` snapshot (`best_model.pth` excluded), `expert_config.yaml`, `src/` snapshot.


## test26-calibrated — 3D Volumetric Consistency Filter & Calibration (2026-11-02, Tesla P100)

Source: Evaluated on frozen test set (674 slices across Cirrus, Spectralis, Topcon) applying post-processing calibration
over the test26 Turnkey Hybrid predictions (`octseg.calibrate_postprocess` / `configs/calibrated_hybrid.yaml`).

Pipeline & Calibration Configuration:
* **Base & Expert Checkpoints:** Identical to test26 (base = the test24 checkpoint, expert = `expert/best_model.pth` of test26; checkpoints are not in git, their locations are in `docs/results/test_numbering.csv`).
* **Volumetric Consistency Filtering:** Enabled (`USE_VOLUMETRIC_FILTER: true`, `VOLUMETRIC_MIN_SLICES: 2`). Reconstructs 3D patient volumes, analyzes 26-connected spatial components, and discards isolated false positives spanning fewer than 2 consecutive B-scans along the $Z$ axis.
* **Sharpening Adjustment:** Disabled PED unsharp masking (`PED_SHARPEN_FACTOR: 0.0`), preventing noisy high-frequency RPE lifts on speckle-heavy slices.

**Test results (evaluation on test set, 674 slices across Cirrus, Spectralis, Topcon):**
* Overall: **mIoU 0.7239**, **mDice 0.8310**, **mHD95 72.71 px**, **mASD 23.14 px** (test26: 73.82 / 24.24 px)
* Class 0 (Background): IoU 0.9758, Dice 0.9878
* Class 1 (IRF): IoU **0.5771**, Dice **0.7319** (HD95: 58.13 px, ASD: 8.18 px, regions GT/pred: 8.9 / 5.2)
* Class 2 (SRF): IoU **0.7223**, Dice **0.8387** (HD95: 85.21 px, ASD: 34.59 px, regions GT/pred: 1.3 / 1.5)
* Class 3 (PED): IoU **0.6203**, Dice **0.7656** (HD95: 74.81 px, ASD: 26.65 px, regions GT/pred: 1.3 / 1.4)

**Key Takeaways:**
- Against test26: mIoU +0.0006, mDice +0.0004, mHD95 -1.11 px, mASD -1.10 px. The gain in mHD95 comes from SRF (-8.04 px);
  PED changes by -0.82 px, and IRF HD95 gets **worse** by 5.52 px (52.61 → 58.13).
- IRF Dice drops slightly (0.7331 → 0.7319), so the 3D filter does not leave the expert output untouched; PED Dice rises
  (0.7634 → 0.7656).
- Highest pooled mIoU / mDice of the runs made with the current `octseg` package until test34 (0.7282 / 0.8324);
  test11-gold (old pipeline) stays higher (0.7529 / 0.8521). The mean fluid Dice per test patient is not higher than that of
  test20 with the same clean-up (-0.0054, 95% interval [-0.0687, +0.0461]).

**Provenance and correction (2026-12-25):** the numbers above come from the re-evaluation on the RTX 3060,
`experiments/reproduction_rtx3060/test26-calibrated/metrics.yaml` (HD95 policy `skip`). They agree with the uncommitted
`metrics.yaml` on the P100 host (`outputs/runs/calibrated_test22_eval/`, 2026-11-03 07:13 UTC: mIoU 0.7239 / mDice 0.8310,
mHD95 72.69, IRF / SRF / PED HD95 58.05 / 85.21 / 74.80). Until 2026-12-25 this section stated mHD95 71.21, IRF HD95 52.60,
PED HD95 75.63, IRF Dice 0.7331 and PED Dice 0.7634; no artifact of the calibrated run supports them, and the per-class
values are those of the uncalibrated test26. The val-only grid search is `outputs/calibration/2026-11-02_14-59-01/`.

---

## test27 — RETFound-OCT ViT-L/16 + LoRA (2026-11-03, Tesla P100)

Source: `experiments/test27/` (host run directory `outputs/runs/2026-11-03_07-20-02_test23` trained with `configs/retfound_lora.yaml`
on Tesla P100 16GB, Ubuntu 24.04, PyTorch 2.6.0+cu124; promoted to `experiments/test27`; standalone test evaluation
log in `experiments/test27/eval_standalone.log`).

Model & training:
* **Architecture:** `ARCH: retfound`, RETFound-MAE-OCT ViT-L/16 (`YukunZhou/RETFound_mae_natureOCT`), LoRA r = 16
  (alpha 32, dropout 0.1, LoRA LR 2e-4), tap layers 5/11/17/23, decoder dim 256, MiT-B0 detail branch
  (`RETFOUND_DETAIL_BRANCH: true`). **308.40M parameters, 4.25M trainable (1.4%).**
* **Training:** 2.5D, AdamW LR 1e-4, weight decay 0.05, batch 8 x accum 4, AMP. The resolved `experiments/test27/config.yaml`
  still holds the original schedule (`EPOCHS: 80`, `WARMUP_EPOCHS: 10`), but the run was **interrupted by the user after epoch 25**
  (about 1 h per epoch on the P100); `configs/retfound_lora.yaml` now caps training at `EPOCHS: 25`, `WARMUP_EPOCHS: 3`.
  The 80-epoch cosine schedule therefore never decayed: validation mIoU was still fluctuating (0.6178-0.6984 over epochs 15-25),
  best **0.6984 at epoch 22** (checkpoint used for test; epoch 25: 0.6929). Loss: Focal ($\gamma = 3$) + Tversky
  ($\alpha = 0.1, \beta = 0.9$), Boundary Loss off. Test evaluation (`eval_standalone.log`): TTA 0.8/1.0/1.2, thresholds
  IRF 0.30 / SRF 0.80 / PED 0.80, IRF opening, min region 80 px; `octseg.evaluate` does not apply the 3D volumetric filter.

**Test results (674 slices, Cirrus / Spectralis / Topcon, HD95 policy `skip`):**
* Overall: **mIoU 0.6868**, **mDice 0.8023**, **mHD95 73.45 mm**, **mASD 26.06 mm**
* Class 0 (Background): IoU 0.9681, Dice 0.9838
* Class 1 (IRF): IoU **0.4951**, Dice **0.6623** (HD95: 51.39 mm, ASD: 13.82 mm, regions GT/pred: 8.9 / 3.8)
* Class 2 (SRF): IoU **0.6735**, Dice **0.8049** (HD95: 88.34 mm, ASD: 35.10 mm, regions GT/pred: 1.3 / 1.8)
* Class 3 (PED): IoU **0.6106**, Dice **0.7583** (HD95: 80.64 mm, ASD: 29.25 mm, regions GT/pred: 1.3 / 1.8)

**Key Takeaways:**
- The foundation encoder with only 1.4% trainable parameters reaches **0.6868 mIoU** after 25 epochs, but stays
  **below test19** (SegFormer-B2, 0.7029 mIoU, 0.6958 IRF Dice) and test24 (0.7035): IRF Dice 0.6623 is the weak class
  (under-segmentation: 3.8 predicted vs 8.9 GT regions per slice), SRF (0.8049) and PED (0.7583) are close to the SegFormer-B2 runs.
- Cost: forward 467.79 ms (2.14 FPS) and pipeline 2840.45 ms per slice on Tesla P100 (see benchmark below), roughly
  4.8x the forward time of SegFormer-B2.
- The full 80-epoch schedule on the lab PC (test21) is lower still (0.6744 / 0.7936).
- It serves as the base model for test28 (hybrid with the test26 IRF expert).

Artifacts committed in `experiments/test27/`: `metrics.yaml`, `metrics.png`, `predictions.png`, `config.yaml`,
`experiment.log`, `eval_standalone.log`, `failures/` (`best_model.pth` excluded).


## test28 — Foundation Hybrid: RETFound-OCT base + MiT-B0 IRF Expert (2026-11-04, Tesla P100)

Source: `experiments/test28/` (host run directory `2026-11-04_12-25-58_test24` produced and promoted by `octseg.pipeline_hybrid` with
`configs/foundation_hybrid.yaml` on Tesla P100 16GB; `--base-weights outputs/runs/2026-11-03_07-20-02_test23/best_model.pth` (= test27),
`--expert-weights outputs/runs/2026-11-01_15-44-27_test22/expert/best_model.pth` (= expert of test26); the expert was **not retrained**).

Pipeline & Architecture:
* **Base Model:** test27 RETFound-OCT ViT-L/16 + LoRA (frozen). The hybrid code loads any 2D base via
  `load_2d_model` / `build_processor`; `HybridInference.segment` returns `(mask, None)` (no attention map) for the non-SegFormer base,
  so `predictions.png` has 3 columns.
* **IRF Specialist Expert:** the test26 binary `nvidia/mit-b0` expert (`experiments/test28/expert_config.yaml`), IRF threshold 0.25, min region 12 px.
* **Validation Sweep (`sweep.yaml`, `--split val`):** the 14 merge variants of test26. `select_best` selected **`replace`**
  (val mIoU 0.7313, mDice 0.8312, mHD95 48.13; val IRF Dice **0.6436** vs base **0.5785**, SRF Dice 0.8057 vs 0.8057 and PED
  Dice 0.8826 vs 0.8826 unchanged). Best soft variant: `linear` w = 0.6, IRF threshold 0.35 (val IRF Dice 0.6107); `hard` 0.5673.
* **Calibration:** `USE_VOLUMETRIC_FILTER: true`, `VOLUMETRIC_MIN_SLICES: 2`, `PED_SHARPEN_FACTOR: 0.0` (as test26-calibrated).

**Test results (674 slices, Cirrus / Spectralis / Topcon, HD95 policy `skip`):**
* Overall: **mIoU 0.7096**, **mDice 0.8211**, **mHD95 72.16 mm**, **mASD 23.39 mm**
* Class 0 (Background): IoU 0.9732, Dice 0.9864
* Class 1 (IRF): IoU **0.5777**, Dice **0.7324** (HD95: 58.01 mm, ASD: **8.18 mm**, regions GT/pred: 8.9 / 5.2)
* Class 2 (SRF): IoU **0.6748**, Dice **0.8058** (HD95: **78.63 mm**, ASD: 32.66 mm, regions GT/pred: 1.3 / 1.7)
* Class 3 (PED): IoU **0.6125**, Dice **0.7597** (HD95: 79.83 mm, ASD: 29.33 mm, regions GT/pred: 1.3 / 1.7)

**Comparison & honest assessment:**

| Run | mIoU | mDice | mHD95 | mASD | IRF Dice | SRF Dice | PED Dice |
|---|---|---|---|---|---|---|---|
| test27 (RETFound alone) | 0.6868 | 0.8023 | 73.45 | 26.06 | 0.6623 | 0.8049 | 0.7583 |
| **test28 (RETFound + expert)** | 0.7096 | 0.8211 | 72.16 | 23.39 | 0.7324 | 0.8058 | 0.7597 |
| test26 (B2 + expert) | 0.7233 | 0.8306 | 73.82 | 24.24 | 0.7331 | 0.8383 | 0.7634 |
| test26-calibrated | **0.7239** | **0.8310** | 72.71 | **23.14** | 0.7319 | **0.8387** | **0.7656** |

- The expert lifts the RETFound base by **+0.0228 mIoU**, **+0.0188 mDice** and **+0.0701 IRF Dice** (0.6623 -> 0.7324), and lowers
  mHD95 by 1.29 mm and mASD by 2.67 mm.
- IRF Dice (0.7324) is practically equal to test26 (0.7331): IRF quality is set by the shared expert, not by the base.
- test28 improves SRF HD95 vs uncalibrated test26 (78.63 vs 93.25 mm) and mASD (23.39 vs 24.24 mm), but SRF Dice (0.8058 vs 0.8383) and
  PED Dice (0.7597 vs 0.7634) are lower.
- **test26-calibrated (SegFormer-B2 base + expert) remains the best run on overlap metrics**: test28 is **-0.0143 mIoU** and -0.0099 mDice
  behind it, with a slightly lower mHD95 (72.16 vs 72.71 px) and a higher mASD (23.39 vs 23.14 px).
  The RETFound base did **not** beat the SegFormer-B2 base on overlap metrics in this configuration (25 training epochs, 4.25M trainable
  parameters); the expected benefit of foundation pretraining on the small RETOUCH cohort is therefore **not confirmed** by this experiment.

Artifacts committed in `experiments/test28/`: `metrics.yaml`, `sweep.yaml`, `predictions.png`, `config.yaml`,
`expert_config.yaml`, `experiment.log`, `src/` snapshot (`best_model.pth` excluded).


## test29 — IRF-expert hybrid on the test19 base: SegFormer-B2 + MiT-B0 expert, replace (2026-12-15, lab machine)

Source: `experiments/test29/` (zueps, NVIDIA GeForce RTX 3060, 12 GB; recipe `configs/hybrid.yaml`, expert recipe
`configs/irf_expert.yaml`; `git.txt` records the host checkout `c196a76`; the three steps below ran as separate
commands, not through `octseg.pipeline_hybrid`). Checkpoints stay on zueps (not in git): base = the test19 `best_model.pth`
(`experiments\test19\best_model.pth`), expert = `outputs\runs\2026-12-15_16-46-09_test19-expert\best_model.pth`.

Pipeline:
* **Base model:** the test19 SegFormer-B2 checkpoint, frozen. Rechecked with the current package on the test split
  (RTX 3060, 674 slices, HD95 policy `skip`): mIoU **0.7058** | mDice **0.8169** | mHD95 **72.517** | mASD **24.826**
  (reported by the old pipeline: 0.7029 / 0.8150 / 73.75 / 25.62; the deviation is accepted, no retraining). Per-class
  values of the recheck were not recorded.
* **IRF expert** (`python -m octseg.train_expert --name test19-expert`, run `2026-12-15_16-46-09`, finished 22:04 the same
  day, about 5.3 h): binary `nvidia/mit-b0`, 2.5D, 60 epochs, LR 5e-5, batch 16 x 2, class weights `[1.0, 8.0]`,
  Focal ($\gamma = 2.0$) + Tversky ($\alpha = 0.3, \beta = 0.7$), IRF threshold 0.25; peak VRAM 6435 MB; best val
  mIoU **0.7440** at epoch 36 (checkpoint used; epochs 52 … 60: 0.7375 – 0.7403).
* **Validation sweep** (`octseg.sweep_hybrid`, split `val`, name `test19-sweep`, 2026-12-16 08:28 – 08:38,
  659 val slices, 14 variants; host directory `outputs/hybrid_sweep/2026-12-16_08-28-20_test19-sweep`, committed as
  `sweep.yaml` and `sweep/sweep.log`): base IRF Dice **0.6099** (SRF 0.8235, PED 0.8788; 3.7 predicted vs 6.7 GT IRF
  regions per slice). `select_best` picked **`replace`**: IRF Dice **0.6424** (+0.0325), SRF / PED Dice unchanged
  (0.8235 / 0.8788), 4.0 predicted IRF regions. Next best: soft `linear`, expert weight 0.6, IRF threshold 0.35, IRF Dice
  0.6340; soft variants with threshold 0.25 stay at 0.6099 – 0.6194, `hard` (0.5996) and soft `max` (0.5996 / 0.6090)
  fall below the base.
* **Test evaluation** (once, `python -m octseg.evaluate_hybrid --ensemble-mode replace`, 2026-12-16 12:55 – 13:00;
  `hybrid_eval.log`): base SRF/PED kept, base IRF discarded, expert IRF (threshold 0.25, min region 12 px) written over
  background only; post-processing of the base as `configs/base.yaml` (thresholds SRF 0.80 / PED 0.80, 80 px; no 3D
  filter, `PED_SHARPEN_FACTOR: 1.0`). `configs/hybrid.yaml` already carries `HYBRID_ENSEMBLE_MODE: replace`.

**Test results (674 slices, Cirrus / Spectralis / Topcon, HD95 policy `skip`):**
* Overall: **mIoU 0.7142**, **mDice 0.8238**, **mHD95 74.55 mm**, **mASD 24.22 mm**
* Class 0 (Background): IoU 0.9746, Dice 0.9871
* Class 1 (IRF): IoU **0.5655**, Dice **0.7224** (HD95: 55.75 mm, ASD: 8.85 mm, regions GT/pred: 8.9 / 5.6)
* Class 2 (SRF): IoU **0.7120**, Dice **0.8318** (HD95: 91.63 mm, ASD: 36.63 mm, regions GT/pred: 1.3 / 1.5)
* Class 3 (PED): IoU **0.6047**, Dice **0.7537** (HD95: 76.26 mm, ASD: 27.18 mm, regions GT/pred: 1.3 / 1.5)

**Comparison:**

| Run | mIoU | mDice | mHD95 | mASD | IRF IoU | IRF Dice | IRF HD95 | IRF regions pred / GT |
|---|---|---|---|---|---|---|---|---|
| test19 base, old pipeline (reported) | 0.7029 | 0.8150 | 73.75 | 25.62 | 0.5335 | 0.6958 | 50.14 | 4.5 / 8.9 |
| test19 base, recheck (current package) | 0.7058 | 0.8169 | 72.517 | 24.826 | — | — | — | — |
| **test29 (test19 base + expert, replace)** | 0.7142 | 0.8238 | 74.55 | 24.22 | 0.5655 | 0.7224 | 55.75 | 5.6 / 8.9 |
| test26 (test24 base + expert, replace) | 0.7233 | 0.8306 | 73.82 | 24.24 | 0.5786 | 0.7331 | 52.60 | 5.7 / 8.9 |
| test26-calibrated | 0.7239 | 0.8310 | 72.71 | 23.14 | 0.5771 | 0.7319 | 58.13 | 5.2 / 8.9 |

**Decision and assessment:**
- The hybrid is **adopted** as the IRF-expert result on the test19 base: against the base recheck +0.0084 mIoU,
  +0.0069 mDice, −0.60 mm mASD; against the reported test19 IRF IoU +0.0320 and IRF Dice +0.0266 with IRF regions
  4.5 → 5.6 per slice (GT 8.9). On validation SRF/PED Dice are identical to the base in `replace`; per-class test values
  of the recheck are missing, and the reported test19 numbers use a different post-processing (SRF/PED 0.40, 50 px), so
  no per-class SRF/PED comparison on test is claimed (test29 SRF Dice 0.8318, PED Dice 0.7537).
- mHD95 gets **worse**: 74.55 mm vs 72.517 mm (recheck, +2.03 mm) and vs 73.75 mm (reported); the IRF HD95 (55.75 mm vs
  50.14 mm) rises, mASD of IRF falls (8.85 vs 10.90 mm).
- ROADMAP targets: IRF IoU > 0.65 — **not met** (0.5655); IRF Dice > 0.73 — **not met**, close (0.7224); mHD95 < 68 —
  **not met** (74.55 mm); predicted IRF regions approach GT (5.6 vs 8.9) but do not reach it. The inference-time target is
  measured separately.
- Compared with test26 (same expert recipe, SAM-AdamW base): **−0.0091 mIoU**, −0.0068 mDice, IRF Dice −0.0107, IRF IoU
  −0.0131, +0.73 mm mHD95, equal mASD (24.22 vs 24.24 mm). The expert lifts IRF Dice to a similar level on both bases
  (val: 0.6424 here, 0.6439 for test26), so most of the gap to test26 likely lies in the base (SRF Dice 0.8318 vs
  0.8383, PED Dice 0.7537 vs 0.7634). test26-calibrated (3D filter) remains the best overlap result of the repository; test29 is
  evaluated without the 3D filter.

Artifacts committed in `experiments/test29/`: `metrics.yaml`, `predictions.png`, `config.yaml`, `expert_config.yaml`,
`hybrid_eval.log`, `sweep.yaml`, `sweep/` (`sweep.log`, configs), `expert/` (`experiment.log`, `config.yaml`,
`metrics.png`), `src/` snapshot, `splits/`, `git.txt`, `requirements.txt` (`best_model.pth` excluded).


## test30 / test31 — RETFound ablation: no detail branch, frozen encoder (2026-12-17, zueps RTX 3060)

Source: `experiments/test30/` and `experiments/test31/` (zueps, NVIDIA GeForce RTX 3060 12 GB; host run directories
`outputs\runs\2026-12-17_12-12-13_test30` and `2026-12-17_20-33-13_test31`, started one after another with
`octseg.run_series`, HF weights `YukunZhou/RETFound_mae_natureOCT`). They rerun the ablations that crashed as test22 / test23
(full `C:` disk). Both use the pipeline of test27 (splits, Focal $\gamma = 3$ + Tversky $\alpha = 0.1, \beta = 0.9$, 2.5D,
AdamW LR 1e-4, weight decay 0.05, batch 8 x accum 4, AMP, TTA 0.8/1.0/1.2, thresholds IRF 0.30 / SRF 0.80 / PED 0.80, IRF opening,
min region 80 px, HD95 policy `skip`); checkpoint = best validation mIoU, evaluated once on the 674 test slices.

* **test30** — `configs/retfound_lora_nodetail.yaml`: LoRA r = 16, `RETFOUND_DETAIL_BRANCH: false` (no MiT-B0 detail branch).
  307.82M parameters, 3.67M trainable (1.2%). About 20 min per epoch, training 12:13 – 20:20 (8.1 h). Best validation mIoU
  **0.6281 at epoch 7** (the checkpoint used for test); epochs 12-25 stayed between 0.5831 and 0.6189 (epoch 25: 0.6139).
* **test31** — `configs/retfound_frozen.yaml`: `RETFOUND_LORA_RANK: 0` (frozen encoder, only decoder and detail branch train),
  MiT-B0 detail branch kept. 306.04M parameters, 1.89M trainable (0.6%). About 8 min per epoch, training 20:33 – 23:59 (3.4 h).
  Best validation mIoU **0.6288 at epoch 18** (checkpoint used for test; epoch 25: 0.6038).

Comparison (test set, 674 slices, HD95 in px, policy `skip`):

| Run | Variant | Epochs | Host | Trainable params | mIoU | mDice | mHD95 | IRF Dice | SRF Dice | PED Dice |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| test27 | LoRA r=16 + detail branch (full model) | 25 (80-epoch schedule interrupted) | P100 | 4.25M (1.4%) | 0.6868 | 0.8023 | 73.45 | 0.6623 | 0.8049 | 0.7583 |
| test30 | LoRA r=16, no detail branch | 25 | RTX 3060 | 3.67M (1.2%) | 0.6057 | 0.7333 | 81.45 | 0.5480 | 0.7446 | 0.6632 |
| test31 | frozen encoder, detail branch kept | 25 | RTX 3060 | 1.89M (0.6%) | 0.5801 | 0.7125 | 101.63 | 0.6106 | 0.5876 | 0.6742 |

Measured differences (test30 / test31 minus test27):

| | mIoU | mDice | mHD95 | IRF Dice | SRF Dice | PED Dice |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| test30 (no detail branch) | -0.0811 | -0.0690 | +8.00 | -0.1143 | -0.0603 | -0.0951 |
| test31 (frozen encoder) | -0.1067 | -0.0898 | +28.18 | -0.0517 | -0.2173 | -0.0841 |

Observations (numbers only):
* Removing the detail branch costs 0.0811 mIoU and 0.0690 mDice relative to test27; freezing the encoder costs 0.1067 mIoU
  and 0.0898 mDice. test27 is higher than both ablations on every overall metric and on every class Dice.
* The two ablations differ per class: the frozen encoder (test31) has the higher IRF Dice than the no-detail LoRA model (test30)
  (0.6106 vs 0.5480) and slightly higher PED Dice (0.6742 vs 0.6632), but a much lower SRF Dice (0.5876 vs 0.7446) and larger
  SRF / PED HD95 (125.86 / 112.80 vs 96.83 / 82.10). Regions per slice (GT 8.9 / 1.3 / 1.3 for IRF / SRF / PED): test30 predicts
  1.8 / 1.7 / 1.6, test31 2.8 / 2.4 / 3.0 (more fragmented SRF and PED predictions).
* Hypothesis (not tested): the detail branch supplies the fine structure that the ViT tap features do not, and a frozen encoder
  cannot adapt its features to SRF / PED; it does not explain the higher IRF Dice of test31, and no experiment here isolates
  either cause.

Caveats:
* **Hardware and schedule differ from test27.** test27 ran on the Tesla P100; test30 / test31 ran on the RTX 3060. The three runs
  also did not share an LR schedule: test27 followed an 80-epoch cosine schedule (warmup 10) that was interrupted at epoch 25
  and never decayed, test30 / test31 use `EPOCHS: 25`, `WARMUP_EPOCHS: 3` (the schedule decays within 25 epochs). The effect
  of the hardware on these training runs was not measured; the RTX 3060 reproduction (see below) re-evaluated fixed P100
  checkpoints and says nothing about training on another GPU. The comparison with test27 is therefore indicative, not a
  controlled ablation.
* **Single seed (42), noisy validation.** Validation mIoU moved by about +-0.03 between epochs in both runs (test30 epochs 10-13:
  0.5996, 0.6023, 0.6159, 0.5831; test31 epochs 17-19: 0.6006, 0.6288, 0.5962) and the test set has 7 patients. Differences
  below about 0.03 mIoU are not conclusive; the 0.0811 and 0.1067 mIoU gaps to test27 are above that, test30 vs test31
  (0.0256 mIoU, 0.0208 mDice) is not.
* **25 epochs are below the supervisor-plan minimum.** The plan (`docs/source/plan_pracy_OCT_segmentacja.docx`) requires for the
  transformer student AdamW LR 6e-5, polynomial decay, batch 8 and at least 80 epochs. test30 / test31 (like test27) use LR 1e-4,
  a cosine schedule and 25 epochs (compute-budget reduction); the numbers above are not converged results and must be reported as
  such. An 80-epoch rerun of the two ablations (about 27 h and 11 h on the RTX 3060 by the epoch times above) is an open item.
* test30 reached its best validation mIoU at epoch 7 and did not improve afterwards; the checkpoint used for test is that of
  epoch 7.

Artifacts committed in `experiments/test30/` and `experiments/test31/`: `metrics.yaml`, `metrics.png`, `predictions.png`,
`config.yaml`, `experiment.log`, `failures/`, `splits/`, `src/` snapshot, `git.txt`, `requirements.txt` (`best_model.pth` excluded).


## test32 — SwinUNETR 3D (2026-12-20, zueps RTX 3060)

Source: `experiments/test32/` (host run directory `outputs\runs\2026-12-20_00-00-06_swin-unetr-3d`; recipe
`configs/swin_unetr_3d.yaml`, host checkout `6e06764`). The run was started with `--name`, so zueps promoted it as
`experiments/swin-unetr-3d`; it is filed here as test32. The checkpoint stays on zueps.

Native 3D MONAI `SwinUNETR` (`feature_size` 48, 62.19M parameters, encoder initialised from `model_swinvit.pt`), one-channel
volumes at 256x256, patches 32x160x160, 300 epochs (20 warm-up), AdamW LR 1e-4, weight decay 1e-5, batch 1 volume, AMP, seed 42.
Evaluation at 512x512 with the 2D post-processing (0.30 / 0.80 / 0.80, 80 px, IRF opening); TTA is the lateral flip only.
Best validation mIoU **0.5817** at epoch 230 (validated every 10 epochs); peak training VRAM 6717 MB.

**Test split (674 slices), HD95 policy `skip`:** mIoU **0.5695** | mDice **0.7009** | mHD95 **97.09 px** | mASD **32.49 px**

| class | IoU | Dice | HD95 | ASD | regions GT / pred |
|---|---|---|---|---|---|
| IRF (1) | 0.4786 | 0.6474 | 55.52 | 14.83 | 8.9 / 4.6 |
| SRF (2) | 0.4906 | 0.6583 | 110.74 | 40.35 | 1.3 / 2.6 |
| PED (3) | 0.3512 | 0.5198 | 125.01 | 42.27 | 1.3 / 4.0 |

With the same thresholds and region size, SegFormer-B2 (test20: 0.7125 / 0.8220, mHD95 72.63) is 0.1430 mIoU and 0.1211 mDice
higher. The two runs also differ in input (one-channel 256x256 volume vs 2.5D 512x512), TTA and training recipe, so the gap
does not isolate the effect of 3D context.

**Two runs, one result.** The same config ran twice: 2026-12-19 01:05 – 07:26
(`outputs\runs\2026-12-19_01-05-00_swin-unetr-3d`) and 2026-12-20 00:00 – 15:46 (the promoted run). The second start was
unintended: the scheduled task had start time 23:59 and fired again (`docs/INFRASTRUCTURE.md`). The metrics of both are
identical, so training is reproducible with the fixed seed; this is **not** a second independent seed. Only the promoted run is
in the repository. It took 2.5 times longer; a smoke run shared the GPU until 01:16, which does not explain the slower
epochs after that. Do not quote either duration as the training cost.


## test33 — SegFormer-B2, 2D input: ablation of 2.5D (2026-12-25, zueps RTX 3060)

Source: `experiments/test33/` (host run directory `outputs\runs\2026-12-25_19-55-29_test33`; recipe
`configs/base_2d.yaml`, host checkout `3e0b80b`; 2026-12-25 19:55 – 2026-12-26 08:12). The checkpoint stays on zueps.
Design: [ADR 0015](decisions/0015-ablacja-2d-powtorzony-przekroj.md); measure and success criterion, fixed before the result:
[ADR 0014](decisions/0014-jeden-dice-na-pacjenta.md).

The test20 recipe with `NEIGHBOR_OFFSET: 0`: the three input channels hold the same slice (t, t, t) instead of (t-1, t, t+1).
Architecture, 27.35M parameters, split (56 / 7 / 7 patients), seed 42, 80 epochs and the post-processing of
`configs/base.yaml` are the same. `config.yaml` still says `USE_25D: true`, because the 2.5D input path is used with offset 0.
Best validation mIoU **0.7227** at epoch 75 (test20: 0.7233 at epoch 73); peak training VRAM 9375 MB.

**Test split (674 slices), HD95 policy `skip`:** mIoU **0.7203** | mDice **0.8277** | mHD95 **69.81 px** | mASD **24.40 px**
(test20: 0.7125 / 0.8220, 72.63 px, 25.35 px)

| class | IoU | Dice | HD95 | ASD | regions GT / pred | Dice test20 (2.5D) |
|---|---|---|---|---|---|---|
| IRF (1) | 0.5334 | 0.6957 | 47.85 | 11.69 | 8.9 / 4.1 | 0.6914 |
| SRF (2) | 0.7197 | 0.8370 | 89.05 | 36.56 | 1.3 / 1.6 | 0.8280 |
| PED (3) | 0.6548 | 0.7914 | 72.55 | 24.93 | 1.3 / 1.4 | 0.7824 |

**Result of the ablation: inconclusive.** The mean fluid Dice per patient is 0.6151 for 2D and 0.6455 for 2.5D: 2D minus 2.5D
**-0.0304, 95% interval [-0.0970, +0.0205]**, 7 patients. The point estimate favours 2.5D, but the interval contains 0, so by
ADR 0015 the thesis reports "nierozstrzygnięte".

Test split, fluid Dice per patient (share = part of all fluid reference pixels at the 512x512 evaluation size):

| patient | share | 2.5D (test20) | 2D (test33) | 2D minus 2.5D |
|---|---:|---:|---:|---:|
| Cirrus_TRAIN007 | 7.96% | 0.5925 | 0.5965 | +0.0040 |
| Cirrus_TRAIN008 | 10.51% | 0.8365 | 0.8374 | +0.0009 |
| Cirrus_TRAIN020 | 38.42% | 0.7466 | 0.7667 | +0.0201 |
| Spectralis_TRAIN034 | 0.48% | 0.6330 | 0.5430 | -0.0900 |
| Spectralis_TRAIN041 | 0.01% | 0.3650 | 0.1607 | -0.2043 |
| Topcon_TRAIN057 | 41.97% | 0.8392 | 0.8388 | -0.0004 |
| Topcon_TRAIN062 | 0.65% | 0.5055 | 0.5623 | +0.0568 |

* **Pooled and per-patient scores point in opposite directions.** Pooled scores count pixels, so patients with much fluid dominate:
  Cirrus_TRAIN020 and Topcon_TRAIN057 hold 80% of the fluid reference pixels, both Spectralis patients together 0.5%. The
  per-patient mean gives each patient 1/7, so the two Spectralis patients weigh 2/7. The criterion uses the per-patient mean; the
  pooled advantage of 2D is not a result in favour of 2D.
* 2D is higher on 4 of 7 patients, practically equal on Topcon_TRAIN057 and lower on both Spectralis patients. There it marks more
  false IRF pixels (TRAIN034: 35670 to 62800, TRAIN041: 3561 to 10309), while the correctly found IRF pixels change little (37421
  to 40231, 1061 to 1005). The cause was not studied.
* Post hoc, not evidence: without Spectralis_TRAIN041, which has only 384 IRF pixels in the original masks (1191 at the evaluation
  size), the mean difference is -0.0014.
* One seed per variant: the spread between training runs is not measured. An inconclusive result is not evidence that 2D and 2.5D
  are equal.

Full tables: [ablation_2d_test.md](results/ablation_2d_test.md); unrounded values in
`docs/results/ablation_2d_{patients,scanners,bootstrap}_test.csv`, pixel confusion matrices in
`docs/results/patient_counts_{test20,test33}_std_test.csv`. These files are not written by `scripts/build_results_csv.py`.


## test34 — Three binary experts without a base model (2026-12-26, zueps RTX 3060)

Source: `experiments/test34/` (`experts/{srf,ped}/`: training, host checkout `3e0b80b`; `calibration_val/`; `test/` and `val/`:
evaluation of three fusion modes; `report_*`: per-patient comparison). Recipes: `configs/three_experts.yaml`,
`configs/{irf,srf,ped}_expert.yaml`. Design, fixed before the test:
[ADR 0011](decisions/0011-trzej-eksperci-bez-bazy.md), [0012](decisions/0012-scalanie-kalibracja-platta.md),
[0013](decisions/0013-trening-trzech-ekspertow.md), [0014](decisions/0014-jeden-dice-na-pacjenta.md) and
[0017](decisions/0017-bez-kontroli-pojemnosci.md). The test evaluation ran once and nothing was changed after it.

Each expert is a two-class SegFormer MiT-B0 (background and one fluid) with 2.5D input:

| expert | training | loss | best validation mIoU (background and the fluid) |
|---|---|---|---|
| IRF | test26, P100, 60 epochs, not retrained | Focal (γ = 2, weights 1:8) + Tversky 0.3 / 0.7 | see test26 |
| SRF | RTX 3060, 60 epochs, 3 h 21 min | Dice + cross-entropy | 0.8736 at epoch 42 |
| PED | RTX 3060, 60 epochs, 3 h 19 min | Dice + cross-entropy | 0.8862 at epoch 35 |

Peak training VRAM of SRF and PED: 6435 MB each. The checkpoints are on zueps, with a copy off the lab
(`docs/INFRASTRUCTURE.md`).

**Fusion.** Platt scaling turns the raw confidence p of an expert into q = sigmoid(a · logit(p) + b). An expert claims a pixel
at q ≥ 0.5, the highest q wins, and an unclaimed pixel is background. The clean-up is that of the calibrated test26 (minimum
region 12 px for IRF, 80 px for SRF and PED, 3D filter). The pairs (a, b) were fitted on the 7 validation patients and frozen:

| expert | a | b | ECE before | ECE after | raw p that equals q = 0.5 |
|---|---:|---:|---:|---:|---:|
| IRF | 0.5075 | -1.3913 | 0.00328 | 0.00061 | 0.9394 |
| SRF | 0.5188 | -0.3935 | 0.00157 | 0.00043 | 0.6810 |
| PED | 0.4482 | -1.3294 | 0.00630 | 0.00218 | 0.9510 |

ECE (expected calibration error) falls 2.9 to 5.3 times, but it is measured on the patients used for the fit.

**Test split (674 slices), HD95 policy `skip`, calibrated experts:** mIoU **0.7282** | mDice **0.8324** | mHD95 **61.40 px** |
mASD **13.14 px**

| class | IoU | Dice | HD95 | ASD | regions GT / pred |
|---|---|---|---|---|---|
| IRF (1) | 0.5433 | 0.7041 | 66.37 | 4.61 | 8.9 / 5.0 |
| SRF (2) | 0.7695 | 0.8697 | 43.27 | 15.29 | 1.3 / 1.4 |
| PED (3) | 0.6212 | 0.7664 | 74.57 | 19.51 | 1.3 / 1.4 |

**Result: inconclusive, the ADR 0014 criterion is not met.** The mean fluid Dice per patient is 0.6050 for the calibrated
experts and 0.6176 for test20: **-0.0126, 95% interval [-0.0844, +0.0607]**, 7 patients. This does not show that experts are
better, and it does not prove that they are worse.

All modes on the test split. Every row uses the same clean-up, so test20 differs slightly from its published 0.7125 / 0.8220.
Pooled scores come from the confusion matrix summed over all test pixels and are the mean of 4 classes with background:

| model | pooled mIoU / mDice | fluid Dice per patient | minus test20 [95% interval] | minus calibrated test26 [95% interval] |
|---|---|---:|---|---|
| test20 | 0.7132 / 0.8225 | 0.6176 | — | — |
| test26-calibrated | 0.7239 / 0.8310 | 0.6122 | -0.0054 [-0.0687, +0.0461] | — |
| experts, calibrated (main) | 0.7282 / 0.8324 | 0.6050 | -0.0126 [-0.0844, +0.0607] | -0.0072 [-0.0477, +0.0294] |
| base test24 and experts, mean 50/50 (secondary) | 0.7363 / 0.8394 | 0.6174 | -0.0002 [-0.0616, +0.0418] | +0.0052 [-0.0159, +0.0229] |
| experts, raw confidence (ablation) | 0.7396 / 0.8417 | 0.6226 | +0.0050 [-0.0646, +0.0665] | not reported |

**Do not quote the 50/50 mean or the raw mode as the new best model.** Neither meets the criterion, picking them now would be a
choice on the test set, and raw was registered as an ablation. Pooled scores are higher for all three modes, but they are not
the criterion and are dominated by patients with much fluid.

Test split, fluid Dice per patient:

| patient | test20 | test26-calibrated | experts, calibrated | 50/50 mean | experts, raw | calibrated minus test20 |
|---|---:|---:|---:|---:|---:|---:|
| Cirrus_TRAIN007 | 0.5900 | 0.6947 | 0.7492 | 0.6453 | 0.7279 | +0.1592 |
| Cirrus_TRAIN008 | 0.8364 | 0.8492 | 0.8000 | 0.8472 | 0.8437 | -0.0364 |
| Cirrus_TRAIN020 | 0.7481 | 0.7542 | 0.8045 | 0.7931 | 0.8146 | +0.0564 |
| Spectralis_TRAIN034 | 0.6328 | 0.6577 | 0.5612 | 0.6899 | 0.6575 | -0.0716 |
| Spectralis_TRAIN041 | 0.1692 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -0.1692 |
| Topcon_TRAIN057 | 0.8404 | 0.8232 | 0.7882 | 0.8300 | 0.7902 | -0.0522 |
| Topcon_TRAIN062 | 0.5059 | 0.5064 | 0.5316 | 0.5164 | 0.5241 | +0.0257 |

* **The rule "highest confidence wins" almost never acts.** Two or more calibrated experts claim the same pixel in 418 of
  7,763,703 claimed fluid pixels (0.0054%, before clean-up); IRF wins none of them. For raw confidence it is 1919 of 9,327,893
  (0.0206%). On validation the calibrated experts never overlap. The score is decided by the experts and the cutoff, not by the
  rule or by a common confidence scale.
* **Calibration mostly makes the cutoff stricter.** q ≥ 0.5 needs a raw confidence of about 0.94 for IRF, 0.68 for SRF and 0.95
  for PED. After clean-up the calibrated experts mark 81% of the reference fluid area, raw 97%. Raw is also higher in the pooled
  scores and in the point estimate on test. That fits the stricter cutoff, but this is an interpretation, not a tested cause. A
  well calibrated confidence does not make 0.5 the best cutoff for Dice.
* The calibrated experts are better than test20 on Cirrus_TRAIN007, Cirrus_TRAIN020 and Topcon_TRAIN062 and worse on the other
  four. On Cirrus_TRAIN008 the SRF Dice falls from 0.8522 to 0.5880. On Cirrus_TRAIN020 PED rises from 0.3719 to 0.4885 and SRF
  from 0.8398 to 0.8971, while IRF falls from 0.6682 to 0.5180. Single patients, descriptive.
* Spectralis_TRAIN041 gets 0, as with test26: the IRF expert is the same and here it marks nothing.
* mHD95 is lower than for test26-calibrated (61.40 against 72.71 px), but policy `skip` ignores slices where a class is missed
  completely, so a model that marks less can gain.

**Validation** (7 patients, minus test20): calibrated +0.0379 [-0.0342, +0.1028], 50/50 mean +0.0312 [+0.0185, +0.0459], raw
+0.0311 [-0.0366, +0.0899]. The interval of the 50/50 mean excludes 0, but the checkpoints and the calibration were chosen on
these patients, so this is optimistic. The gain did not carry over to test.

**Post hoc** (not registered, computed after the test results were known): with the same clean-up, base test24 is below test20
on the same measure: -0.0229 [-0.0408, -0.0065], 7 patients. The 50/50 mean, and test26 as well, therefore build on a base that
scores lower here than the reference. Source: `docs/results/patient_counts_{test20,test24}_cal_test.csv`.

Limits: 7 test patients, SRF in 3 and PED in 2; one seed; the IRF expert has another loss and host, and its test score was
already known from test26; three MiT-B0 networks against one MiT-B2 without a capacity control (ADR 0017). Inference time of
the three-expert fusion was not measured.

Full tables: [test](results/three_experts_test.md), [validation](results/three_experts_val.md); unrounded values in
`docs/results/three_experts_{patients,scanners}_{test,val}.csv` and
`docs/results/three_experts_bootstrap_vs_{test20,test26}_{test,val}.csv`; confusion matrices per patient in
`experiments/test34/{test,val}/<mode>/patient_counts.csv` and `docs/results/patient_counts_{test20,test26}_cal_{test,val}.csv`.
`scripts/build_results_csv.py` writes only the calibrated row of `all_experiments.csv`, not these files.


## Scanner comparison: calibrated test26 vs test24 per patient (2026-12-25, zueps RTX 3060)

Design: [ADR 0016](decisions/0016-porownanie-skanerow.md); measure and success criterion:
[ADR 0014](decisions/0014-jeden-dice-na-pacjenta.md). No training. Produced with `octseg.evaluate_patients` at commit `3e0b80b`.
Full tables: [test](results/scanner_comparison_test.md), [validation](results/scanner_comparison_val.md); unrounded values in
`docs/results/scanner_{patients,scanners,bootstrap}_{test,val}.csv`, pixel confusion matrices per patient in
`docs/results/patient_counts_*.csv`. These files are not written by `scripts/build_results_csv.py`.

Both models use the clean-up of the calibrated test26 (`configs/calibrated_hybrid.yaml`, minimum IRF region 12 px). Their SRF and
PED masks are therefore identical, and every difference below comes from IRF: the base model's own IRF (threshold 0.30) against the
expert's (0.25). The pooled Dice reproduces the published values of test20 and test24 (`patient_counts_*_std_test.csv`, their own
clean-up) and of test26-calibrated.

**Result on the test split: inconclusive.** The mean fluid Dice per patient rises from 0.5947 to 0.6122: **+0.0175, 95% interval
[-0.0323, +0.0689]**, 7 patients. The gain is above 0.01, but the interval contains 0, so the ADR 0014 criterion is not met. The
pooled IRF Dice rises from 0.670 to 0.732 on the same masks; 96% of the IRF reference pixels it counts come from the three
Cirrus patients.

Test split, Dice per patient (SRF and PED are the same for both models):

| patient | IRF, base | IRF, hybrid | SRF | PED | fluid, base | fluid, hybrid | difference |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cirrus_TRAIN007 | 0.5524 | 0.6947 | none in data | none in data | 0.5524 | 0.6947 | +0.1423 |
| Cirrus_TRAIN008 | 0.8230 | 0.8493 | 0.8479 | none in data | 0.8241 | 0.8492 | +0.0251 |
| Cirrus_TRAIN020 | 0.6808 | 0.6368 | 0.8492 | 0.3890 | 0.7601 | 0.7542 | -0.0059 |
| Spectralis_TRAIN034 | 0.6251 | 0.6577 | none in data | none in data | 0.6251 | 0.6577 | +0.0326 |
| Spectralis_TRAIN041 | 0.1014 | 0.0000 | none in data | none in data | 0.1014 | 0.0000 | -0.1014 |
| Topcon_TRAIN057 | none in data | none in data | 0.8017 | 0.8288 | 0.8230 | 0.8232 | +0.0002 |
| Topcon_TRAIN062 | 0.4768 | 0.5064 | none in data | none in data | 0.4768 | 0.5064 | +0.0296 |

* The hybrid is higher on 5 of 7 patients, but only 4 of these gains are meaningful (+0.0251 to +0.1423). On Topcon_TRAIN057,
  which has no IRF, the +0.0002 comes from 1837 false IRF pixels that the hybrid does not produce.
* It is lower on Cirrus_TRAIN020 (-0.0059) and Spectralis_TRAIN041 (-0.1014). TRAIN041 has only 384 IRF pixels in the original
  masks (1191 at the 512x512 evaluation size). The hybrid finds none of them and marks 368 false pixels. This patient counts for
  1/7 of the score.
* Post hoc, not evidence of success: the mean difference is +0.0373 without TRAIN041 and -0.0033 without Cirrus_TRAIN007. Its
  sign depends on a single patient.

Test split, mean Dice over the patients of each scanner (n = patients that have the fluid):

| scanner | model | IRF | SRF | PED | fluid |
|---|---|---:|---:|---:|---:|
| Cirrus | base test24 | 0.6854 (n=3) | 0.8486 (n=2) | 0.3890 (n=1) | 0.7122 (n=3) |
| Cirrus | hybrid test26 | 0.7269 (n=3) | 0.8486 (n=2) | 0.3890 (n=1) | 0.7660 (n=3) |
| Spectralis | base test24 | 0.3633 (n=2) | none in data | none in data | 0.3633 (n=2) |
| Spectralis | hybrid test26 | 0.3288 (n=2) | none in data | none in data | 0.3288 (n=2) |
| Topcon | base test24 | 0.4768 (n=1) | 0.8017 (n=1) | 0.8288 (n=1) | 0.6499 (n=2) |
| Topcon | hybrid test26 | 0.5064 (n=1) | 0.8017 (n=1) | 0.8288 (n=1) | 0.6648 (n=2) |

* **No conclusion about scanner difficulty.** Spectralis has the lowest test IRF Dice (0.329 for the hybrid, n=2), but not on
  validation (0.626, n=3). The test value is the mean of one patient at 0.6577 and one at 0.
* Cirrus and Topcon are compared on 1 to 3 patients per cell. The test set has no Spectralis patient with SRF or PED.
* PED on Cirrus_TRAIN020 is weak (0.389). The pooled PED Dice of 0.766 hides this, because Topcon_TRAIN057 holds 92% of the PED
  reference pixels at the evaluation size.

**Validation: +0.0420 [+0.0107, +0.0757]**, 7 patients. This is optimistic and not evidence of generalisation: the checkpoint of the
IRF expert and the hybrid settings were selected on these patients.

The statement in the test24 section about better "generalization across scanner domains" has no per-scanner evidence behind it.


## Benchmarki RTX 3060 (primary, 2026-12-17; SwinUNETR 2026-12-25)

Measured on zueps (NVIDIA GeForce RTX 3060 12 GB, 6 torch threads) with `octseg.benchmark` on an idle GPU: 50 measured
repetitions after 5 warm-up iterations, mean latency per B-scan. Sources: `experiments/benchmarks/2026-12-17_*`,
sheet `docs/results/benchmarks.csv` (`machine = rtx3060`, `role = primary`). Peak VRAM is the maximum of the run.

| Model | Params | Forward [ms] | Pipeline [ms] | Hybrid mode [ms] | Peak VRAM [MB] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| SegFormer MiT-B2 (base) | 27.35 M | 29.52 | 201.71 | — | 932.1 |
| SegFormer MiT-B0 (IRF expert) | 3.71 M | 11.44 | 70.73 | — | 408.3 |
| Hybrid (B2 + B0, measured) | 27.35 M + 3.71 M | 30.02 (base only) | 201.65 (base only) | 277.53 | 1057.3 |
| RETFound-OCT ViT-L | 308.40 M | 150.55 | 956.34 | — | 1730.2 |

The hybrid is measured directly (`hybrid` mode: both networks with TTA, merge and post-processing), not summed from the
single-model rows.

SwinUNETR 3D (`experiments/benchmarks/2026-12-25_15-45-00_bench-swin3d-gpu`, test32 checkpoint, 62.19 M parameters) is measured
per volume and divided by the number of B-scans: 3 test volumes at 256x256 after 5 warm-up calls, forward (sliding window)
**63.98 ms per B-scan** (8189 ms per volume), pipeline **131.13 ms per B-scan** (16785 ms per volume), peak VRAM 6335 MB. A single
B-scan cannot be processed on its own, so the latency a user waits for is that of the whole volume.

CPU (zueps CPU, 6 threads, 20 slices, 5 warm-up; the CPU model name is not recorded by
`benchmark.yaml`), supplementary: SegFormer MiT-B2 forward 675.63 ms, pipeline 4559.50 ms
(`2026-12-17_08-30-53_bench-segformer-cpu`); in the hybrid run forward 787.33 ms, pipeline 4538.87 ms, hybrid
5630.87 ms (`2026-12-17_08-33-38_bench-hybrid-cpu`). The forward times of the two CPU runs differ although the model is the
same; both are quoted as measured.

Not measured: the RETFound CPU benchmark. The first attempt started at 08:43:57 and zueps rebooted at 08:44:41 with a GPU driver
crash (`docs/incidents/2026-12-17-zueps-gpu-bsod.md`); the rerun with 10 slices dropped the machine off the network again. The
cause is not established. The tables below (P100, earlier CPU runs) are supplementary.

## Reprodukcja na RTX 3060

The checkpoints of the P100 hybrids (`outputs\p100_models`) were re-evaluated on the RTX 3060 with the unchanged code,
splits and post-processing; artifacts (`metrics.yaml`, configs, logs) in
`experiments/reproduction_rtx3060/{test26,test26-calibrated,test28,test29}/` (test26-calibrated: 2026-12-25).
`test29` was originally evaluated on the same RTX 3060, so its re-evaluation is a repeat on the same machine.

| Run | Source | mIoU | mDice | mHD95 [px] | mASD [px] | IRF / SRF / PED Dice |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| test26 | P100 (`experiments/test26`) | 0.7233 | 0.8306 | 73.82 | 24.24 | — |
| test26 | RTX 3060 (reproduction) | 0.7233 | 0.8306 | 73.83 | 24.24 | 0.7331 / 0.8383 / 0.7634 |
| test26-calibrated | P100 (uncommitted `metrics.yaml` on the host) | 0.7239 | 0.8310 | 72.69 | — | — |
| test26-calibrated | RTX 3060 (reproduction) | 0.7239 | 0.8310 | 72.71 | 23.14 | 0.7319 / 0.8387 / 0.7656 |
| test28 | P100 (`experiments/test28`) | 0.7096 | 0.8211 | 72.16 | 23.39 | 0.7324 / 0.8058 / 0.7597 |
| test28 | RTX 3060 (reproduction) | 0.7096 | 0.8211 | 72.18 | 23.39 | 0.7324 / 0.8058 / 0.7597 |
| test29 | RTX 3060 (`experiments/test29`) | 0.7142 | 0.8238 | 74.55 | 24.22 | 0.7224 / 0.8318 / 0.7537 |
| test29 | RTX 3060 (re-evaluation) | 0.7142 | 0.8238 | 74.55 | 24.22 | 0.7224 / 0.8318 / 0.7537 |

mIoU, mDice and the per-class Dice are identical to four decimals; mHD95 differs by at most 0.03 px (test28) and the
test29 re-evaluation equals the first one to the last stored digit. The results reproduce across P100 and RTX 3060: the
training hardware does not change the evaluation numbers. HD95 policy `skip` as everywhere in the thesis tables.

## Formal Hardware Benchmark: Inference Latency, Throughput (FPS) & Peak VRAM (supplementary: P100 and earlier CPU runs)

Benchmark harness: `octseg.benchmark` with CUDA synchronization (`torch.cuda.synchronize()`), FP16 mixed precision,
10 warm-up iterations, and 10 measured repetitions.

### 1. Dedicated GPU Workstation (NVIDIA Tesla P100 16GB, FP16)
Source artifacts: `outputs/benchmark/2026-11-03_08-46-55_mit_b0_cuda/`, `outputs/benchmark/2026-11-03_08-44-33_mit_b2_cuda/`, `outputs/benchmark/2026-11-03_08-45-31_retfound_cuda/`.

| Model Architecture | Total Params | Forward GPU (mean) | Throughput (FPS) | Pipeline GPU (mean) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SegFormer MiT-B0** | 3.71 M | **26.40 ms** | **37.9 FPS** | 175.20 ms (5.71 FPS) | 289.1 MB |
| **SegFormer MiT-B2** | 27.35 M | **97.49 ms** | **10.3 FPS** | 613.21 ms (1.63 FPS) | 932.2 MB |
| **Hybrid (B2 + B0)** | 31.06 M | 123.89 ms$^*$ | 8.07 FPS$^*$ | **890.43 ms** (1.12 FPS) | 934.6 MB |
| **RETFound-OCT ViT-L** | 308.40 M (4.25 M LoRA) | **467.79 ms** | **2.14 FPS** | 2,840.45 ms (0.35 FPS) | 1,609.6 MB |

$^*$ Sequential forward pass sum ($97.49 + 26.40$ ms). Full hybrid pipeline incorporates multi-scale TTA, unsharp masking, inverse priority fusion, and connected component filtering.

### 2. Edge / Clinical Workstation CPU Inference (Intel Core i5-8600, 6 threads)
Source artifact: `outputs/benchmark/2026-11-03_08-41-30_mit_b2_cpu/`.

| Model Architecture | Forward CPU (mean) | Pipeline CPU (mean) | Hybrid CPU (mean) |
| :--- | :---: | :---: | :---: |
| **SegFormer MiT-B2** | 8,113.26 ms (8.11 s) | 29,962.87 ms (29.96 s) | 38,088.25 ms (38.09 s) |

**Clinical Takeaways:**
- CPU latency (~30 s per B-scan) precludes real-time interactive diagnosis during patient examination, requiring background batch queuing (25–80 minutes per volume).
- GPU acceleration provides $>1$ FPS interactive throughput, with SegFormer-B2 and the Hybrid ensemble maintaining peak VRAM $< 1$ GB, fully compatible with affordable consumer GPUs.

---

## RETFound ablation (test27 / test30 / test31)

The full model (`configs/retfound_lora.yaml`) exists as test21 (lab PC, 80 epochs) and test27 (P100, 25 epochs). The two
ablations of the pure-transformer `ARCH: retfound` model (see `docs/METHODS.md` §7) were started on the lab PC on 2026-10-15
(test22, test23) and crashed after epoch 1 (full `C:` disk during `torch.save`); the reruns finished on 2026-12-17 as
`test30` (`configs/retfound_lora_nodetail.yaml`) and `test31` (`configs/retfound_frozen.yaml`); results, comparison table
and caveats are in the section "test30 / test31" above. Run command:
`python -m octseg.run_series --configs configs/retfound_lora_nodetail.yaml configs/retfound_frozen.yaml`
(from `E:\python\oct-project` on zueps; `scripts/run_retfound_ablation.sh` also re-runs `retfound_lora.yaml` first).
Open item: both ablations ran 25 epochs, below the 80-epoch minimum of the supervisor plan.

## Experimental history (moved verbatim from the old README)

## Experimental History

### 2026-06-08 (test18 - Transformer Overdrive / Clinical High-Recall)
**Model:** SegFormer (**MiT-B2**)
**Status:** **Completed (Golden Benchmark).**
**Results:** mIoU: **0.6990** | mDice: **0.8118** | mHD95: **74.84** | mASD: **26.16**
**Class Performance:**
- **IRF (Class 1):** Dice: 0.6800 | HD95: 49.12
- **SRF (Class 2):** Dice: 0.8187 | HD95: 94.03
- **PED (Class 3):** Dice: 0.7634 | HD95: 81.38
**Strategy (Matching CNN baselines & Clinical Reality):**
- **Architecture Downgrade:** Returned to MiT-B2 (from B3) due to severe noise overfitting on the small RETOUCH cohort.
- **Clinical High-Recall (Loss & Thresholds):** 
    - In medicine, False Negatives (missing a cyst) are more dangerous than False Positives.
    - **Tversky Tuning:** Shifted balance to strongly penalize False Negatives (`Alpha=0.1`, `Beta=0.9`).
    - **Thresholding:** Replaced strict `argmax` with probability thresholds (IRF triggers at just `0.30` confidence).
- **Morphological Tuning (Addressing Bilinear Blurring):**
    - **IRF Separation:** Added Morphological Opening specifically for IRF to break thin probability bridges, preventing distinct cysts from merging.
    - **PED Sharpening:** SegFormer's 4x upsampling smooths boundaries. Added a 2D Sharpening Filter (Unsharp Mask) to the PED probability map to restore the clinically correct "spiky" RPE lifts.
- **Advanced TTA:** Reintroduced full Test-Time Augmentation (Scales: 0.8, 1.0, 1.2 + Flips) to smooth boundary artifacts and boost DSC.
- **Visual Clarity:** Upgraded attention visualization to Stage 2 (64x64 grid) with Gamma correction for dramatically sharper heatmaps.

### 📊 Comparative Analysis: Test 11-Gold vs. Test 18
| Metric | **Test 11-Gold** (Balanced) | **Test 18** (High-Recall) | Difference |
| :--- | :---: | :---: | :---: |
| **mIoU** | **0.7529** | 0.6990 | -0.0539 |
| **mDice** | **0.8521** | 0.8118 | -0.0403 |
| **mHD95** (lower is better) | **67.31** | 74.84 | +7.53 |
| **mASD** (lower is better) | **22.32** | 26.16 | +3.84 |
| **IRF Dice** (Class 1) | **0.7483** | 0.6800 | -0.0683 |
| **SRF Dice** (Class 2) | **0.8489** | 0.8187 | -0.0302 |
| **PED Dice** (Class 3) | **0.8220** | 0.7634 | -0.0586 |

**Thesis Discussion (The High-Recall Trade-off):**
Test 11-Gold remains the absolute leader in terms of pure spatial overlap and boundary smoothness. However, **Test 18 represents the "Clinical Safe-Mode" version of the project.** By shifting Tversky to 0.1/0.9 and lowering thresholds to 0.30, we intentionally allowed more False Positives to ensure that no pathology (especially IRF) is missed. The drop in metrics is a mathematical artifact of this aggressive detection strategy—a "thicker" predicted boundary or a low-confidence detection of a tiny cyst slightly reduces the Dice denominator, but drastically increases clinical utility for a radiologist who would rather verify a false alarm than miss a treatable lesion.

**Empirical Results & Clinical Analysis (Ablation on Morphological Tuning):**
- **Thesis Conclusion:** Test 18 achieved the highest clinical sensitivity. While mIoU stayed around 0.70, the boundary precision (BP) and separation of IRF cysts significantly improved. The model now prioritizes detecting every potential cyst, even with low confidence (0.30 threshold), making it a much more valuable clinical assistant than raw CNN models that prioritize clean backgrounds over pathology recall.

### 2026-06-08 (test17 - THE FINAL SCALE-UP - COMPLETED/FAILED)
**Model:** SegFormer (**MiT-B3**)
**Status:** **Completed (Architecture Dropped).**
**Strategy (Scaling for Precision):**
- **Architecture:** Scaling to MiT-B3 (~44M parameters) to capture high-frequency clinical details.
- **Regularization:** Increased **Dropout to 0.3** to prevent overfitting on the small RETOUCH cohort.
- **True Relaxed Post-Processing:** 
    - **Removed all morphological operations** (`MORPH_OPEN`, `MORPH_CLOSE`).
    - Reduced **MIN_REGION to 5px** to allow B3's sharper features to persist.
    - This allows the model's raw high-resolution output to drive the final metrics without artificial distortion.
- **Consistency:** Maintaining the successful Test 16 pipeline (Fixed weights `[0.5, 5.0, 2.0, 2.0]`, Argmax, Focal-Tversky).
**Analysis:** Scaling to MiT-B3 caused severe overfitting on the small 56-patient training set, even with high dropout. The model memorized noise, leading to suppressed metrics in validation compared to MiT-B2. Strategy abandoned in favor of Test 18 (MiT-B2 + advanced TTA).

### 2026-06-03 (test16 - THE FINAL STABILITY RUN - COMPLETED)
**Model:** SegFormer (**MiT-B2**)
**Results:** mIoU: **0.7621** (Epoch 37 Record), Final Eval mIoU: **0.7069**.
**Analysis:** Confirmed that MiT-B2 can reach record intelligence, but final metrics were suppressed by over-aggressive post-processing (lessons applied to Test 17).


### 2026-06-03 (test15 - Anatomical Masking Regression)
**Results:** mIoU: **0.7013** (Performance Drop).
**Analysis:** Attempting to mask the loss during training blinded the model to anatomy-pathology boundaries, leading to disconnected predictions.

### 2026-06-03 (test14 - Clinical Refinement)
**Results:** mIoU: **0.7405**, mDice: **0.8431**, mHD95: **67.97**.
**Key Success:** Integrated **Soft-CRF** (Bilateral smoothing) and **Attention Maps**. Proved that B2 is the "sweet spot" for 12GB VRAM.

### 2026-05-29 (test11 - The Golden Model)
**Results:** mIoU: **0.7529** (Record), mDice: **0.8521**, mHD95: **67.30**.
**Conclusion:** Confirmed that 2.5D context + heavy regularization (Dropout 0.2) is the optimal setup for Transformer-based OCT segmentation.
**Correction (2026-12-26):** this run did not isolate the effect of 2.5D. The only ablation that does is test33, and it is inconclusive (see "test33" above).
