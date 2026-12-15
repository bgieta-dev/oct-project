# Roadmap

State of 2026-12-15. What is still missing for the thesis (requirement matrix, inconsistencies, effort estimates):
`docs/GAP_ANALYSIS.md`. Hosts, access and the Windows run procedure: `docs/INFRASTRUCTURE.md`. Past runs and results:
`docs/EXPERIMENTS.md`, `docs/results/*.csv`.

Training host: **zueps (RTX 3060, 12 GB, primary)**; the P100 and CPU are supplementary. Runs on zueps are
sequential (one GPU job at a time) and start from `E:\python\oct-project`.

**Deadline: December 2026 (confirmed 2026-12-15), so the horizon is about two weeks.** The plan below fits one RTX 3060;
items that do not fit are *out of scope* and are described in the thesis as limitations (`docs/GAP_ANALYSIS.md` §6).
Experiment ids are chronological since 2026-12-15 (`docs/EXPERIMENTS.md` "Numbering", `docs/results/test_numbering.csv`).
The P100 checkpoints are on zueps in `outputs\p100_models\` (`p100_test20_base` = test24, `p100_test21_base` = test25,
`p100_test22_irf_expert` = expert of test26, `p100_test23_retfound` = test27).

## Status

| item | code | lab run |
|---|---|---|
| Shared groundwork: `split_files`, `ARCH` / `DEVICE_OVERRIDE` / `WEIGHT_DECAY`, N-D Tversky, `slice_mean_iou`, `Peak training VRAM` log | done | — |
| Test19 base (SegFormer-B2) | done | done; recheck with the current package on zueps: **mIoU 0.7058** (reported 0.7029; accepted, within ±0.005, no retraining) |
| Test19 IRF expert (`octseg.train_expert --name test19-expert`, 60 epochs) | done | **in progress on zueps**, ~8 min / epoch (~8 h) |
| Hybrid merge selection (`octseg.sweep_hybrid`, val) and single test evaluation | done | next, after the expert |
| Inference time / VRAM benchmark (`octseg.benchmark`) | done | P100 + CPU done (10 runs, supplementary, `docs/results/benchmarks.csv`); **RTX 3060 (primary) to be rerun** on an idle GPU, including a measured hybrid |
| Native 3D SwinUNETR (`configs/swin_unetr_3d.yaml`) | done | smoke (2 epochs) + full run pending; no result exists yet |
| RETFound-OCT + LoRA (test21 lab 80 ep., test27 P100 25 ep.) and foundation hybrid (test28) | done | done: test21 mIoU 0.6744, test27 mIoU 0.6868, test28 mIoU 0.7096 |
| RETFound ablations `retfound_lora_nodetail.yaml`, `retfound_frozen.yaml` | done | first attempt (test22, test23) failed on zueps (C: disk full during `torch.save`); **rerun pending** from `E:` |
| More training data (`Maksymilian.tex`) | out of scope | — |

## Next steps on zueps

1. Let `test19-expert` finish (60 epochs, expected about 2026-12-16 00:50). Base: `experiments\test19\best_model.pth`
   (`--base-weights`); expert: `outputs\runs\2026-12-15_16-46-09_test19-expert\best_model.pth`.
2. Select the merge variant on **val**:
   `python -m octseg.sweep_hybrid --base-weights <base> --expert-weights <expert> --split val --name test19-sweep`.
3. If the sweep logs a best variant, run its logged `evaluate_hybrid` command **once** on test with
   `--output outputs/hybrid_eval/test19-hybrid`. If it logs "hybrid not adopted", the reported model is the base.
   Write the chosen values into `configs/hybrid.yaml` (`HYBRID_*`), record the decision under "Decisions recorded",
   promote the runs (`docs/EXPERIMENTS.md`; the evaluated hybrid becomes `test29`).
4. Benchmarks on the RTX 3060 (idle GPU, nothing training), same commands as before:
   `python -m octseg.benchmark --config configs/base.yaml --model <base> --device cuda --name bench-segformer-gpu`,
   with `--config configs/hybrid.yaml --expert-config configs/irf_expert.yaml --expert-weights <expert>` for the
   hybrid, `--device cpu --slices 20` for the CPU, `--config configs/swin_unetr_3d.yaml --volumes 3` for 3D. Keep the
   P100/CPU rows as supplementary (`role` column of `benchmarks.csv`).
5. **SwinUNETR 3D:** `outputs/pretrained/model_swinvit.pt` (MONAI release asset), smoke run
   `python -m octseg.pipeline --config configs/swin_unetr_3d.yaml --name swin3d-smoke --epochs 2` (`Peak training
   VRAM` must be < 11000 MB; otherwise `SWIN_ROI: [32, 128, 128]`, then `SWIN_FEATURE_SIZE: 24` +
   `SWIN_PRETRAINED: null`; record time per epoch), then the full run with
   `scripts\run.bat --config configs/swin_unetr_3d.yaml`, `evaluate3d` and benchmark. Cap the epochs after the smoke run so the
   full run stays within about 48 h (proposal); if it does not fit, describe the shortened schedule or the missing result as a limitation.
6. **RETFound ablations (rerun of the failed test22/test23 configs):** `scripts\run_retfound_ablation.bat`
   (preflights the weights, three consecutive runs; the first repeats `retfound_lora.yaml`). The failed runs keep their ids
   (`test22`, `test23`), so the reruns get the next free `testN` numbers. Run from `E:`; after "GPU is lost" run
   `scripts\recover_gpu.bat` and rerun the remaining configs.
7. Push results with `scripts\git_update.bat "<message>"`.

## Thesis-critical items (P0 in `docs/GAP_ANALYSIS.md` §6, horizon about two weeks)

* P0-01 **closed:** deadline = December 2026 (confirmed 2026-12-15). The remaining questions for the supervisor are P1-13;
  the answers do not block the work.
* P0-02 inventory of checkpoints and free space on zueps (the P100 checkpoints are already in `outputs\p100_models\`);
  `pip freeze > requirements-lab-freeze.txt`; off-lab copy.
* P0-03 repair the evidence: **done** (chronological numbering, index/CSV provenance). P0-03b: artifacts or source for
  `test26-calibrated` (the P100 host holds an uncommitted `metrics.yaml` with a different mHD95).
* P0-04 SwinUNETR results (step 5 above); P0-08 RTX 3060 benchmark with a measured hybrid (step 4); P0-10 IRF expert and
  hybrid on the test19 base (steps 1-3).
* P0-05 / P0-06 CNN numbers from Eryk: **data present** (`docs/results/cnn_vs_transformer.md`), **provenance missing**
  (thesis Tab. 5.1 runs: CLAHE/TTA/1024 px/nnU-Net; `tabela_wyniki.xlsx`); metric definitions confirmed identical; one metric definition (3-class and
  4-class mIoU/mDice, HD95 in px with policy `skip`).
* P0-07 correct claims and numbers in the thesis (units, thresholds, LR schedule, "best model", 2.5D, CPU timings).
* P0-09 remove the GitHub token from the `origin` URL on zueps (credential helper, revoke the token).
* P0-11 / P0-12 / P0-13 writing track, in parallel with the GPU runs: extend the thesis to at least 50 pages, error analysis
  and prediction figures, formal faculty requirements (abstract, declarations).

P1 (in this order, if time and GPU allow): cross-device Spectralis → Cirrus, per-device evaluation with bootstrap CI, RETFound
ablations, 2D-vs-2.5D, attention analysis, bibliography, presentation, questions for the supervisor. **Out of scope, to be
described as limitations:** SegFormer-B3 in the final pipeline (about 27 h), extra seeds (about 22.8 h), reproduction of
test11-gold, CNN + Transformer ensemble, AROI / MedSAM2 / multi-task, W&B / TensorBoard, the .mhd conversion script.
Details and effort estimates: `docs/GAP_ANALYSIS.md` §6.

## Decisions recorded

* **Expert input = 2.5D** (t-1, t, t+1), same as the base model. Before the reorganisation the expert config said
  "force 2D" but `train.py` did not pass it to `OCTDataset`, so the expert silently trained on 2.5D while
  `hybrid_inference.py` fed it the middle slice replicated ×3. Now `configs/irf_expert.yaml` has `USE_25D: true`,
  the config reaches the dataset (regression test in `tests/test_dataset.py`), and the hybrid feeds both models the
  same image (and refuses mismatching `USE_25D`).
* **Expert batch size** follows its backbone (mit-b0: 16 × 2) instead of inheriting the mit-b2 values.
* **Tversky α/β for the expert: 0.3 / 0.7** (as implemented). The original plan said 0.05 / 0.95; the extreme
  setting is not run.
* **Merge logic.** "Expert mask replaces base IRF" is implemented as `HYBRID_ENSEMBLE_MODE: replace`; the planned
  "OR at expert confidence > 0.7" needs no code, because the expert threshold 0.25 already includes every pixel above
  0.7. The variant is chosen on the validation split by `octseg.sweep_hybrid` among 14 candidates (soft
  linear/confidence/max, hard, replace): highest IRF Dice among the variants that beat the base IRF Dice and keep
  SRF/PED Dice within 0.01 of the base. **Open:** the sweep for the new expert has not run; record the chosen variant
  and its val/test numbers here after step 3.
* **Boundary Loss** stays off (destabilised training in tests 13/15; +3.0 mHD95 in the test16 trial).

### Targets

* IRF IoU > 0.65 (test19 base: 0.5335), IRF Dice > 0.73 (0.6958), mHD95 < 68 (73.75).
* Predicted IRF region count approaching GT (test19 base: 4.5 predicted vs 8.9 GT per slice).
* CPU inference < 500 ms per B-scan (base), < 1 s per slice for the hybrid (measure with `octseg.benchmark`).

## Benchmark and thesis

* Inference time / VRAM: per-run numbers live in `docs/results/benchmarks.csv` (columns `machine`, `role`,
  `mode` = forward / pipeline / hybrid, `peak_vram_mb`). The 2026-11-03 runs used the pre-dedup code and ran while a
  container used the same GPU (inflated times; the only source of measured hybrid timings); the 2026-11-13 runs used
  the current package. The thesis hybrid timings must be measured (step 4), not summed from base + expert.
* Comparison table: nnUNet (Eryk) vs SegFormer-B2 vs SwinUNETR 3D vs RETFound + LoRA, plus inference time / VRAM per
  model.
* Thresholds: the reported test18/test19 snapshots use SRF/PED thresholds 0.40 and `MIN_REGION_SIZE` 50, the current
  `configs/base.yaml` 0.80 and 80 (see `docs/METHODS.md` §3); the thesis must state the values that produced its
  numbers.
* Figure captions "Stage 6/11" in `docs/thesis/Maksymilian.tex` must read "blok 6/11" (encoder block indices, see
  `docs/METHODS.md` §5).
* Thesis chapters still open: see `docs/GAP_ANALYSIS.md` §3.

## Post-thesis ideas

* Cross-device calibration (fine-tuning on AROI or Spectralis-only subsets).
* MedSAM-2 zero-shot experiments for rare OCT pathologies.
