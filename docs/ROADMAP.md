# Roadmap

State of 2026-12-26. What is still missing for the thesis (requirement matrix, inconsistencies, effort estimates):
`docs/GAP_ANALYSIS.md`. Hosts, access and the Windows run procedure: `docs/INFRASTRUCTURE.md`. Past runs and results:
`docs/EXPERIMENTS.md`, `docs/results/*.csv`.

Training host: **zueps (RTX 3060, 12 GB, primary)**; the P100 and CPU are supplementary. Runs on zueps are
sequential (one GPU job at a time) and start from `E:\python\oct-project`.

**Deadline: December 2026 (confirmed 2026-12-15).** Items that do not fit are *out of scope* and are described in the thesis
as limitations (`docs/GAP_ANALYSIS.md` §6).
Experiment ids are chronological since 2026-12-15 (`docs/EXPERIMENTS.md` "Numbering", `docs/results/test_numbering.csv`).
The P100 checkpoints are on zueps in `outputs\p100_models\` (`p100_test20_base` = test24, `p100_test21_base` = test25,
`p100_test22_irf_expert` = expert of test26, `p100_test23_retfound` = test27).

## Status

| item | code | lab run |
|---|---|---|
| Shared groundwork: `split_files`, `ARCH` / `DEVICE_OVERRIDE` / `WEIGHT_DECAY`, N-D Tversky, `slice_mean_iou`, `Peak training VRAM` log | done | — |
| Test19 base (SegFormer-B2) | done | done; recheck with the current package on zueps (test split): **mIoU 0.7058**, mDice 0.8169, mHD95 72.517, mASD 24.826 (reported 0.7029; accepted, within ±0.005, no retraining) |
| Test19 IRF expert (`octseg.train_expert --name test19-expert`, 60 epochs) | done | **done** on zueps 2026-12-15 (16:46 – 22:04, about 5.3 h), best val mIoU 0.7440; checkpoint on zueps only |
| Hybrid merge selection (`octseg.sweep_hybrid`, val) and single test evaluation | done | **done** (`test29`): sweep selected `replace` (val IRF Dice 0.6099 → 0.6424); test mIoU 0.7142 / mDice 0.8238, IRF Dice 0.7224 |
| Inference time / VRAM benchmark (`octseg.benchmark`) | done | **RTX 3060 (primary) done 2026-12-17** (SegFormer-B2 forward 29.5 ms / pipeline 201.7 ms / 932 MB; expert MiT-B0 11.4 / 70.7 ms; measured hybrid 277.5 ms; RETFound 150.5 / 956.3 ms / 1730 MB); CPU SegFormer + hybrid done; **SwinUNETR 3D done 2026-12-25** (forward 64.0 / pipeline 131.1 ms per B-scan, 6335 MB); P100 and earlier CPU runs supplementary (`docs/results/benchmarks.csv`, `docs/EXPERIMENTS.md`). RETFound on the zueps CPU: open, see below |
| Reproduction of P100 hybrids on the RTX 3060 (`experiments/reproduction_rtx3060/`) | done | **done 2026-12-17**: test26 (mIoU 0.7233 / mDice 0.8306), test28 (0.7096 / 0.8211), test29 re-evaluation (0.7142 / 0.8238) identical to the earlier records; **2026-12-25**: test26-calibrated 0.7239 / 0.8310, mHD95 72.71 (the documented 71.21 was unsupported and is corrected) |
| Native 3D SwinUNETR (`configs/swin_unetr_3d.yaml`) | done | **done 2026-12-20** (`test32`, 300 epochs, pretrained encoder): mIoU 0.5695 / mDice 0.7009, mHD95 97.09, below every SegFormer-B2 run |
| RETFound-OCT + LoRA (test21 lab 80 ep., test27 P100 25 ep.) and foundation hybrid (test28) | done | done: test21 mIoU 0.6744, test27 mIoU 0.6868, test28 mIoU 0.7096 |
| RETFound ablations `retfound_lora_nodetail.yaml`, `retfound_frozen.yaml` | done | **done 2026-12-17** on zueps (first attempt test22, test23 failed: C: disk full): test30 (no detail branch) mIoU 0.6057 / mDice 0.7333, test31 (frozen encoder) 0.5801 / 0.7125, test27 reference 0.6868 / 0.8023 (P100); 25 epochs, below the 80-epoch minimum of the supervisor plan; `docs/EXPERIMENTS.md` |
| Scanner comparison, calibrated test26 vs test24 (`octseg.evaluate_patients`, P1-02) | done | **done 2026-12-25**, inconclusive: mean fluid Dice per patient +0.0175, 95% interval [-0.0323, +0.0689], 7 test patients; `docs/EXPERIMENTS.md` "Scanner comparison" |
| 2D vs 2.5D ablation (`configs/base_2d.yaml`, P1-05) | done | **done 2026-12-26** (`test33`), inconclusive: mean fluid Dice per patient, 2D minus 2.5D (test20), -0.0304, 95% interval [-0.0970, +0.0205], 7 test patients; pooled mIoU 0.7203 / mDice 0.8277 against 0.7125 / 0.8220; `docs/EXPERIMENTS.md` "test33" |
| Three binary experts without a base (`octseg.evaluate_experts`, `configs/three_experts.yaml`) | done | **done 2026-12-26** (`test34`), inconclusive: mean fluid Dice per patient, calibrated experts minus test20, -0.0126, 95% interval [-0.0844, +0.0607], 7 test patients; pooled mIoU 0.7282 / mDice 0.8324 against 0.7132 / 0.8225 with the same clean-up; `docs/EXPERIMENTS.md` "test34" |
| More training data (`Maksymilian.tex`) | out of scope | — |

## Open items

The only list of remaining work; ids and effort estimates: `docs/GAP_ANALYSIS.md` §6. Next free experiment id: `test35`.

Experiments and evaluation (zueps, one GPU job at a time):

Items 1–4 are the plan agreed on 2026-12-25, in this order. Items 1–3 are done; the only one left is the optional item 4.
Experiments stop at the end of 2026-12-30; whatever is not finished by then becomes a limitation in the thesis
([ADR 0018](decisions/0018-kolejnosc-i-koniec-eksperymentow.md)).

1. **P1-02** scanner comparison: done 2026-12-25, inconclusive ([ADR 0016](decisions/0016-porownanie-skanerow.md),
   `docs/EXPERIMENTS.md` "Scanner comparison"). Pasting it into the thesis belongs to P0-07.
2. **P1-05** 2D vs 2.5D: done 2026-12-26 (`test33`), inconclusive ([ADR 0015](decisions/0015-ablacja-2d-powtorzony-przekroj.md),
   `docs/EXPERIMENTS.md` "test33"). The thesis keeps 2.5D as a design choice whose benefit was not confirmed; pasting it into the
   thesis belongs to P0-07.
3. **Three binary experts without a base**: done 2026-12-26 (`test34`), inconclusive
   ([ADR 0011](decisions/0011-trzej-eksperci-bez-bazy.md), `docs/EXPERIMENTS.md` "test34"). Pasting it into the thesis belongs to
   P0-07.
4. **P1-01** cross-device Spectralis → Cirrus, only if time remains: needs a configurable split directory, then about 3 h of GPU
   time.

Not part of that plan:

5. **RETFound CPU benchmark on zueps**: not measured. Earlier attempts coincided with GPU driver crashes; the cause is not
   established (`docs/incidents/2026-12-17-zueps-gpu-bsod.md`). A supplementary CPU measurement from 2026-11-13 is in
   `docs/results/benchmarks.csv`. Command: `python -m octseg.benchmark --config configs/retfound_lora.yaml --model <checkpoint>
   --device cpu --slices 10 --name bench-retfound-cpu`.
6. **80-epoch reruns of test30 / test31** (about 27 h and 11 h): both ran 25 epochs, the supervisor plan asks for at least 80.

Thesis and organisation:

7. **P0-07** correct claims and numbers in the thesis (units, thresholds, LR schedule, "best model", 2.5D, SwinUNETR,
   test26-calibrated, timings); ready-to-paste corrections: `docs/projects/thesis-worksheet.md`.
8. **P0-06** one metric definition: 3-class next to 4-class mIoU / mDice, HD95 in px with policy `skip`, ASD defined.
9. **P0-05** CNN numbers from Eryk: the data is here (`docs/results/cnn_vs_transformer.md`), the provenance of the CNN rows of
   thesis Tab. 5.1 is missing (CLAHE, TTA, 1024 px, nnU-Net, `tabela_wyniki.xlsx`).
10. **P0-11** extend the thesis to at least 50 pages; **P0-12** error analysis and prediction figures; **P0-13** formal faculty
    requirements (abstract, declarations).
11. **P0-09** remove the GitHub token from the `origin` URL on zueps (credential helper) and revoke it.
12. **P1-08** quantitative attention analysis, **P1-10** bibliography, **P1-11** presentation, **P1-13** questions for the
    supervisor.
13. **P0-02** done 2026-12-25: `requirements-lab-freeze.txt` (zueps venv) and an off-lab checkpoint copy (`docs/INFRASTRUCTURE.md`).

**Out of scope, to be described as limitations:** SegFormer-B3 in the final pipeline (about 27 h), extra seeds (about 22.8 h),
a capacity-matched control for the binary experts ([ADR 0017](decisions/0017-bez-kontroli-pojemnosci.md)),
reproduction of test11-gold, CNN + Transformer ensemble, AROI / MedSAM2 / multi-task, W&B / TensorBoard, the .mhd conversion
script.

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
  SRF/PED Dice within 0.01 of the base. **Decided (test19 base + `test19-expert`, 2026-12-16):** `replace` (val IRF
  Dice 0.6424 vs base 0.6099, SRF/PED Dice unchanged; best soft variant `linear` 0.6 / 0.35 reaches 0.6340). Single test
  evaluation (`test29`): mIoU 0.7142, mDice 0.8238, mHD95 74.55, mASD 24.22, IRF IoU 0.5655 / Dice 0.7224. The hybrid
  is adopted for the test19 base (IRF Dice +0.027 vs the reported test19 base 0.6958; against the base recheck mIoU
  0.7058 / mDice 0.8169: +0.0084 / +0.0069) but stays below the targets below and below test26 (0.7233 / 0.8306).
* **Boundary Loss** stays off (destabilised training in tests 13/15; +3.0 mHD95 in the test16 trial).

### Targets

* IRF IoU > 0.65 (test19 base: 0.5335), IRF Dice > 0.73 (0.6958), mHD95 < 68 (73.75).
  Status with the test29 hybrid: IRF IoU 0.5655 **not met**, IRF Dice 0.7224 **not met** (close), mHD95 74.55 **not met**
  (worse than the base recheck 72.517 and than test19 73.75). The thesis states the targets as not reached.
* Predicted IRF region count approaching GT (test19 base: 4.5 predicted vs 8.9 GT per slice; test29: 5.6, closer but
  not equal).
* CPU inference < 500 ms per B-scan (base), < 1 s per slice for the hybrid (measure with `octseg.benchmark`).

## Benchmark and thesis

* Inference time / VRAM: per-run numbers live in `docs/results/benchmarks.csv` (columns `machine`, `role`,
  `mode` = forward / pipeline / hybrid, `peak_vram_mb`). The 2026-11-03 runs used the pre-dedup code and ran while a
  container used the same GPU (inflated times; the only source of measured hybrid timings); the 2026-11-13 runs used
  the current package. The thesis hybrid timings must be the measured ones (2026-12-17), not sums of base + expert.
* Comparison table: nnUNet (Eryk) vs SegFormer-B2 vs SwinUNETR 3D vs RETFound + LoRA, plus inference time / VRAM per
  model.
* Thresholds: the reported test18/test19 snapshots use SRF/PED thresholds 0.40 and `MIN_REGION_SIZE` 50, the current
  `configs/base.yaml` 0.80 and 80 (see `docs/METHODS.md` §3); the thesis must state the values that produced its
  numbers.
* Figure captions "Stage 6/11" in `docs/thesis/Maksymilian.tex` must read "blok 6/11" (encoder block indices, see
  `docs/METHODS.md` §5).
* Thesis chapters still open: see `docs/GAP_ANALYSIS.md` §3.

## Eksperci binarni SRF/PED (zakończone 2026-12-26)

Wynik (`test34`): nierozstrzygnięty, kryterium sukcesu niespełnione. Średni Dice płynu na pacjenta, skalibrowani eksperci minus test20: -0.0126, 95% przedział [-0.0844, +0.0607]. Szczegóły: `docs/EXPERIMENTS.md` „test34”. Plan z 2026-12-25, zapisany przed wynikami; wszystkie decyzje: [docs/decisions/](decisions/README.md).

* Cel: modele binarne kontra model wieloklasowy ([0001](decisions/0001-cel-eksperci-binarni.md)).
* Eksperyment główny: trzej osobni eksperci (IRF, SRF, PED) bez bazy; drugorzędny: baza test24 + ci sami eksperci ([0011](decisions/0011-trzej-eksperci-bez-bazy.md)).
* Eksperci: IRF z test26 bez zmian; SRF i PED: MiT-B0, 2.5D, 60 epok, Dice + entropia krzyżowa ([0013](decisions/0013-trening-trzech-ekspertow.md)).
* Scalanie: kalibracja Platta na walidacji, próg 0.5, wygrywa najwyższa pewność, w pozostałych pikselach tło; surowa pewność jako ablacja; wariant z bazą: średnia 50/50 ([0012](decisions/0012-scalanie-kalibracja-platta.md)).
* Kryterium: jeden Dice płynu na pacjenta (7), sparowany bootstrap; sukces tylko przy zysku >= 0.01 i przedziale bez 0. Główne porównanie z test20, dodatkowo różnica względem skalibrowanego test26; wyniki per klasa opisowe ([0014](decisions/0014-jeden-dice-na-pacjenta.md)).
* Bez kontroli pojemności; ograniczenie: eksperci MiT-B0 kontra wieloklasowy MiT-B2 ([0017](decisions/0017-bez-kontroli-pojemnosci.md)).
* Referencje: test26/test28 ponownie ewaluowane na RTX 3060, test29 obok ([0003](decisions/0003-przebiegi-referencyjne.md)).
* Wznawialny trening ([0009](decisions/0009-wznawialny-trening.md)); dokumentacja ([0010](decisions/0010-dokumentacja-decyzji.md)).

## Post-thesis ideas

* Cross-device calibration (fine-tuning on AROI or Spectralis-only subsets).
* MedSAM-2 zero-shot experiments for rare OCT pathologies.
