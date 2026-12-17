# OCT Fluid Segmentation (SegFormer, RETOUCH)

Automated segmentation of retinal fluid in OCT B-scans with SegFormer (MiT) transformers — part of an engineering
thesis at Poznan University of Technology (2026; authors: Maksymilian Naskret, Eryk Naumienko; this repository is
Maksymilian's SegFormer part, the nnUNet baseline is Eryk's).

Classes: **IRF** (intraretinal fluid), **SRF** (subretinal fluid), **PED** (pigment epithelium detachment).

Highlights: patient-stratified split frozen on disk, 2.5D input (slices *t-1, t, t+1*), Focal + Tversky loss,
clinical high-recall thresholds, test-time augmentation, a binary IRF expert with hybrid ensembling, and attention
maps for interpretability. Methods are described in [docs/METHODS.md](docs/METHODS.md) (Polish).

## Results (test split: 7 patients)

| Metric | Test 11-Gold (balanced) | Test 18 (high-recall) |
| :--- | :---: | :---: |
| mIoU | **0.7529** | 0.6990 |
| mDice | **0.8521** | 0.8118 |
| mHD95 (lower is better) | **67.31** | 74.84 |
| mASD (lower is better) | **22.32** | 26.16 |
| IRF / SRF / PED Dice | **0.7483 / 0.8489 / 0.8220** | 0.6800 / 0.8187 / 0.7634 |

Test 18 trades overlap for sensitivity (Tversky 0.1/0.9, IRF threshold 0.30). The full run history is in
[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md). Test 19 retrained the SegFormer-B2 base (mIoU 0.7029, mDice 0.8150,
IRF / SRF / PED Dice 0.6958 / 0.8222 / 0.7564; recheck with this package: mIoU 0.7058); its IRF expert is being
trained and the hybrid has not been evaluated yet, see [docs/ROADMAP.md](docs/ROADMAP.md). Reported numbers were produced on the Windows lab machine with the code of the
corresponding `experiments/test*/` snapshot, not with this refactored package.

## Layout

```
octseg/            importable package (run modules with `python -m octseg.<module>`)
  config.py          Config dataclass + YAML loading     splits.py        patient splits (frozen files)
  dataset.py         2.5D patient-aware loader           losses.py        Focal / Tversky / Boundary
  postprocess.py     TTA, thresholds, region cleanup     metrics.py       IoU/Dice/HD95/ASD, HD95 policy
  train.py           2D training loop                    evaluate.py      test-set evaluation
  optim.py           SAM optimizer + AdamW builder       model.py         SegFormer / RETFound+LoRA / SwinUNETR
  hybrid_inference.py  base + IRF expert ensemble        evaluate_hybrid.py
  sweep_hybrid.py    hybrid merge-variant selection on val
  calibrate_postprocess.py post-processing grid calibration (SRF/PED/sharpening/3D filter)
  volume_data.py     3D volumes + MONAI transforms       train3d.py, evaluate3d.py   SwinUNETR 3D
  benchmark.py       inference latency / peak VRAM
  attention_visualizer.py                                viz.py, runs.py   figures, run dirs, experiment promotion
  pipeline.py        train -> eval -> attention -> snapshot [-> experiments/testN]
  pipeline_hybrid.py turnkey: train expert -> val sweep -> test eval [-> experiments/testN]
  run_series.py      several configs as consecutive testN experiments
  train_expert.py    binary IRF expert
configs/           base.yaml, sam_adamw.yaml, test25.yaml, irf_expert.yaml, hybrid.yaml, swin_unetr_3d.yaml,
                   retfound_lora.yaml, retfound_lora_nodetail.yaml, retfound_frozen.yaml
splits/            train/val/test patient lists (frozen, seed 42)
tests/             pytest (synthetic data, CPU, seconds)
scripts/           run.sh / run.bat (pipeline + auto-promotion), run_hybrid_p100.sh / .bat,
                   run_remote_hybrid.sh / .bat, run_calibrate_p100.sh / .bat,
                   run_remote_calibrate.sh / .bat, run_retfound_ablation.sh / .bat,
                   run_p100.sh, run_remote_p100.sh / .bat, git_update.sh / .bat,
                   recover_gpu.ps1 / .bat (wrappers of the root scripts)
run.sh / run.bat   root local launcher (runs configs/test25.yaml by default, auto-promotes, calls git_update)
run_hybrid_p100.sh / .bat  dedicated P100 hybrid runner (frees container VRAM, auto-promotes, syncs to git)
run_calibrate_p100.sh / .bat P100 post-processing calibration runner (frees container VRAM, runs sweep)
run_remote_p100.sh / .bat  remote P100 launcher (SSH connects to 192.168.1.131, pulls git, launches/attaches tmux)
run_remote_hybrid.sh / .bat remote hybrid launcher (SSH connects to 192.168.1.131, runs oct_hybrid tmux session)
run_remote_calibrate.sh / .bat remote calibration launcher (SSH connects to 192.168.1.131, runs oct_calibrate tmux session)
git_update.sh/.bat git add + commit + pull --rebase + push
recover_gpu.ps1/.bat  Windows: recover an NVIDIA GPU reported as "GPU is lost" without a reboot (admin)
docs/              documentation (see "Documentation" below); thesis/ holds the LaTeX sources
experiments/       frozen history: test19..test29 (numbered by run date), benchmarks/, legacy_root/ (test2..test18 in git history, commit 4657305)
outputs/           gitignored: new runs, evaluations, sweeps, benchmarks, checkpoints
data_folder/       gitignored: dataset
analysis/          gitignored: unrelated code from another project (kept for reference)
```

## Setup

```bash
python3.13 -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install torch==2.11.0                                # pick the build for your platform (CUDA / ROCm / CPU)
pip install -r requirements.txt
pip install -r requirements-dev.txt                      # pytest, ruff (optional)
cp .env.example .env                                     # optional: DISCORD_WEBHOOK_URL for run notifications
```

`nvidia/mit-b*` backbones are downloaded from the Hugging Face hub on first use. `ARCH: retfound` configs
(`configs/retfound_*.yaml`) need the gated `YukunZhou/RETFound_mae_natureOCT` weights: accept the access form on
Hugging Face and set `HF_TOKEN` in `.env` (training only; evaluation loads the trained checkpoint without it).

## Data

Place the RETOUCH slices as `data_folder/cropped_images/` and `data_folder/cropped_masks/` (same file names,
`{device}_{patient_id}_{slice_id}.png`, masks: 0 = background, 1 = IRF, 2 = SRF, 3 = PED). Use another location with
`OCT_DATA_DIR=/path/to/data`. The split is read from `splits/*.txt`; regenerate it only deliberately with
`python -m octseg.splits`.

## Usage

All commands run from the repository root. Every CLI accepts `--config <yaml>`; run directories are
`outputs/runs/<timestamp>_<name>/` unless `--output` is given.

```bash
python -m octseg.pipeline --name my-run [--epochs N] [--config configs/base.yaml]   # train + eval + attention + snapshot
python -m octseg.train --name train-only [--epochs N]                                # training only
python -m octseg.train_expert --name irf-expert                                      # binary IRF expert (configs/irf_expert.yaml)
python -m octseg.evaluate --model outputs/runs/<run>/best_model.pth [--output DIR]
python -m octseg.evaluate --config configs/irf_expert.yaml --model <expert>.pth      # expert alone
python -m octseg.evaluate_hybrid --base-weights <base>.pth --expert-weights <expert>.pth [--ensemble-mode soft|hard|replace ...]
python -m octseg.sweep_hybrid --base-weights <base>.pth --expert-weights <expert>.pth [--split val]   # pick the merge variant on val
python -m octseg.pipeline_hybrid --base-weights <base>.pth [--expert-weights <expert>.pth] [--promote] # turnkey expert train + sweep + eval
python -m octseg.calibrate_postprocess --base-weights <base>.pth [--expert-weights <expert>.pth]       # zero-compute postprocess grid sweep
python -m octseg.benchmark --config configs/base.yaml --model <base>.pth [--device cpu|cuda]          # latency + peak VRAM
python -m octseg.pipeline --config configs/swin_unetr_3d.yaml --name swin3d                            # native 3D SwinUNETR
python -m octseg.attention_visualizer --model <base>.pth
python -m octseg.pipeline --promote [--config ...]                                   # + copy to experiments/testN (next free N)
scripts/run.sh [--config ...]           # pipeline --promote, activates venv (scripts\run.bat on Windows)
./run_remote_hybrid.sh [<base>.pth]     # remote turnkey hybrid pipeline on P100 via SSH / tmux (.bat on Windows)
./run_hybrid_p100.sh [<base>.pth]       # run hybrid on P100 locally with VRAM freeing and git auto-sync
./run_remote_calibrate.sh [<base>.pth]  # remote post-processing calibration on P100 via SSH / tmux (.bat on Windows)
./run_calibrate_p100.sh [<base>.pth]    # run calibration on P100 locally with VRAM freeing
scripts/run_retfound_ablation.sh [--push]   # RETFound LoRA / no-detail / frozen, one after another (testN..N+2; .bat on Windows)
python -m octseg.run_series --configs a.yaml b.yaml [--epochs N] [--push]   # any configs sequentially, summary table at the end
pytest                                  # unit tests
```

Each run directory holds `config.yaml`, `git.txt`, `src/`, `metrics.yaml`, `predictions.png`, logs and the
checkpoint. Missing or mismatching checkpoints raise an error instead of silently evaluating an untrained model.

## Checkpoints

`*.pth` files are never committed. No SegFormer checkpoint is stored in this repository; the checkpoints of the
reported runs live on the lab machine (see [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)).

## Documentation

| file | content |
| :--- | :--- |
| `README.md` | this overview, setup, usage |
| `AGENTS.md` | repository conventions and invariants for coding agents |
| [docs/METHODS.md](docs/METHODS.md) | methods as implemented in `octseg/` (Polish) |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | run history, index of `experiments/`, promotion procedure |
| [docs/ROADMAP.md](docs/ROADMAP.md) | current status and next runs |
| [docs/decisions/](docs/decisions/README.md) | decision records (ADR, Polish): binary SRF/PED experts plan |
| [docs/GAP_ANALYSIS.md](docs/GAP_ANALYSIS.md) | what is still missing for the thesis (Polish, requirement matrix, P0/P1/P2 list) |
| [docs/INFRASTRUCTURE.md](docs/INFRASTRUCTURE.md) | hosts (zueps primary, P100 supplementary), access, disk rules, run procedure (Polish) |
| [docs/results/](docs/results/) | `all_experiments.csv`, `benchmarks.csv`, `test_numbering.csv` (old id -> chronological id, run times, hosts, checkpoint locations), `cnn_eryk_experiments.csv`, `cnn_vs_transformer.md` |
| [docs/source/](docs/source/) | supervisor's thesis plan (`plan_pracy_OCT_segmentacja.docx`), `eryk_experiments/` (CNN logs, code, ONNX benchmark) |
| [docs/archive/reports/](docs/archive/reports/) | original two-week progress report |
| [docs/guardrails/SOURCES.md](docs/guardrails/SOURCES.md) | provenance of the tooling guardrails |
| `CHANGELOG.md` | changes per release |

Regenerate the results sheets after editing `docs/EXPERIMENTS.md` or promoting runs:

```bash
python scripts/build_results_csv.py
```

## Thesis

LaTeX sources are in [docs/thesis/](docs/thesis/) (`latexmk -pdf Maksymilian.tex`; build products are ignored).

## License

No license file is present; all rights reserved by the authors unless they add one.
