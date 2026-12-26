# AGENTS.md

**Read [docs/INDEX.md](docs/INDEX.md) before changing anything.**

## Purpose
OCT retinal fluid segmentation (IRF / SRF / PED) on the RETOUCH dataset: SegFormer (MiT) 2.5D baseline, plus a pure-transformer RETFound-OCT + LoRA model (`ARCH: retfound`) and a native 3D SwinUNETR (`ARCH: swin_unetr_3d`). Part of an engineering thesis at Poznan University of Technology (this repo = Maksymilian's transformer part). Details: `README.md` (docs map), `docs/METHODS.md` (Polish), `docs/EXPERIMENTS.md`, `docs/ROADMAP.md`, `docs/GAP_ANALYSIS.md` (what is missing for the thesis), `docs/INFRASTRUCTURE.md` (hosts: zueps primary, P100 supplementary).

## Layout
- `octseg/` importable package; run modules via `python -m octseg.<module>` (config, dataset, splits, losses, metrics, postprocess, model, train, train_expert, evaluate, evaluate_hybrid, hybrid_inference, sweep_hybrid, benchmark, volume_data, train3d, evaluate3d, attention_visualizer, pipeline, run_series, viz, runs, calibrate_postprocess, optim, pipeline_hybrid, resume, evaluate_experts, evaluate_patients, expert_fusion, patient_stats).
- `configs/` `base.yaml`, `irf_expert.yaml`, `hybrid.yaml`, `swin_unetr_3d.yaml`, `retfound_lora.yaml`, `retfound_lora_nodetail.yaml`, `retfound_frozen.yaml`, `calibrated_hybrid.yaml`, `foundation_hybrid.yaml`, `mit_b3_sam.yaml`, `sam_adamw.yaml`, `test25.yaml`, `base_2d.yaml`, `ped_expert.yaml`, `srf_expert.yaml`, `three_experts.yaml`. Every CLI accepts `--config <yaml>`.
- `splits/` frozen patient train/val/test lists (seed 42); list a split's files with `octseg.splits.split_files(cfg, split)`.
- `tests/` pytest, synthetic data, CPU.
- `scripts/` `run.sh` / `run.bat` (pipeline with `--promote`), `run_retfound_ablation.sh` / `.bat` (three RETFound configs via `run_series`), `git_update.sh` / `.bat` and `recover_gpu.ps1` / `.bat` (wrappers of the root scripts), `run_hybrid_p100`, `run_remote_hybrid`, `run_remote_calibrate`, `run_remote_p100`, `run_p100`, `run_calibrate_p100` (`.sh` / `.bat`, wrappers of the root runners) and `build_results_csv.py`.
- Root: `git_update.sh` / `.bat` (add, commit, `pull --rebase`, push), `recover_gpu.ps1` / `.bat` (Windows, admin: recover an NVIDIA GPU after `nvidia-smi` "GPU is lost").
- `docs/` METHODS, EXPERIMENTS, ROADMAP, GAP_ANALYSIS, INFRASTRUCTURE, `results/` (CSV sheets, regenerate with `python scripts/build_results_csv.py`), `source/` (supervisor's plan), `archive/reports/` (student report), `guardrails/SOURCES.md`, `thesis/` (LaTeX).
- `experiments/` frozen history — do not edit. Tracked: `test19`..`test34` (ids follow the run start date, host-independent; the former per-host ids are mapped in `docs/results/test_numbering.csv`), `benchmarks/`, `reproduction_rtx3060/`, `legacy_root/`; `test2`..`test18` were removed from the working tree in commit `0851b69` and live in commit `4657305`. Index of all runs: `docs/EXPERIMENTS.md`.
- Gitignored: `outputs/` (runs, checkpoints), `data_folder/` (dataset), `analysis/` (unrelated code from another project).
- `.omp/agents/` domain-specific ML and thesis specialists (generic roles route to global OMP / ECC archetypes).

## Setup / run
All commands from repo root.
```bash
python3.13 -m venv venv && source venv/bin/activate
pip install torch==2.11.0   # platform-specific build
pip install -r requirements.txt -r requirements-dev.txt
python -m octseg.pipeline --name my-run [--epochs N]   # train + eval + attention + snapshot
python -m octseg.pipeline --promote                   # same, named testN (next free) and copied to experiments/
python -m octseg.train --name train-only
python -m octseg.evaluate --model outputs/runs/<run>/best_model.pth
python -m octseg.sweep_hybrid --base-weights <base> --expert-weights <expert>   # hybrid variant selection on val
python -m octseg.benchmark --config configs/base.yaml --model <ckpt> --device cpu
python -m octseg.run_series --configs a.yaml b.yaml   # consecutive testN experiments
pytest
```
Data: `data_folder/cropped_images/` + `data_folder/cropped_masks/`, names `{device}_{patient_id}_{slice_id}.tiff`; masks 0=bg, 1=IRF, 2=SRF, 3=PED. Override with `OCT_DATA_DIR`. `.env.example`: optional `DISCORD_WEBHOOK_URL`; `HF_TOKEN` needed to download the gated RETFound weights (`YukunZhou/RETFound_mae_natureOCT`) for training `configs/retfound*.yaml` (evaluation does not need it). SwinUNETR pretrained weights: `outputs/pretrained/model_swinvit.pt` (`SWIN_PRETRAINED`).

## Conventions / invariants
- Do not regenerate splits (`python -m octseg.splits`) except deliberately; they are frozen on disk.
- Never commit `*.pth` checkpoints.
- Missing/mismatching checkpoint must raise an error, not evaluate an untrained model.
- Run dirs: `outputs/runs/<timestamp>_<name>/` (config.yaml, git.txt, src/, metrics.yaml, predictions.png, logs, checkpoint); sweeps `outputs/hybrid_sweep/`, benchmarks `outputs/benchmark/`, series logs `outputs/series/`.
- Experiment numbering: `runs.get_next_experiment_name()` = `test<N+1>`, N = max `testN` over `| testN` rows in the `docs/EXPERIMENTS.md` index and `experiments/testN*` dirs. Never add planned runs as `| testN` index rows. `promote_run_to_experiment` never copies `*.pth` / `*.pt`. Ids are chronological: `git pull` before starting a run on any host, so the numbering continues after the highest id in the repo (host run dirs `outputs/runs/<timestamp>_testN` keep the id they had when created).
- Model code paths dispatch on `cfg.ARCH` (`segformer` | `retfound` | `swin_unetr_3d`), never on `MODEL_NAME`. Expert, hybrid, sweep and attention maps are SegFormer-only and raise otherwise.
- Ruff excludes `experiments`, `docs/thesis`, `docs/source`, `analysis`, `venv` (see `pyproject.toml`); pytest `testpaths = ["tests"]`.
- Reported results come from the old `experiments/test*/` snapshots on the lab machine (test2..test19), not this refactored package.
- Docs: `CHANGELOG.md` at repo root; no planning/notes files outside `docs/`. New lasting knowledge → `docs/knowledge/` (one topic per file), incidents → `docs/incidents/`, projects → `docs/projects/`, old material → `docs/archive/`; link every new file in `docs/INDEX.md` (English; existing Polish docs stay Polish).
- Research tasks: MUST use project-local ARS skills (`skill://deep-research`, `skill://academic-paper`, `skill://academic-paper-reviewer`, `skill://sr-screener`, `skill://academic-pipeline`) per `.omp/rules/academic-research-skills.md`. ARS is the git submodule `.omp/academic-research-skills` (fresh checkout: `git submodule update --init .omp/academic-research-skills`), skills symlinked in `.omp/skills/`.

## Guardrails
- Tooling: Python 3.13 (`.python-version`). `uv` preferred: `uv venv --python 3.13 venv && uv pip install -r requirements.txt -r requirements-dev.txt`.
- Quality gate: `ruff check .` (blocking set in `pyproject.toml` is clean 0 errors). Touched files must also be clean under strict set.
- Local pre-commit: `uv tool run pre-commit run --all-files`.
- Verification: Deterministic playbook at `.omp/skills/verify/SKILL.md` (`skill://verify`).
- Invariants: Never commit `*.pth`/`*.pt` checkpoints; never commit `.env` with real credentials; unit tests run CPU-only on synthetic data; external calls require explicit timeouts.
- Rules reference: `.omp/rules/engineering-guardrails.md`.

## Agent Roles & Delegation
### OMP Orchestrator Invariant & Delegation (MANDATORY)
1. **Primary Agent Is Orchestrator ONLY**: Primary agent MUST NEVER perform direct code implementations, multi-line edits, or heavy manual execution tasks directly in parent context. Its sole job is to plan, decompose, spawn specialist subagents via `task`, review diffs, coordinate execution, and run smoke verification.
2. **Subagent Effort Levels**: Default `medium` (`effort: "med"` / model `:medium`); simple mechanical tasks `low` (`effort: "lo"` / model `:low`); complex algorithms/proofs/audits `high` (`effort: "hi"` / model `:high`).
3. **Zero Unilateral Decisions & Mandatory Pre-Ask Research**:
   - Never perform out-of-scope actions, irreversible mutations, or major architectural decisions without explicit user approval via `ask`.
   - Before asking the user via `ask`, MUST search the internet/docs (`web_search`, `agent-reach`, `context7`) to benchmark industry best practices and present evidence-backed tradeoffs.
4. **Search Before Creation**:
   - Always search existing in-system and global agents in `~/.omp/agent/agents/` first.
   - Creating disposable or single-use agent templates in `.omp/agents/` is strictly FORBIDDEN.

Standard engineering roles route to **Global OMP / ECC Archetypes**:
- **QA & Testing**: `tdd-guide`, standard `pytest` suite.
- **Code Health & Dead Code**: `skill://remove-deadcode`, `skill://refactor`, `refactor-cleaner`.
- **Security**: `security-reviewer`.
- **Documentation**: `docs-curator`.
- **Surgical Edits (1-2 files)**: `cavecrew-builder`.
- **Symbols & Code Location**: `cavecrew-investigator`.
- **PyTorch & ML Diagnostics**: `pytorch-build-resolver`, `mle-reviewer`.

### Local Project Agents (.omp/agents/)
Domain-specific ML, thesis, and computer vision specialists:
- `ml-training-engineer`: PyTorch model training and optimization pipelines.
- `segmentation-eval-specialist`: RETOUCH dataset fluid segmentation metrics (IRF/SRF/PED Dice, IoU).
- `interpretability-and-viz-specialist`: Attention maps and visual interpretability for transformer backbones.
- `thesis-and-docs-specialist`: Academic thesis LaTeX drafting and experimental report sync.
- `ml-strategy-architect`: ML experimentation strategy and architecture decisions.
- `ml-research-scout`: Literature review and model benchmark scouting.

Generic duplicate roles (`qa-test-engineer`, `codebase-cleaner`, `tech-lead-architect`) have been retired to `.archive/`.
