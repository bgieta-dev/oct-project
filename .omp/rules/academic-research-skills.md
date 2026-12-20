---
description: "MANDATORY for ALL research tasks in oct-project: use project-local Academic Research Skills (ARS) — deep-research, academic-paper, academic-paper-reviewer, academic-pipeline, sr-screener — for any research, literature/systematic review, thesis/paper writing or editing, peer review, citations/references, academic fact-check, or research-methodology scouting"
---

# Academic Research Skills (project-local, MANDATORY)

ARS lives in `.omp/academic-research-skills` as a git submodule (init in a fresh checkout: `git submodule update --init .omp/academic-research-skills`). The 5 skill dirs are symlinked under `.omp/skills/`.

For any research task in this repo, load the matching ARS skill before acting. Never freestyle research when an ARS mode fits. Coding, ops, and experiment-debugging tasks are not research tasks.

- `deep-research` — literature review, systematic review, meta-analysis/PRISMA, evidence synthesis, fact-check, state-of-the-art or methodology scouting, research question and method design.
- `academic-paper` — thesis/paper writing, editing, outlining, abstract, revision, response to reviewers/rebuttal, citation/reference check, format conversion (LaTeX/DOCX/PDF), AI disclosure.
- `academic-paper-reviewer` — peer review, referee report, manuscript critique, simulated review panel, re-review, reviewer calibration.
- `sr-screener` — title/abstract and full-text screening against eligibility criteria, PRISMA counts, pilot/audit/adjudication.
- `academic-pipeline` — end-to-end research → paper → review → revise → finalize; any multi-stage academic project.

Invoke with `skill://<name>` or read `.omp/skills/<name>/SKILL.md`. ARS scripts assume the ARS repo as cwd; run them from `.omp/academic-research-skills` (or pass absolute paths): `cd .omp/academic-research-skills && python3 scripts/...`.

Project context: thesis in `docs/thesis/Maksymilian.tex` with bibliography `docs/thesis/bibliografia.bib`; methods/experiments in `docs/`. Preserve existing repo facts and nomenclature; explicit user instructions and repo rules override ARS defaults.
