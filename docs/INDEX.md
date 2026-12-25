# Docs index

One line per file: link and when to read it. Unlisted files fail validation.

## Reference

- [METHODS](METHODS.md): methods as implemented in `octseg/` (Polish).
- [EXPERIMENTS](EXPERIMENTS.md): run history, numbering, promotion.
- [ROADMAP](ROADMAP.md): status, next runs, targets.
- [GAP_ANALYSIS](GAP_ANALYSIS.md): what the thesis still lacks against the supervisor plan (Polish).
- [INFRASTRUCTURE](INFRASTRUCTURE.md): hosts, access, long runs (Polish).
- [CNN vs Transformer](results/cnn_vs_transformer.md): comparison with the CNN baseline numbers.
- [Thesis outline](thesis/plan_projektu.md): target table of contents.
- [Guardrail sources](guardrails/SOURCES.md): provenance of tooling rules.

## Decisions

- [ADR overview](decisions/README.md): binary SRF/PED experts plan (Polish).
- [0001](decisions/0001-cel-eksperci-binarni.md): Cel — wkład badawczy: ekspert binarny kontra model wieloklasowy.
- [0002](decisions/0002-priorytet-luki-planu.md): Priorytet — najpierw luki planu, potem eksperci SRF/PED.
- [0003](decisions/0003-przebiegi-referencyjne.md): Przebiegi referencyjne — ponowna ewaluacja test26/test28 na RTX 3060.
- [0004](decisions/0004-baza-test24.md): Baza dla nowych ekspertów — test24 (SAM-AdamW).
- [0005](decisions/0005-konfiguracja-ekspertow.md): Konfiguracja ekspertów — mit-b0, 2.5D, Dice+BCE dla SRF/PED.
- [0006](decisions/0006-scalanie-argmax-kalibracja.md): Scalanie — argmax z jedną parą kalibracyjną na eksperta.
- [0007](decisions/0007-statystyka-kryterium-sukcesu.md): Statystyka — Dice per pacjent, bootstrap sparowany, kryterium z góry.
- [0008](decisions/0008-grupa-kontrolna.md): Grupa kontrolna — domyślnie brak; warunkowo wieloklasowy mit-b2.
- [0009](decisions/0009-wznawialny-trening.md): Odporność — wznawialny trening (`last_state.pth`, `--resume`).
- [0010](decisions/0010-dokumentacja-decyzji.md): Dokumentacja — ADR-y w `docs/decisions/` i sekcja w roadmapie.

## Knowledge

- [Pitfalls](knowledge/pitfalls.md): before touching experiment docs, configs or numbers.

## Incidents

- [zueps disk full](incidents/2026-10-15-zueps-disk-full.md): checkpoint save errors.
- [zueps GPU BSOD](incidents/2026-12-17-zueps-gpu-bsod.md): unexpected reboots during runs.
- [zueps offline after reboot](incidents/2026-12-17-zueps-offline-after-reboot.md): host unreachable.

## Projects

- [Thesis completion](projects/thesis-completion.md): deadline work.
- [Thesis worksheet](projects/thesis-worksheet.md): corrections, missing text and messages to send (Polish).

## Templates

- [Incident](templates/incident.md): after something broke.
- [Project](templates/project.md): before multi-step work.
- [Service](templates/service.md): a running service.
- [Server](templates/server.md): a machine.
