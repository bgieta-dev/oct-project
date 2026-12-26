# Docs index

One line per file: link and when to read it. Unlisted files fail validation.

## Reference

- [METHODS](METHODS.md): methods as implemented in `octseg/` (Polish).
- [EXPERIMENTS](EXPERIMENTS.md): run history, numbering, promotion.
- [ROADMAP](ROADMAP.md): status, next runs, targets.
- [GAP_ANALYSIS](GAP_ANALYSIS.md): what the thesis still lacks against the supervisor plan (Polish).
- [INFRASTRUCTURE](INFRASTRUCTURE.md): hosts, access, long runs (Polish).
- [CNN vs Transformer](results/cnn_vs_transformer.md): comparison with the CNN baseline numbers.
- [Scanner comparison, test](results/scanner_comparison_test.md): Dice per patient and per scanner, calibrated test26 vs test24; read with the "Scanner comparison" section of EXPERIMENTS.
- [Scanner comparison, validation](results/scanner_comparison_val.md): the same on validation patients; optimistic, the hybrid was selected on them.
- [2D vs 2.5D ablation, test](results/ablation_2d_test.md): Dice per patient and per scanner, test33 (2D) vs test20 (2.5D); read with the "test33" section of EXPERIMENTS.
- [Three experts, test](results/three_experts_test.md): Dice per patient and per scanner, three fusion modes of test34 vs test20; read with the "test34" section of EXPERIMENTS.
- [Three experts, validation](results/three_experts_val.md): the same on validation patients; optimistic, checkpoints and calibration were chosen on them.
- [Thesis outline](thesis/plan_projektu.md): target table of contents.
- [Guardrail sources](guardrails/SOURCES.md): provenance of tooling rules.

## Decisions

- [ADR overview](decisions/README.md): binary experts, 2D ablation and scanner comparison plan; which ADR replaces which (Polish).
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
- [0011](decisions/0011-trzej-eksperci-bez-bazy.md): Eksperyment główny — trzej osobni eksperci bez bazy.
- [0012](decisions/0012-scalanie-kalibracja-platta.md): Scalanie ekspertów — kalibracja Platta i najwyższa pewność.
- [0013](decisions/0013-trening-trzech-ekspertow.md): Eksperci — IRF z test26 bez zmian, nowe SRF i PED.
- [0014](decisions/0014-jeden-dice-na-pacjenta.md): Kryterium sukcesu — jeden Dice płynu na pacjenta.
- [0015](decisions/0015-ablacja-2d-powtorzony-przekroj.md): 2D kontra 2.5D — ten sam przekrój powtórzony trzy razy.
- [0016](decisions/0016-porownanie-skanerow.md): Porównanie skanerów — skalibrowany test26 kontra test24.
- [0017](decisions/0017-bez-kontroli-pojemnosci.md): Bez przebiegu kontrolnego pojemności.
- [0018](decisions/0018-kolejnosc-i-koniec-eksperymentow.md): Kolejność eksperymentów i data końcowa.

## Knowledge

- [Pitfalls](knowledge/pitfalls.md): before touching experiment docs, configs or numbers.
- [Dataset limits](knowledge/dataset-limits.md): before interpreting per-class or per-scanner scores.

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
