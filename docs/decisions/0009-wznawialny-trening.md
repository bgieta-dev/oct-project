# ADR 0009: Odporność — wznawialny trening (`last_state.pth`, `--resume`)

Data: 2026-12-17

## Kontekst

Maszyna zueps restartuje się niespodziewanie, co przerywa długie treningi.

## Decyzja

Trening jest wznawialny: stan zapisywany w `last_state.pth`, wznowienie flagą `--resume`. Funkcja jest zaimplementowana (`octseg/resume.py`; `--resume` w `octseg/train.py`, `train3d.py`, `train_expert.py` i `pipeline.py`).

## Konsekwencje

- Restart maszyny nie niszczy przebiegu.
- Dodatkowy zapis stanu na dysk w trakcie treningu.

## Alternatywy odrzucone

- Trening od zera po każdym restarcie: marnuje ograniczony budżet GPU.
