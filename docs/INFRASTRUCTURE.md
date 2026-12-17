# Infrastruktura obliczeniowa

Stan na 2026-12-17. Żadnych haseł ani tokenów w tym pliku (sekrety wyłącznie w `.env`, patrz `.env.example`).

| host | rola | GPU | system | repozytorium |
|---|---|---|---|---|
| `zueps` | **główny** (trening, ewaluacja, benchmarki) | NVIDIA GeForce RTX 3060, 12288 MiB, sterownik 596.36 | Windows | `E:\python\oct-project` |
| P100 (`192.168.1.131`) | uzupełniający (hybryda, kalibracja, benchmarki pomocnicze) | Tesla P100-PCIE-16GB | Ubuntu, tmux | `/home/bgieta/oct-project` |
| stacja deweloperska | edycja, dokumentacja, testy CPU (bez treningu) | — | Linux | — |

Pochodzenie (maszyna) każdego przebiegu `experiments/test*`: patrz `docs/results/test_numbering.csv` (w trakcie
tworzenia); benchmarki czasu/VRAM: RTX 3060 = główne, P100 i CPU = uzupełniające (`docs/results/benchmarks.csv`, kolumna `role`).

## zueps (RTX 3060)

### Dostęp
* Tailscale: `zueps` → `100.71.184.95`, DNS `zueps.tail221687.ts.net`; konto `zueps\student` (lokalny administrator).
* SSH wyłącznie kluczem: `ssh student@zueps` (hasło nie działa przez SSH). Student należy do grupy Administrators,
  więc `sshd` czyta klucze z `C:\ProgramData\ssh\administrators_authorized_keys`, a nie z profilu użytkownika.
* Zdalna powłoka SSH to `cmd.exe`. Polecenia POSIX: `"C:/Program Files/Git/bin/bash.exe" -c "..."`.
* Inne porty: RDP 3389, SMB 445.
* Zdalny `origin` na zuepsie nie może zawierać tokenu w URL; użyć credential helpera (token, który wyciekł do
  konfiguracji, należy odwołać — zadanie P0-09 w `docs/GAP_ANALYSIS.md`).

### Dyski
* `C:` 476 GB, wolne ok. 25 GB — **za mało**. Pełny `C:` przerwał `torch.save` w dwóch ablacjach RETFound
  (`RuntimeError: ... inline_container.cc:672 unexpected pos`).
* `E:` 466 GB, wolne ok. 434 GB — **tu uruchamiać wszystko**. Katalog roboczy `E:\python\oct-project`, więc
  `outputs/` (przebiegi, checkpointy) ląduje na `E:`.
* Checkpointy: `outputs\runs\<znacznik>_<nazwa>\best_model.pth`, checkpointy przebiegów P100 w
  `outputs\p100_models\` oraz najstarsze przebiegi w `experiments\run_<znacznik>\` (lokalizacje sprawdzane w zadaniu
  P0-02 z `docs/GAP_ANALYSIS.md`). Pliki `*.pth` / `*.pt` nigdy nie trafiają do git (`.gitignore`,
  `promote_run_to_experiment` ich nie kopiuje).
* Wyniki (`metrics.yaml`, logi, mapy uwagi) są commitowane; numeracja `test<N>` wynika z `docs/EXPERIMENTS.md`
  (następny wolny numer wyznacza `octseg.runs.get_next_experiment_name`).

### Oprogramowanie
Python: miniconda (base 3.11.5, środowisko `YOLO`) oraz środowiska anaconda w profilu `ZUEPS`; `.env` na zuepsie
ma `HF_TOKEN` (wagi RETFound). Repozytorium wymaga Pythona 3.13 (`.python-version`) — uruchamiać z jego `venv`.

### Procedura uruchomienia długiego przebiegu
Powłoka SSH to `cmd.exe`, a proces uruchomiony wprost kończy się wraz z sesją SSH, dlatego trening startuje jako
zadanie harmonogramu Windows uruchamiające plik `.bat`:

1. Plik `.bat` w `E:\python\oct-project` (np. `scripts\run.bat <config>`, `scripts\run_retfound_ablation.bat`, albo
   własny wrapper z jednym poleceniem `python -m octseg.<moduł> ... > outputs\<nazwa>.log 2>&1`).
2. Utworzenie i start zadania (zweryfikowane na zuepsie 2026-12-15, oba warianty):
   * bez `/ru` (domyślnie działa jako `student`; tak uruchomiono trening eksperta IRF):
     `schtasks /create /tn oct_<nazwa> /tr "E:\python\oct-project\<plik>.bat" /sc once /st 00:00 /f`;
   * z `/ru SYSTEM` (działa jako `nt authority\system`; `torch.cuda.is_available()` = True z `venv` repozytorium):
     `schtasks /create /tn oct_<nazwa> /tr "E:\python\oct-project\<plik>.bat" /sc once /st 00:00 /ru SYSTEM /rl highest /f`.

   Start: `schtasks /run /tn oct_<nazwa>`. Niezweryfikowane: cache Hugging Face i `HF_TOKEN` pod `SYSTEM` (profil
   użytkownika niewidoczny) — przy `SYSTEM` ustawić `HF_HOME` na `E:` i wczytać `.env`; wariant bez `/ru` tego
   problemu nie ma.
3. Podgląd: `schtasks /query /tn oct_<nazwa> /v /fo list`, `nvidia-smi`, `type outputs\<nazwa>.log` (lub
   `outputs\runs\<katalog>\experiment.log`).
4. Zatrzymanie: `schtasks /end /tn oct_<nazwa>`; sprzątanie: `schtasks /delete /tn oct_<nazwa> /f`.
5. Jeśli `nvidia-smi` zgłasza „GPU is lost”: `scripts\recover_gpu.bat` (administrator) albo restart.
   Po nieoczekiwanym restarcie zuepsa wznowić przerwany trening poleceniem
   `python -m octseg.train_expert --resume outputs\runs\<katalog>` (analogicznie `octseg.train` / `octseg.pipeline`):
   stan z końca ostatniej epoki leży w `last_state.pth`, log jest dopisywany do `experiment.log`; zakończonego przebiegu
   nie da się wznowić.
6. Przed startem: wolne miejsce na `E:` i brak innego procesu na GPU (12 GB VRAM — przebiegi sekwencyjne).
   Benchmarki czasu uruchamiać na bezczynnym GPU.

`scripts\run.bat` / `scripts\run.sh` kończą się `git_update` (commit, `pull --rebase`, push).

Numeracja `testN` jest chronologiczna (od 2026-12-15; `docs/EXPERIMENTS.md` sekcja Numbering,
`docs/results/test_numbering.csv`). Nowe przebiegi uruchamiać dopiero po `git pull` (następny numer: `test30`).
Katalogi `outputs/runs/<ts>_testN` i `outputs/series/` na zuepsie i P100 zachowują stare nazwy; tłumaczenie: kolumna
`host_run_dir` w `test_numbering.csv`. Lokalne `experiments\test19..22` (zueps) i `experiments/test19..24` (P100)
różnią się od repo do czasu `git pull`.

### Znane problemy zueps
* **Niestabilność (2026-12-16..17):** nieoczekiwane restarty i zrywanie połączenia sieciowego (uruchomienie systemu 06:03
  w dniu 2026-12-16 i 08:44 w dniu 2026-12-17); SSH jest osiągalny tylko okresowo, AnyDesk działa. Przyczyna restartów
  nie jest ustalona. Z tego powodu trening jest wznawialny (`--resume`, punkt 5 procedury powyżej).
* **Benchmark CPU modelu RETFound (ViT-L) nie został zmierzony:** przebieg wystartował 08:43:57, a zueps zrestartował się
  08:44:41; ponowna próba (10 przekrojów) ponownie odcięła zueps od sieci i nie dała wyniku. Zapis: *niezmierzone;
  benchmark CPU RETFound zawiesza/restartuje komputer laboratoryjny (podejrzenie wyczerpania pamięci; niezweryfikowane)*.
  Nie uruchamiać go ponownie bez monitorowania pamięci.
* **SwinUNETR 3D:** brak wytrenowanego checkpointu i wag pretrenowanych na zuepsie (`outputs\pretrained` nie istnieje),
  więc benchmark 3D nie został wykonany.
* **Tailscale musi działać bez zalogowanego użytkownika (tryb `unattended`):** przygotowane polecenia:
  `tailscale set --unattended`, `sshd` z typem uruchamiania `Automatic` (`sc config sshd start= auto`) i profil zapory
  `Any` dla reguły SSH. **Zastosowanie niepotwierdzone** — sprawdzić po następnym restarcie (`tailscale status`,
  `Get-Service sshd`).
* **CI:** `.github/workflows/ci.yml` przypina `torch==2.11.0` (najnowszy niepinowany torch zepsuł import MONAI przez
  `torch.jit.interface`).

## P100 (uzupełniający)
* Dostęp: `ssh bgieta@192.168.1.131` (zmienna `P100_HOST`), repozytorium `/home/bgieta/oct-project`.
* Uruchamianie z maszyny deweloperskiej: `scripts/run_remote_p100.sh`, `run_remote_hybrid.sh`,
  `run_remote_calibrate.sh` (`.bat` odpowiedniki): `git pull`, detachowana sesja tmux (`oct_*`), podgląd logu i GPU.
* Lokalnie na P100: `run_p100.sh`, `run_hybrid_p100.sh`, `run_calibrate_p100.sh` (zwalniają VRAM kontenera
  `qwen-inference-p100`, uruchamiają potok, wypychają wyniki przez `git_update.sh`).
* Przebiegi z P100 miały własną, niezależną numerację; mapowanie na numerację chronologiczną: `docs/results/test_numbering.csv`.

