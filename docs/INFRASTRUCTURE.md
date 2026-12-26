# Infrastruktura obliczeniowa

Stan na 2026-12-26. Żadnych haseł ani tokenów w tym pliku (sekrety wyłącznie w `.env`, patrz `.env.example`).

| host | rola | GPU | system | repozytorium |
|---|---|---|---|---|
| `zueps` | **główny** (trening, ewaluacja, benchmarki) | NVIDIA GeForce RTX 3060, 12288 MiB, sterownik 610.88 (32.0.16.1088) | Windows | `E:\python\oct-project` |
| P100 (`192.168.1.131`) | uzupełniający (hybryda, kalibracja, benchmarki pomocnicze) | Tesla P100-PCIE-16GB | Ubuntu, tmux | `/home/bgieta/oct-project` |
| stacja deweloperska | edycja, dokumentacja, testy CPU (bez treningu) | — | Linux | — |

Pochodzenie (maszyna) każdego przebiegu `experiments/test*`: patrz `docs/results/test_numbering.csv`; benchmarki czasu/VRAM: RTX 3060 = główne, P100 i CPU = uzupełniające (`docs/results/benchmarks.csv`, kolumna `role`).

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
* Kopia poza labem (2026-12-26): stacja deweloperska, `outputs/checkpoint_backup/` (test19 baza, test20, test21, ekspert
  test29, test30, test31, test32 — `SHA256SUMS` zgodne z zueps; od 2026-12-26 także `test33_2d`, `test34_srf_expert`
  i `test34_ped_expert`, sumy w tym samym pliku). Checkpointy P100, w tym ekspert IRF użyty w test34, mają oryginały na
  hoście P100.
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
2. Utworzenie zadania, zawsze z `/ru SYSTEM` (`torch.cuda.is_available()` = True z `venv` repozytorium):
   `schtasks /create /tn oct_<nazwa> /tr "E:\python\oct-project\<plik>.bat" /sc once /st 00:00 /ru SYSTEM /rl highest /f`.
   Start: `schtasks /run /tn oct_<nazwa>`.
   * Bez `/ru SYSTEM` zadanie działa jako `student` i nie startuje, gdy nikt nie jest zalogowany.
   * `/st` musi być godziną, która już minęła (np. `00:00`). Zadanie `/sc once` z przyszłą godziną uruchomi się o niej
     ponownie, nawet po ręcznym `/run`; tak powstał niezamierzony drugi przebieg SwinUNETR (2026-12-20, `test32`).
     Alternatywa: usunąć zadanie zaraz po starcie przebiegu.
   * Niezweryfikowane: cache Hugging Face i `HF_TOKEN` pod `SYSTEM` (profil użytkownika niewidoczny) — ustawić `HF_HOME`
     na `E:` i wczytać `.env`.
3. Podgląd: `schtasks /query /tn oct_<nazwa> /v /fo list`, `nvidia-smi`, `type outputs\<nazwa>.log` (lub
   `outputs\runs\<katalog>\experiment.log`).
4. Zatrzymanie: `schtasks /end /tn oct_<nazwa>`; sprzątanie: `schtasks /delete /tn oct_<nazwa> /f`. Stare zadania `oct*`
   usunięto; zostały tylko `octgpulimits` i `octrecover`.
5. Jeśli `nvidia-smi` zgłasza „GPU is lost”: `schtasks /run /tn octrecover` (uruchamia `recover_gpu.ps1`),
   `scripts\recover_gpu.bat` (administrator) albo restart. Odzyskanie GPU przywraca limit mocy 170 W, więc potem trzeba
   ponownie uruchomić `outputs\gpu_limits.bat` i sprawdzić w `nvidia-smi`, że limit wynosi 140 W.
   Po nieoczekiwanym restarcie zuepsa wznowić przerwany trening poleceniem
   `python -m octseg.train_expert --resume outputs\runs\<katalog>` (analogicznie `octseg.train` / `octseg.pipeline`):
   stan z końca ostatniej epoki leży w `last_state.pth`, log jest dopisywany do `experiment.log`; zakończonego przebiegu
   nie da się wznowić.
6. Przed startem: wolne miejsce na `E:` i brak innego procesu na GPU (12 GB VRAM — przebiegi sekwencyjne).
   Benchmarki czasu uruchamiać na bezczynnym GPU.

`scripts\run.bat` / `scripts\run.sh` kończą się `git_update` (commit, `pull --rebase`, push).

Numeracja `testN` jest chronologiczna (od 2026-12-15; `docs/EXPERIMENTS.md` sekcja Numbering,
`docs/results/test_numbering.csv`). Nowe przebiegi uruchamiać dopiero po `git pull` (następny numer: `test35`).
Katalogi `outputs/runs/<ts>_testN` i `outputs/series/` na zuepsie i P100 zachowują stare nazwy; tłumaczenie: kolumna
`host_run_dir` w `test_numbering.csv`. Lokalne `experiments\test19..22` (zueps) i `experiments/test19..24` (P100)
różnią się od repo do czasu `git pull`.

### Znane problemy zueps
* **Restarty (2026-12-17): BSOD `0x116` VIDEO_TDR_FAILURE, sterownik `nvlddmkm.sys`** (zdarzenia Kernel-Power 41 o 08:44
  i 09:28, zrzuty w `C:\Windows\Minidump`; sterownik GPU 32.0.16.1088 = 610.88). Restart 2026-12-16 06:03 był
  zainicjowany przez system/użytkownika (zdarzenie 1074). Przyczyna sprzętowa lub sterownika niezweryfikowana. Z tego
  powodu trening jest wznawialny (`--resume`, punkt 5 procedury powyżej).
  Zastosowane łagodzenie (2026-12-17, skuteczność nieudowodniona): limit mocy GPU 140 W oraz blokada zegara 210-1700 MHz
  (zadanie `octgpulimits` przy starcie systemu jako SYSTEM, `outputs\gpu_limits.bat`), `TdrDelay`/`TdrDdiDelay` = 60 s.
* **Łagodzenie nie zatrzymało awarii GPU.** Kolejny bugcheck (zdarzenie 1001) 2026-12-19 o 00:25, zdarzenie 153 `nvlddmkm`
  2026-12-24 o 14:38, a 2026-12-25 `nvidia-smi` zgłosił „GPU is lost” bez restartu komputera (system działa od 2026-12-19
  00:24:34). GPU odzyskano zadaniem `octrecover`, po czym przywrócono limit 140 W (punkt 5 procedury). Przyczyna nadal
  nieznana. Do sprawdzenia: sterownik 596.36 (używany przy testach 19-24) i zasilacz.
* **Benchmark CPU modelu RETFound (ViT-L) nie został zmierzony:** przebieg wystartował 08:43:57, a zueps zrestartował się
  08:44:41 z BSOD sterownika GPU (zdarzenie powyżej). Ponowna próba także zakończyła się utratą sieci. Próby zbiegły się
  z awariami GPU, ale związku przyczynowego nie ustalono.
* **Zueps znikał z sieci po każdym restarcie aż do zalogowania użytkownika.** Przyczyna: `ForceDaemon` w preferencjach
  Tailscale nie był ustawiony (tryb `unattended` wyłączony); usługa była `Automatic`, ale bez sesji użytkownika nie
  łączyła się. Naprawa 2026-12-17: `tailscale set --unattended` (`tailscale debug prefs` pokazuje `"ForceDaemon": true`),
  `sshd` i `Tailscale` na `Automatic` z restartem po awarii (5 s), reguła zapory `sshd` na profil `Any`, usługa `gupdate`
  wyłączona (timeout 30 s przy starcie). **Test po restarcie bez logowania nie został jeszcze wykonany.**
* **CI:** `.github/workflows/ci.yml` przypina `torch==2.11.0` (najnowszy niepinowany torch zepsuł import MONAI przez
  `torch.jit.interface`).

## P100 (uzupełniający)
* Dostęp: `ssh bgieta@192.168.1.131` (zmienna `P100_HOST`), repozytorium `/home/bgieta/oct-project`.
* Uruchamianie z maszyny deweloperskiej: `scripts/run_remote_p100.sh`, `run_remote_hybrid.sh`,
  `run_remote_calibrate.sh` (`.bat` odpowiedniki): `git pull`, detachowana sesja tmux (`oct_*`), podgląd logu i GPU.
* Lokalnie na P100: `run_p100.sh`, `run_hybrid_p100.sh`, `run_calibrate_p100.sh` (zwalniają VRAM kontenera
  `qwen-inference-p100`, uruchamiają potok, wypychają wyniki przez `git_update.sh`).
* Przebiegi z P100 miały własną, niezależną numerację; mapowanie na numerację chronologiczną: `docs/results/test_numbering.csv`.

