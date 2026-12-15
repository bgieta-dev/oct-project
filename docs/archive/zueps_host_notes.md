# Host `zueps` — lab PC do treningu (RTX 3060)

Stan na 2026-12-15.

## Połączenie
- Tailscale: `zueps` → `100.71.184.95`, DNS `zueps.tail221687.ts.net`
- Windows, konto `zueps\student` (lokalny admin)
- **SSH działa bez hasła**: `ssh student@zueps` (OpenSSH Server + mój klucz
  `~/.ssh/id_ed25519` w `C:\ProgramData\ssh\administrators_authorized_keys`,
  bo Student jest w grupie Administrators — klucz w profilu `C:\Users\student\.ssh\authorized_keys`
  jest ignorowany przez sshd, zostawiony jako kopia)
- Inne otwarte porty: RDP 3389, SMB 445 (WMI/psexec przez SMB blokowane dla zdalnego tokenu)
- Zdalna powłoka przez SSH to `cmd.exe`; do poleceń typu POSIX używać
  `"C:/Program Files/Git/bin/bash.exe"` (Git for Windows zainstalowany)

## Sprzęt
- NVIDIA GeForce RTX 3060, 12288 MiB VRAM, driver 596.36
- Dyski: C: 476 GB (wolne ~25,5 GB — **mało**), E: 466 GB (wolne ~434 GB — używać na runy)
- GPU zwykle bezczynne (0% util)

## Projekt
- Repo: `E:\python\oct-project` (przeniesione z `C:\Users\Student\Documents\python\oct-project`)
- Python: miniconda base 3.11.5 + env `YOLO`; w profilu ZUEPS anaconda (OCTDL, OCT_Seg, itd.)
- `.env` na zuepsie ma `HF_TOKEN` (dostęp do gated RETFound weights)
- Remote: `origin` github.com/bgieta-dev/oct-project

## Historia spotkania (2026-12-15)
- Kłopot z logowaniem: hasło `student` **nie** działa na SSH — logowanie tylko kluczem.
  (Podobnie hasło `student` działało do SMB, więc może różnić się per serwis.)
- Lokalne runy test20–22 (retfound LoRA series) **nie były w git**:
  - test20 `configs/retfound_lora.yaml` — OK: mIoU 0.6744, mDice 0.7936, IRF 0.677, SRF 0.760, PED 0.754
  - test21 `retfound_lora_nodetail`, test22 `retfound_frozen` — **FAILED**: `torch.save` crash
    (`RuntimeError: [enforce fail at inline_container.cc:672] unexpected pos …`)
    → przyczyna: pełny dysk C: w trakcie zapisu checkpointu
- Rebase na origin/main (23 nowych commitów z tych samych runów) — konflikt AA na
  `experiments/test20..22`, rozstrzygnięty `--theirs` (kopia zdalna jako kanoniczna).
  Rebase dokończony na zuepsie (`GIT_EDITOR=true git rebase --continue`, bez edytora)
  i wypchnięty: `c196a76` na origin/main.
- Uwaga: URL `origin` na zuepsie zawiera PAT GitHub w plaintext — przenieść do credential helpera / odwołać token.

## Przed treningiem
- Uruchamiać runy z `E:\python\oct-project` — wtedy `outputs/` ląduje na E:, nie na C:
- Checkpointy (`*.pth`) nie mają być commitowane; wyniki (metrics/logs/att maps) — tak
- Po nowym runie: upewnić się, że numeracja `test<N>` idzie dalej z `docs/EXPERIMENTS.md`
