# Analiza luk: co jeszcze trzeba przygotować (praca inżynierska, Student 2 — transformery)

Stan na 2026-12-15, HEAD `c3e351b`. Autor: ThesisGapAnalyst. Analiza tylko do odczytu: zmieniono wyłącznie ten plik
i wpis w `CHANGELOG.md` (`docs/thesis/`, `experiments/`, `octseg/` nie były edytowane).

Numery linii i cytowane dokumenty (`ROADMAP.md`, `EXPERIMENTS.md`, `README.md`, `AGENTS.md`, `METHODS.md`) dotyczą stanu z HEAD `c3e351b`,
sprzed porządkowania dokumentacji (zob. `CHANGELOG.md` [Unreleased]); usunięte pliki odczytać przez `git show c3e351b:<ścieżka>`.
Pozycje o naprawie indeksu/ROADMAP (I-02, I-26, P0-03) są częściowo zrealizowane: `ROADMAP.md` przepisany, w `EXPERIMENTS.md` dodana
uwaga o kolizji test19–22 (wiersze historii bez zmian); numeracja i CSV nadal wymagają decyzji (I-01).

Oznaczenia w całym dokumencie:

* **[Z]** — zweryfikowane w repo (plik:linia, komenda git/pdf, obliczenie z `docs/results/*.csv`).
* **[W]** — wniosek / inferencja, nie fakt ze źródła.
* **[N]** — nieznane, w repo brak źródła.
* Statusy: **ZROBIONE**, **CZĘŚCIOWO**, **BRAK**, **ODSTĘPSTWO** (świadome odejście od planu), **NIEZNANE**.

Skróty źródeł: **PLAN** = `docs/source/plan_pracy_OCT_segmentacja.docx` (dr inż. Agnieszka Stankiewicz); **PODS** =
`docs/archive/reports/PODSUMOWANIE_PRAC_PO_2_TYGODNIACH_TESTOW.pdf`; **TEX** = `docs/thesis/Maksymilian.tex` (numery linii);
**CSV** = `docs/results/all_experiments.csv` / `benchmarks.csv`; **EXP** = `docs/EXPERIMENTS.md`.

---

## 0. Wniosek w skrócie

Pipeline SegFormer i seria eksperymentów są dojrzałe, ale **praca jako całość nie realizuje planu promotora**. Plan wymaga
dla Studenta 2 m.in. trzech architektur transformerowych (SegFormer-B2, B3, SwinUNETR), kompletnej tabeli CNN vs Transformer
(DSC per klasa, HD95, ASD, parametry, czas GPU/CPU), testu cross-device Spectralis→Cirrus, analizy attention maps vs feature
maps CNN, pracy ≥ 50 stron i prezentacji 15–20 slajdów. Dziesięć najważniejszych luk (wg wagi):

1. **SwinUNETR: zero przebiegów.** Kod, config i testy są gotowe (`configs/swin_unetr_3d.yaml`), ale `docs/METHODS.md` §8
   mówi wprost „Model nie był jeszcze trenowany na danych RETOUCH”. Praca jest w tym miejscu sprzeczna sama ze sobą:
   zakres (TEX:118) obejmuje SwinUNETR, §4.3.2 (TEX:267) uznaje go za „poza ramy”, a §7.1 (TEX:594) twierdzi „wstępną walidację”.
2. **Tabela porównawcza niekompletna i niewspółmierna.** Brak per klasa / HD95 / ASD / czasu dla nnUNet i U-Net, brak HD95/ASD/czasu
   dla B3, brak SwinUNETR. Liczby CNN nie mają proweniencji w repo. Raportowane mIoU/mDice to średnie z **4 klas z tłem**, a równanie
   w pracy (TEX:330) deklaruje C=3 — definicja metryk po stronie CNN jest nieznana.
3. **Długość i brakujące części pracy:** 37 stron PDF (treść ≈ 30) wobec minimum 50; brak analizy błędów (failure cases), sekcji
   „kiedy transformer wygrywa/przegrywa z CNN”, opisu środowiska, ograniczeń, przeglądu literatury, załączników, streszczenia.
   Prezentacja (15–20 slajdów) nie istnieje.
4. **Test cross-device Spectralis→Cirrus: brak** (i wymaga zmiany kodu — `SPLIT_DIR` jest zakodowany na stałe).
5. **Integralność dowodów:** `experiments/test19–22` zostały nadpisane/zmieszane przez commit `c196a76`; EXP/README/AGENTS opisują stare
   przebiegi; wynik nagłówkowy test22-calibrated (mIoU 0,7239) nie ma żadnego artefaktu; Tab. 5.1 miesza post-processing,
   sprzęt i rozmiar batcha.
6. **Benchmarki:** główną platformą ma być RTX 3060 — brak jakiegokolwiek pomiaru; czasy „hybrydy” w Tab. 5.3 są sumami, nie pomiarami;
   liczby CPU są w pracy niespójne (8,11 s vs 1,07 s).
7. **Rygor statystyczny:** jedno ziarno, zbiór testowy = 7 pacjentów (3 Cirrus / 2 Topcon / 2 Spectralis), brak przedziałów ufności;
   różnica między dwoma przebiegami „test19” (+0,0096 mIoU, częściowo z innego post-processingu) jest większa niż raportowane „zyski” SAM/ASAM (względem nowego test19
   SAM −0,0090, ASAM −0,0120).
8. **Wnioski rozdz. 7 niepoparte lub sprzeczne z danymi:** 2.5D (brak ablacji; „Single-slice Baseline (Test 9)” ma `USE_25D = True`),
   B3 „przeucza się” (najlepszy B3 ≈ B2), RETFound „wymaga dłuższego treningu” (jest przebieg 80 epok: gorszy), „najwyższa jakość
   w projekcie” (Test 11-gold wyższy w tej samej tabeli).
9. **Attention maps:** jakościowo, 3 przekroje, jeden model (test18), tylko SegFormer; brak miary ilościowej i porównania z feature
   maps CNN (wymaganie Etapu IV).
10. **Infrastruktura z planu:** brak W&B/TensorBoard, brak konwersji .mhd→NIfTI i formatu nnUNet w repo, AROI nigdy nieużyte, struktura
    repo inna niż §8 planu. **Termin oddania/obrony: NIEZNANY** (patrz 1.3).

Skala: z 56 pozycji macierzy (§2.1–2.7) — 10 ZROBIONE, 20 CZĘŚCIOWO, 3 ODSTĘPSTWO, 14 BRAK, 8 NIEZNANE, 1 NIE SPEŁNIONE.

Co jest w dobrym stanie: zamrożony podział 56/7/7 stratyfikowany po urządzeniu (zgodny z planem), augmentacje (nadzbiór listy z planu),
metryki DSC/HD95/ASD w kodzie, SegFormer-B2/B3, TTA, mapy uwagi (kod), ekspert IRF + hybryda, RETFound + LoRA, benchmark P100/CPU, testy
jednostkowe, README/METHODS/EXPERIMENTS.

---

## 1. Źródła, metoda, terminy

### 1.1 Źródło główne

`docs/source/plan_pracy_OCT_segmentacja.docx` — „Plan pracy dyplomowej”, 10 stron wg `docProps/app.xml`, sekcje 1–10. Student 2 =
Maksymilian Naskręt: sekcje 3 (podział zadań), 4 (harmonogram), 6 (plan Studenta 2), 9 (kryteria), a także 2 (dane), 7 (narzędzia),
8 (dokumentacja). Cytuję jako `PLAN §N / Etap / pozycja` (docx nie ma stałych numerów stron ani linii). Plik jest **nieśledzony** przez git
(`git status`: `?? docs/source/`).

### 1.2 Źródła wtórne

PODS (2 s., 22.05.2026); `docs/thesis/plan_projektu.md` (docelowy spis treści); `Maksymilian.tex/.toc/.pdf/.bib`; `docs/ROADMAP.md`,
`EXPERIMENTS.md`, `METHODS.md`, `docs/archive/*`, `README.md`, `CHANGELOG.md`, `AGENTS.md`; CSV; katalogi `experiments/*`; kod `octseg/`;
`docs/INFRASTRUCTURE.md` (dawniej `docs/archive/zueps_host_notes.md`); poprzednie wersje pracy w git (np. `2c3d767`, lista „okres wakacyjny”).

### 1.3 Terminy — status NIEZNANY, nie zakładam żadnej opcji

* PLAN podaje: „Termin I – raport częściowy: 15 czerwca 2025”, „Termin II – praca finalna: Grudzień 2025”, „Poznań, kwiecień 2025” [Z].
* Metadane tego samego pliku (`docProps/core.xml`): `created 2026-04-17`, `modified 2026-05-08`, `lastModifiedBy Agnieszka Stankiewicz`,
  rewizja 5 [Z]. Pierwszy commit repo: 2026-05-03; PODS utworzony 2026-05-22 i mówi „Etap III (19.05–15.06)”; okładka pracy: „Poznań, 2026” [Z].
* Dziś (data repo): 2026-12-15.
* [W] Rok „2025” w treści planu to najpewniej przeoczenie, a harmonogram obowiązywał w 2026 — **to jest hipoteza, nie ustalenie**.
  Przy lekturze dosłownej termin „Grudzień 2025” już minął; przy lekturze 2026 „Grudzień” to bieżący miesiąc.
* **Do potwierdzenia u promotora:** (a) obowiązujący rok i dokładna data złożenia pracy i obrony, (b) czy termin I (15.06) był
  rozliczony, (c) czy obowiązuje próg 50 stron i jak jest liczony. Priorytety w §6 podano w kolejności zależności, nie względem
  założonej daty.

### 1.4 Zasady raportowania wyników w tym dokumencie

Liczby pochodzą z CSV / `metrics.yaml` / logów. Średnie „3-klasowe” (tylko IRF, SRF, PED) w Aneksie A to moje obliczenia z kolumn
per klasa CSV. Czasy w Aneksie B to różnice znaczników czasu w logach; wartości „≈ … / 25 ep.” w §4 to mnożenie czasu epoki z logu
przez liczbę epok [W].

---

## 2. Macierz wymagań (PLAN, Student 2) → status → dowód

### 2.1 Terminy, ocena, dokumentacja

| ID | Wymaganie (źródło) | Status | Dowód / stan faktyczny | Czego brakuje |
|---|---|---|---|---|
| T1 | Raport częściowy ≥ 15 stron: SegFormer na RETOUCH, porównanie z nnUNet, pierwsze attention maps (PLAN §4 „Kluczowe terminy”, §6 Etap III, §9 „Raport czerwcowy”) | NIEZNANE | W repo nie ma raportu. Jest 2-stronicowy PODS (22.05.2026) i checklista `git show c3e351b:docs/archive/plan.md` (l. 27-29) z trzema niezaznaczonymi pozycjami (opis SegFormera, metodyka 2.5D i percentyli, wyniki ilościowe) [Z]. Bibliografia ma wpisy „Dostęp: 2026-06-14”, wersja TEX z 2026-10-01 mówi „niniejszym raporcie”, a TEX:267 nadal „niniejszego raportu” [Z: `git show 2c3d767:…tex`]; [W] tekst pracy wyewoluował z raportu czerwcowego | Potwierdzić z promotorem, czy raport złożono i przyjęto; brak dowodu w repo |
| T2 | Praca finalna i obrona w grudniu (PLAN §4, §6 Etap VI) | NIEZNANE | patrz 1.3 | Data złożenia i obrony |
| T3 | Praca ≥ 50 stron, jasna metodologia, poprawne wnioski, działający kod (PLAN §9, wiersz „Praca dyplomowa”) | CZĘŚCIOWO (długość: nie spełnione) | `pdfinfo Maksymilian.pdf`: **37 stron** (kompilacja 2026-11-13). Wg `.toc`: rozdz. 1 s. 5, 2 s. 7, 3 s. 11, 4 s. 15, 5 s. 20, 6 s. 28, 7 s. 32–34, bibliografia s. 35–36 → treść ≈ 30 s. Kod działa i ma testy (`tests/`, CPU) [Z] | ≥ 13 stron (próg liczony od całości) lub ≥ 20 (od samej treści) [W]; sposób liczenia stron NIEZNANY |
| T4 | Prezentacja 15–20 slajdów (PLAN §6 Etap VI) | BRAK | glob `**/*.pptx;*.odp;*prezent*` → 0 plików [Z] | Cała prezentacja |
| T5 | Demonstracja wizualizacji segmentacji z attention maps (PLAN §6 Etap VI) | CZĘŚCIOWO | Artefakty są: `attention_maps/` w `experiments/test19`, `test20`, `test21` (bloki 0–15, przekroje 283/331/556), `predictions.png`, `failures/` [Z] | Scenariusz dema i slajdy; `test19/attention_maps` miesza nowe `block*` i stare `stage*` |
| T6 | Wspólny dokument postępów (Overleaf/Docs), wpis ≥ raz w tygodniu; spotkania co 1–2 tyg. (PLAN §8) | NIEZNANE | W repo tylko `c3e351b:docs/archive/plan.md` „Log/Diary” (2 wpisy: 03.06.2026 i „29.05.2025”[sic]) oraz CHANGELOG | Weryfikacja poza repo |
| T7 | Niezależność ocen; każdy student odpowiada za „swoją kolumnę” tabeli zbiorczej (PLAN §3 „Zasada niezależności”, §9 uwaga) | NIEZNANE (ryzyko) | `TEX:59` `\author{Maksymilian Naskręt i Eryk Naumienko}` i strona tytułowa z dwoma autorami; w treści są elementy Studenta 1: §4.1 nnU-Net, §4.2 U-Net/Attention U-Net, wiersze CNN w Tab. 5.1 [Z] | Potwierdzić model: jedna wspólna praca czy dwie osobne z „unikalnymi rozdziałami” (PLAN §3) |
| T8 | Korekta pracy wg uwag promotora (PLAN §6 Etap VI) | NIEZNANE | brak notatek z uwagami w repo | — |

### 2.2 Dane i wspólny pipeline (PLAN §2, §6 Etap II)

| ID | Wymaganie | Status | Dowód / stan faktyczny | Czego brakuje |
|---|---|---|---|---|
| D1 | RETOUCH: 70 wolumenów (Spectralis 24, Cirrus 24, Topcon 22) (PLAN §2.1) | ZROBIONE | `splits/*.txt`: razem 70 = Cirrus 24 + Spectralis 24 + Topcon 22 [Z] | Praca podaje tylko liczbę B-skanów (Tab. 3.1), nie liczbę wolumenów per urządzenie |
| D2 | AROI jako zbiór uzupełniający; „Dane: RETOUCH + AROI” (PLAN §2.1, §3 tabela; Etap V „jeśli czas pozwoli”) | BRAK | `AROI` występuje tylko w `docs/ROADMAP.md:110` i `c3e351b:docs/archive/improvement_plan.md` (l. 23) jako „post-thesis”; zero trafień w `octseg/`, `configs/`, `scripts/`, `tests/`, logach [Z: grep] | Decyzja z promotorem: wyłączyć z zakresu (§3 wymienia zbiór, Etap V oznacza opcję) albo wykonać |
| D3 | Konwersja .mhd/.raw → NIfTI (SimpleITK) (PLAN §2.3) | BRAK w repo | Repo czyta gotowe PNG `data_folder/cropped_{images,masks}` (`octseg/config.py:186-191`). Brak skryptu konwersji i „cropped”; `SimpleITK/nibabel/.mhd/.nii` → 0 trafień w kodzie, SimpleITK tylko w starych requirements (`c3e351b:ORGANIZATION_PLAN.md`, l. 99) [Z] | Pochodzenie PNG (przycięcie, nazwy `{device}_{patient}_{slice}`) nieudokumentowane → powtarzalność |
| D4 | Normalizacja percentyl 1–99, przycięcie do [0, 1] (PLAN §2.3) | ZROBIONE | `octseg/dataset.py:normalize_slice`; praca §3.3 pkt 3 | — |
| D5 | Podział 56/7/7 wolumenów (80/10/10 %), stratyfikowany po urządzeniu (PLAN §2.3) | ZROBIONE | Zamrożone `splits/`: train 56 (Cirrus 19, Spectralis 19, Topcon 18), val 7 (C 2, S 3, T 2), test 7 (C 3, S 2, T 2); seed 42; test = 674 przekroje [Z] | Praca nie podaje rozmiarów ani składu zbioru testowego (tylko „56 pacjentów” w TEX:610); dopisać także, że „test” = hold-out z 70 jawnych wolumenów |
| D6 | Augmentacje: rotacja ±10°, odbicia, losowe przycięcie, jasność/kontrast, szum gaussowski (PLAN §2.3) | ZROBIONE (nadzbiór) | `octseg/train.py:111-119`: CLAHE(0,5), RandomResizedCrop(0,8–1,0), HFlip(0,5), Rotate(10°, 0,5), Elastic/GridDistortion(0,4), BrightnessContrast(0,2), GaussNoise(0,2) [Z] | Praca opisuje augmentacje tylko dla CNN („±15°”, TEX:272); dla transformerów brak listy |
| D7 | Wspólne metryki: DSC per klasa, HD95, ASD (PLAN §2.3) | CZĘŚCIOWO | `octseg/metrics.py`; `metrics.yaml` ma IoU/Dice/HD95/ASD per klasa [Z]. Zastrzeżenia: (i) `mIoU`/`mDice` = `np.mean` po **4 klasach z tłem**, równanie w pracy (TEX:330) mówi C=3; (ii) HD95/ASD liczone 2D per przekrój w **pikselach** (`medpy.hd95` bez `voxelspacing`, `metrics.py:97`), polityka `skip`; (iii) praca nie definiuje ASD ani polityki `skip`/`penalty100` | Ujednolicić definicję (3 klasy płynu), opisać HD95 (px, 512×512, `skip`), zdefiniować ASD |
| D8 | Klasy 0 = tło, 1 = IRF, 2 = SRF, 3 = PED (PLAN §2.3) | ZROBIONE | `docs/METHODS.md` §1; PODS s. 1 | — |
| D9 | Loader wolumetryczny w formacie nnUNet (`imagesTr/`, `labelsTr/`, `dataset.json`) (PLAN §6 Etap II) | CZĘŚCIOWO | Jest własny loader 3D dla SwinUNETR (`octseg/volume_data.py`: `group_volumes`, `load_volume`, uint8 [Z,H,W]); format nnUNet: 0 trafień [Z] | Konwersja do formatu nnUNet — po stronie Eryka? [N] |
| D10 | Weryfikacja integralności danych: kompletność masek, statystyki klas per wolumen (PLAN §6 Etap II); promotor oferuje „Kod do statystyki zmian IRF/SRF” (PLAN §10) | BRAK jako artefakt | Brak skryptu/raportu; są tylko dynamiczne wagi klas (`octseg/train.py:calculate_dynamic_weights`) i Tab. 3.1 (jasność/odchylenie; generator spoza repo) [Z] | Tabela udziału pikseli klas i liczby regionów per wolumen/urządzenie (rozdz. 3); poprosić promotora o kod z §10 |
| D11 | nnUNet 2D: preprocessing i trening wspólnie ze Studentem 1 (`nnUNetv2_plan_and_preprocess`, `nnUNetv2_train DATASET_ID 2d all`) (PLAN §2.1, §2.3, §6 Etap II) | NIEZNANE (niezweryfikowane) | Są tylko liczby w pracy: nnU-Net 2D mIoU 0,7141 / mDice 0,8332 (TEX:380), 31,17 mln par. (Tab. 5.3). README:5: „the nnUNet baseline is Eryk's”. W repo brak logów, konfiguracji, predykcji, planów nnUNet [Z] | Dane od Eryka (§7). Nieznane [N]: czy trening na dokładnie `splits/train`, czy `fold all` (bez walidacji), czy ocena na tych 674 przekrojach, jaka definicja mIoU |
| D12 | Metryki 3D jako moduł współdzielony: Dice wolumetryczny, HD95 3D (PLAN §6 Etap II) | CZĘŚCIOWO | `SegmentationMetrics` sumuje macierz pomyłek po wszystkich przekrojach testowych (Dice/IoU „pooled” po wokselach); HD95/ASD tylko 2D per przekrój; `evaluate3d.py` liczy te same metryki 2D przekrój po przekroju [Z] | Dice per wolumen i HD95 3D |

### 2.3 Etap III (PLAN §6 Etap III)

| ID | Wymaganie | Status | Dowód / stan faktyczny | Czego brakuje |
|---|---|---|---|---|
| C1 | Model 1 — SegFormer-B2, fine-tuning `nvidia/mit-b2` | ZROBIONE | testy 2–24 (CSV); `experiments/test19` (nowy, 0,7125 / 0,8220) | — |
| C2 | `in_channels=1`, `num_labels=4` | ODSTĘPSTWO | Wejście 3-kanałowe 2.5D (t−1, t, t+1) (`octseg/dataset.py`), `NUM_LABELS=4` [Z] | Odnotować w rozdz. 3/4 jako świadome rozszerzenie |
| C3 | Model 2 — SegFormer-B3 | CZĘŚCIOWO | Przebiegi: test6/7/8/10/17 (stary pipeline). W pracy tylko test10 (34 epoki, 0,6844 / 0,8014, kolumny per klasa „--”). CSV ma per klasa: test10 DSC 0,7524 / 0,7750 / 0,6921, HD95 43,54 / 114,96 / 82,64; test17-standalone (80 epok) 0,7109 / 0,8224, DSC 0,7461 / 0,7788 / 0,7770 [Z] | B3 nie był trenowany w finalnym pipeline (`base.yaml`); `configs/mit_b3_sam.yaml` bez zapisanego przebiegu [N]; brak czasu/VRAM dla B3 |
| C4 | Trening: AdamW, lr = 6e-5 (poly decay), batch = 8, min. 80 epok | ODSTĘPSTWO | Obecnie lr 5e-5, harmonogram cosinusowy z 15 epokami rozgrzewki (`octseg/train.py:136`), batch 8 × 4 akumulacje (eff. 32), 80 epok, **brak early stopping** w `train.py`. Testy 3–15 zatrzymane wcześniej (29–66 epok; test11-gold = 40), lr 6e-5 tylko w test13–16 [Z: CSV `epochs_logged`, `lr`]. PODS (s. 1): „10 epok LR Warmup” | Praca opisuje „zanik wielomianowy” (TEX:275), nie podaje liczby epok ani early stoppingu; uzasadnić odstępstwa; „min. 80 epok” nie spełnia test11-gold (nagłówkowy w Tab. 5.1) |
| C5 | Analiza attention maps: które obszary B-skanu są diagnostycznie istotne | CZĘŚCIOWO | `octseg/attention_visualizer.py`; Rys. 6.1–6.3: 3 przekroje (331 IRF, 283 SRF, 556 PED), bloki 0/3/6/7/11, z testu 18 [Z] | Tylko jakościowo, 1 przekrój/klasa, tylko SegFormer; brak miary ilościowej; brak map dla RETFound/Swin |
| C6 | Tabela: nnUNet 2D vs B2 vs B3 (DSC per klasa, HD95) | CZĘŚCIOWO | Tab. 5.1 (TEX:363-): mIoU/mDice dla wszystkich; DSC per klasa tylko dla transformerów; HD95/ASD nie ma w tabeli zbiorczej (HD95 tylko w Tab. 5.2); wiersze CNN bez per klasa [Z] | Uzupełnić B2/B3 z CSV i nnUNet z danych Eryka |
| C7 | Wizualizacje: przykłady, gdzie Transformer wygrywa/przegrywa z nnUNet | BRAK | W pracy **nie ma żadnego rysunku predykcji**; `predictions.png` i `failures/` leżą w `experiments/`, nieużyte; brak predykcji nnUNet [Z] | Rysunek porównawczy (B-scan, GT, nnUNet, SegFormer) |
| C8 | Raport częściowy (opis SegFormera, fine-tuning, wyniki walidacyjne, porównanie, pierwsze maps) | NIEZNANE | patrz T1 | — |

### 2.4 Etap IV (PLAN §4, §6 Etap IV)

| ID | Wymaganie | Status | Dowód / stan faktyczny | Czego brakuje |
|---|---|---|---|---|
| E1 | Model 3 — SwinUNETR (MONAI): `feature_size=48`, `in_channels=1`, `out_channels=4`, `img_size=(96,96)` lub pełny B-scan, pretrained Swin-B (ImageNet/MSD) | CZĘŚCIOWO (kod gotowy, wyniki: BRAK) | Są: `configs/swin_unetr_3d.yaml` (3D, `feature_size 48`, ROI 32×160×160, 300 epok, `SWIN_PRETRAINED: outputs/pretrained/model_swinvit.pt`), `octseg/{model,volume_data,train3d,evaluate3d}.py`, testy. `docs/METHODS.md:160`: „Model nie był jeszcze trenowany na danych RETOUCH”. Żaden `experiment.log` (historia git @`4657305` ani bieżące `experiments/`) nie zawiera SwinUNETR [Z: `git grep -i swin`, grep] | Trening + ewaluacja + benchmark. Wagi `model_swinvit.pt`: czy pobrane na zueps [N]. Wariant 2D z planu: niezaimplementowany (stary kod miał gałąź SwinUNETR tylko w ewaluacji, usuniętą w 2.0.0 — CHANGELOG „… and the SwinUNETR/monai branch”, `experiments/test13/eval.py:88` w git `4657305`; czy była 2D: [N]). Źródło wag (MONAI `model_swinvit.pt`) vs „Swin-B ImageNet/MSD” z planu — udokumentować wybór |
| E2 | MedSAM2 fine-tuning (opcja) | BRAK (opcja) | Tylko `docs/ROADMAP.md:111` jako „post-thesis idea”. Zamiast tego wykonano RETFound-OCT (model fundamentalny) [Z] | [W] potwierdzić z promotorem, że RETFound zastępuje element opcjonalny MedSAM2 |
| E3 | Tabela zbiorcza: nnUNet / UNet S1 / SegFormer-B2 / SegFormer-B3 / SwinUNETR; DSC per klasa, DSC średnie, HD95, ASD, parametry, czas GPU/CPU (PLAN §6, §9 „Wdrożenie”) | CZĘŚCIOWO | Tab. 5.1 + 5.3. B2: mIoU/mDice, DSC per klasa i parametry/czas (P100) są, HD95/ASD tylko fragmentarycznie (Tab. 5.2, tekst), RTX 3060 brak; B3: tylko mIoU/mDice (test10), bez czasu; SwinUNETR: brak; nnUNet/U-Net: mIoU/mDice + liczba par., brak per klasa/HD95/ASD/czasu [Z] | Patrz §4 (R-1, R-2, R-7, R-10) |
| E4 | Analiza „kiedy Transformer > CNN”: hipoteza kontekst globalny dla SRF vs cechy lokalne dla IRF (PLAN §6 Etap IV, §9 „Analiza wyników”) | CZĘŚCIOWO | Po stronie transformera: TEX:508 „IRF opiera się na cechach lokalnych”. Brak liczb CNN per klasa, więc hipotezy nie da się przetestować [Z] | Dane Eryka per klasa + test różnic per klasa i per urządzenie |
| E5 | Attention maps vs feature maps CNN | BRAK | — | Grad-CAM / feature maps U-Net (Eryk) na tych samych przekrojach |
| E6 | Test cross-device: trening Spectralis → predykcja Cirrus | BRAK | Brak konfiguracji i przebiegu. `SPLIT_DIR` zakodowany na stałe (`octseg/config.py:194-195`). `ROADMAP.md:110` „cross-device calibration” to inna rzecz i „post-thesis” [Z] | Mała zmiana kodu + trening (R-3) |
| E7 | (opcja) Multi-task: płyn + granice warstw (AROI) | BRAK (opcja) | — | — |
| E8 | Analiza kliniczna wyników (PLAN §4 Etap IV) | CZĘŚCIOWO | Rozdz. 6.1, 6.4 (jakościowo; High-Recall) | Metryki na poziomie zmian (czułość/FP na zmianę), objętości płynu, przypadki trudne |

### 2.5 Etap V — eksperymenty dodatkowe („jeśli czas pozwoli”)

| ID | Wymaganie | Status | Dowód / stan faktyczny |
|---|---|---|---|
| X1 | Fine-tuning na RETOUCH + AROI | BRAK | patrz D2 |
| X2 | Augmentacje specyficzne dla OCT (symulacja artefaktów, zmiany jasności warstw) | BRAK | Tylko CLAHE/Elastic/GridDistortion (`train.py:112-118`), bez ablacji |
| X3 | TTA | ZROBIONE (bez ablacji) | Skale 0,8/1,0/1,2 + odbicie (`METHODS.md` §3), praca §5.3.2; brak tabeli „z/bez TTA” |
| X4 | Ensemble CNN + Transformer | BRAK | Istniejące zespoły to Transformer + Transformer (B2 + ekspert B0; RETFound + ekspert B0; `octseg/hybrid_inference.py`) |
| X5 | (poza planem) ekspert IRF, SAM/ASAM, filtr 3D, RETFound + LoRA | ZROBIONE, wymaga rzetelnego raportowania | patrz §5 |

### 2.6 Narzędzia, repo, infrastruktura (PLAN §6 Etap I, §7, §8)

| ID | Wymaganie | Status | Dowód / stan faktyczny |
|---|---|---|---|
| N1 | Python 3.10+, PyTorch 2.x, HF Transformers, MONAI | ZROBIONE | `.python-version` 3.13; piny labu: `torch==2.11.0`, `transformers==5.7.0`, `monai==1.6.1` (`experiments/test19/requirements.txt`); faktycznie zainstalowane wersje na zueps [N] (`ROADMAP.md`: „pip freeze … unknown”) |
| N2 | SimpleITK / nibabel | BRAK | patrz D3 |
| N3 | albumentations / monai.transforms | ZROBIONE | `octseg/train.py`, `octseg/volume_data.py` |
| N4 | matplotlib, napari / ITK-SNAP | CZĘŚCIOWO | matplotlib: `octseg/viz.py`. napari/ITK-SNAP: brak śladów [N] |
| N5 | W&B lub TensorBoard, wspólny projekt obojga (PLAN §7.1) | BRAK | `wandb`/`tensorboard` tylko jako wpisy w `.gitignore` (`wandb/`, `tensorboard_logs/`); `git log --all -S"import wandb"` i `-S"wandb.init"` → 0 commitów [Z]. Logowanie: `experiment.log`, `metrics.yaml`, `metrics.png`, Discord webhook. PODS (s. 1, pkt 3) wspomina „logi w Weights & Biases” — bez potwierdzenia w kodzie |
| N6 | Overleaf (LaTeX) lub Google Docs | CZĘŚCIOWO | Źródła LaTeX w repo; projekt Overleaf [N] |
| N7 | Git + GitHub, jedno repo z folderami per student; struktura `data_pipeline/ baselines/ student1_cnn/ student2_transformer/ evaluation/ docs/` (PLAN §7.1, §8) | ODSTĘPSTWO | Repo płaskie: `octseg/`, `configs/`, `scripts/`, `splits/`, `tests/`, `experiments/`, `docs/`; baseline i kod Studenta 1 poza repo (README:5); remote `github.com/bgieta-dev/oct-project` (notatki zueps) [Z]. Mapowanie [W]: `dataset.py`+`splits.py` ≙ `data_pipeline/`, reszta `octseg/*` ≙ `student2_transformer/`, `scripts/build_results_csv.py` ≙ `evaluation/` |
| N8 | Sprzęt: komputer w lab. 227 MCH, Colab (SwinUNETR/nnUNet), opcjonalnie klaster PP (PLAN §7.2) | CZĘŚCIOWO | Trening: lab PC `zueps` (RTX 3060 12 GB); dodatkowo Tesla P100 16 GB w LAN (`192.168.1.131`) — nie jest zasobem z planu; Colab/klaster: brak śladów [Z] |
| N9 | Literatura obowiązkowa Studenta 2: Ronneberger, Vaswani, Dosovitskiy, Xie, Tang 2022 (SwinUNETR), Bogunović, Isensee (PLAN §6 Etap I) | CZĘŚCIOWO | W `.bib`: Ronneberger, Dosovitskiy, Xie, Bogunović, Isensee — są; **Vaswani 2017 brak**; **Tang 2022 brak** (jest Hatamizadeh, patrz I-23) [Z] |

### 2.7 Kryteria oceny (PLAN §9, kolumna Student 2)

| ID | Kryterium | Status | Ocena |
|---|---|---|---|
| K1 | Jakość modelu: DSC Transformer ≥ DSC CNN baseline **lub** pogłębiona analiza dlaczego nie | CZĘŚCIOWO (ryzyko) | Tab. 5.1: mDice nnU-Net 0,8332, U-Net ResNet34 0,8459; transformery: test11-gold 0,8521 (stary pipeline, niepowtarzalny na obecnym kodzie), nowsze SegFormer-B2 (test19–22) 0,8127–0,8310 (test22-calibrated 0,8310 < nnU-Net). Warunek „≥” spełnia tylko test11-gold. Brak sekcji „dlaczego nie”. Definicja mDice po stronie CNN [N] |
| K2 | Kompleksowa tabela CNN vs Transformer: DSC / HD95 / czas / parametry | CZĘŚCIOWO | patrz E3 |
| K3 | Porównanie ≥ 3 architektur transformer-based; analiza attention maps | CZĘŚCIOWO | Wytrenowane i ocenione: SegFormer MiT-B2, MiT-B3 (+ B0 jako ekspert), RETFound ViT-L/16 → formalnie 3 warianty, ale 2 rodziny; SwinUNETR (planowany wprost w §6, w zakresie pracy TEX:118) bez wyników; mapy uwagi tylko SegFormer |
| K4 | Analiza wyników: porównanie ze Studentem 1; kiedy transformery wygrywają/przegrywają | CZĘŚCIOWO / BRAK | patrz E4, C7 |
| K5 | Praca ≥ 50 stron | NIE SPEŁNIONE | patrz T3 |
| K6 | Raport czerwcowy: wyniki SegFormer, porównanie z nnUNet, ≥ 15 stron | NIEZNANE | patrz T1 |

### 2.8 Zobowiązania wtórne (poza planem promotora)

| Źródło | Zobowiązanie | Status | Dowód |
|---|---|---|---|
| PODS s. 2, pkt 4 | Analiza Testu 8 (Tversky na małe cysty) + attention maps | CZĘŚCIOWO | Tversky/High-Recall opisane (test18, §5.2.5, §6.4); w indeksie `test8` to **MiT-B3**, nie „B2 + Tversky + CLAHE” jak w PODS (niejednoznaczna numeracja) |
| PODS s. 2, pkt 4 | SwinUNETR: baseline 2D w MONAI | BRAK | patrz E1 |
| PODS s. 2, pkt 4 | Struktura raportu na Overleafie | CZĘŚCIOWO | rozdz. 2 pracy jest bardzo krótki (po jednym akapicie na sekcję) |
| TEX:110-121 „Cel i zakres” | 5 punktów zakresu | CZĘŚCIOWO | nnU-Net: tylko liczba (D11); SwinUNETR: BRAK; metryki (DSC, mIoU, HD95): są; mapy uwagi: częściowo |
| TEX:123-125 `1.4 Struktura pracy` | „rozdział szósty zawiera … analizę błędów” | BRAK | §6.2 to analiza nieudanego eksperymentu 13, nie przypadków błędów (patrz §3) |
| Lista „okres wakacyjny” (TEX z 2026-10-01, commit `2c3d767`; usunięta w `dcd2bf3`; odwołanie w `ROADMAP.md:3-4`) | (1) benchmark czasu/VRAM GPU dla transformerów i nnU-Net | CZĘŚCIOWO | P100/CPU zmierzone; nnU-Net, RTX 3060, B3, Swin: brak |
| j.w. | (2) „pozyskanie nowych wolumenów OCT” | poza zakresem | `ROADMAP.md`: „More training data — out of scope” |
| j.w. | (3) SwinUNETR 3D | CZĘŚCIOWO | kod bez przebiegu (E1) |
| j.w. | (4) ekspert IRF (Test 19) | ZROBIONE w innej formie | test22/24 na P100, baza = test20 (SAM), nie test19; na nowej bazie test19 niewykonane (ROADMAP „next run”) |
| `ROADMAP.md` „Targets” | IRF IoU > 0,65; IRF Dice > 0,73; mHD95 < 68; liczba regionów IRF → GT; CPU < 500 ms/B-scan; hybryda < 1 s/przekrój | CZĘŚCIOWO | IRF Dice 0,7331 (test22) tak; IRF IoU 0,5786 nie; mHD95 71,21–73,82 nie (tylko test11-gold 67,31); regiony 5,7 vs 8,9 nie; CPU B2 forward 1068 ms, pipeline 6339 ms nie; hybryda GPU 890 ms (P100, pomiar 2026-11-03 pod obciążeniem) tak, CPU nie |

---

## 3. Kompletność pracy: rozdział po rozdziale

Odniesienie: `docs/thesis/plan_projektu.md` (spis docelowy) oraz PLAN §6 „Struktura pracy dyplomowej” i §3 „Unikalne rozdziały”
(Rozdz. 3 „Architektury transformerowe…”, Rozdz. 4 „Analiza uwagi”, Rozdz. 5 „Kompleksowe porównanie CNN vs Transformer”). Strony wg `.toc`.

| Rozdział (plan) | Stan w pracy | Status | Braki / nieaktualności |
|---|---|---|---|
| 1. Wstęp (1.1–1.4), s. 5–6 | Wszystkie 4 sekcje | ZROBIONE (krótko) | Brak hipotez badawczych (np. SRF = kontekst globalny vs IRF = cechy lokalne, z PLAN §6); §1.4 obiecuje „analizę błędów” |
| 2. Podstawy (2.1–2.5), s. 7–10 | Wszystkie sekcje, każda = 1 akapit; 2 rysunki | CZĘŚCIOWO | Brak przeglądu literatury (wyniki RETOUCH, prace o segmentacji płynów — PLAN: „Rozdz. 2: OCT i przegląd literatury”); brak matematyki samouwagi, opisu MiT (overlap patch embedding, efficient self-attention, Mix-FFN), Swin, MAE/RETFound, LoRA, SAM/ASAM; literówka TEX:131 „rekonstrukcji trójwymiarowe” |
| 3. Dane (3.1–3.3), s. 11–14 | Tab. 3.1, 2 rysunki, pipeline w 5 punktach | CZĘŚCIOWO | Brak liczby wolumenów per urządzenie, rozmiarów podziału 56/7/7 i składu testu (3/2/2), ziarna 42, listy augmentacji, pochodzenia PNG („cropped”), statystyk klas; pkt 5 (wielomodalność) **fałszywy dla modeli 2.5D** (I-10); brak informacji, że to 70 jawnych wolumenów (zbiór testowy konkursu jest niejawny) [W] |
| 4. Metodologia, s. 15–19 | 4.1 nnU-Net (1 akapit), 4.2 U-Net/Attention U-Net (Student 1), 4.3 SegFormer (3 zdania + rys.), 4.3.2 SwinUNETR (2 zdania, „poza ramy”), 4.4 trening, 4.5 strata i post-processing, 4.6 attention | CZĘŚCIOWO | Brak sekcji „Implementacja i środowisko” (plan 4.3): sprzęt (RTX 3060 12 GB; P100 16 GB), wersje bibliotek, ziarno, AMP, czasy przebiegów. Brak w metodach: ekspert IRF + hybryda (jest tylko w §6.5.3), SAM/ASAM (są w Tab. 5.1 bez opisu i bez cytowania), filtr 3D (§6.3), RETFound + LoRA (§5.2.4), polityka HD95 `skip`/`penalty100`, jawne „Boundary Loss pominięty”, wygładzanie Laplace’a i cap tła 0,2. Nieaktualne: progi (I-09), harmonogram LR (I-11) |
| 5. Wyniki, s. 20–27 | 5.1 metryki, 5.2 analiza (Tab. 5.1, RETFound, High-Recall), 5.3 zasoby/inferencja (Tab. 5.3) | CZĘŚCIOWO | Brak: 5.1.1 pełnego porównania CNN vs Transformer; 5.1.2 analizy per klasa (jest kolumna, nie ma tekstu); 5.2.1 wizualizacji predykcji; wyników SwinUNETR; rozbicia per urządzenie; przedziałów ufności; RTX 3060 w 5.3; czasów nnUNet/B3/Swin |
| 6. Analiza jakościowa, s. 28–31 | 6.1 interpretacja (1 akapit), 6.2 „porażki” (eksperyment 13), 6.3 filtr 3D, 6.4 High-Recall, 6.5 attention (3 rys.) | CZĘŚCIOWO | Brak 6.1 „przypadki, gdzie transformery przewyższają CNN”; brak prawdziwej analizy przypadków błędnych (w `experiments/*/failures/` są top-5 najgorszych przekrojów, nieużyte); brak oceny użyteczności klinicznej poza deklaracjami |
| 7. Podsumowanie, s. 32–34 | 7.1 realizacja celu, 7.2 „Wnioski końcowe”, 7.3 kierunki | CZĘŚCIOWO | Brak sekcji „Ograniczenia” (plan 7.2): 7 pacjentów testowych, jedno ziarno, jeden zbiór, px zamiast mm, 12 GB VRAM. §7.1 zawiera nieprawdziwe twierdzenie o SwinUNETR; §7.3 o RETFound nieaktualny (I-17) |
| Elementy ogólne | Strona tytułowa, spis treści/rysunków/tabel, bibliografia (13 pozycji cytowanych) | CZĘŚCIOWO | Brak streszczenia (PL/EN), wykazu skrótów, załączników (PLAN §6: „Literatura \| Załączniki – kod, konfiguracje”), informacji o dostępności kodu. Wymogi formalne wydziału (streszczenie, oświadczenia, format): [N], poza planem promotora |

### 3.1 Nieaktualne liczby i etykiety w pracy

| Miejsce | W pracy | Stan aktualny w repo |
|---|---|---|
| Tab. 5.1, „Test 19” (TEX:385), §5.2.4, §7.3 | 0,7029 / 0,8150; DSC 0,6958 / 0,8222 / 0,7564 | To przebieg z 2026-06-18 (płaski pipeline; progi 0,30/0,40/0,40, 50 px) — wyłącznie w git (`0851b69`, `c196a76^`). `experiments/test19` to dziś **inny** przebieg: 2026-10-08, RTX 3060, pakiet `octseg`, progi 0,30/0,80/0,80, 80 px: **0,7125 / 0,8220**, DSC 0,6914 / 0,8280 / 0,7824, mHD95 72,63 |
| Tab. 5.1, „Test 20 / 21 / 22” | wartości z P100 (SAM, ASAM, hybryda) | `experiments/test20` = RETFound LoRA 80 epok (0,6744 / 0,7936); `test21`, `test22` = nieudane ablacje RETFound + stare metryki P100 (I-01). Wartości w pracy zgadzają się z git `c196a76^` |
| Tab. 5.1, „Skalibrowany Test 22” | 0,7239 / 0,8310 | Tylko tekst w EXP; brak `metrics.yaml`/`calibration.yaml` (I-06) |
| §5.2.4, §7.3 | RETFound „25 z planowanych 80 epok”, „wymaga dłuższego treningu” | Jest pełny przebieg 80 epok na RTX 3060: mIoU **0,6744**, mDice 0,7936, DSC 0,6767 / 0,7595 / 0,7544 — gorszy od 25 epok (0,6868) (I-17) |
| Tab. 5.3 | Pomiary wyłącznie P100 (+ CPU i5-8600) | RTX 3060: brak (R-10) |
| §5.3.3 (TEX:478) | CPU: forward 8,11 s, pipeline 29,96 s, hybryda 38,09 s; wolumen 25–80 min | Przy pomiarach z 2026-11-13 (używanych w Tab. 5.3): 1,07 s / 6,34 s / (7,68 s = suma); wolumen ≈ 5–16 min (49 × 6,34 s … 128 × 7,68 s) (I-18) |

---

## 4. Brakujące eksperymenty i wyniki

Czasy GPU wyprowadzone z logów (Aneks B) dla **RTX 3060 (zueps)**; „[N]” = brak pomiaru na tej maszynie. Zasada wspólna dla wszystkich
nowych przebiegów: (1) ten sam post-processing (`base.yaml`: 0,30/0,80/0,80, 80 px), (2) zapis statystyk **per przekrój** (nie tylko
agregatów), (3) nazwy przebiegów z identyfikatorem hosta, (4) następny wolny numer to `test25`. „dev” = stacja deweloperska (Linux; trening
nie jest tu planowany).

| ID | Brakujący wynik | Wymaganie | Wymagania wstępne | Maszyna / czas | Uwagi |
|---|---|---|---|---|---|
| R-1 | **SwinUNETR 3D**: trening, ewaluacja (`evaluate3d`), benchmark (`--volumes 3`) | PLAN §6 Etap IV; §9 K3 | Pobrać `model_swinvit.pt` do `outputs/pretrained/`; smoke `python -m octseg.pipeline --config configs/swin_unetr_3d.yaml --name swin3d-smoke --epochs 2` (wg `ROADMAP.md`: `Peak training VRAM` < 11000 MB, inaczej `SWIN_ROI: [32,128,128]`, potem `SWIN_FEATURE_SIZE: 24` + `SWIN_PRETRAINED: null`) | zueps; czas **[N]** — zmierzyć z smoke runu i ekstrapolować na 300 epok. Alternatywy: P100 16 GB (jeśli 12 GB wymusza mniejszy ROI; z adnotacją o różnicy sprzętu) lub Colab (PLAN §7.2 zaleca go dla SwinUNETR; dostępność [N]) | Wariant 2D z planu niezaimplementowany. Mapy uwagi dla Swin: `attention_visualizer` nie obsługuje (komunikat w starym kodzie: „SwinUNETR attention visualization is not yet supported”) |
| R-2 | Dane CNN: nnUNet 2D, U-Net ResNet34, Attention U-Net — per klasa DSC/IoU, HD95, ASD, parametry, czas GPU/CPU, predykcje testowe, definicja mIoU | PLAN §6 Etap III–IV; §9 K1, K2, K4 | Eryk (lista pytań w §7) | Eryk; 0,5 h prośba + 2–4 h integracja | Bez tego nie da się zrealizować C6, C7, E3, E4, E5 |
| R-3 | **Cross-device Spectralis → Cirrus** | PLAN §6 Etap IV | Zmiana kodu: konfigurowalny split (np. pole konfiguracji zamiast stałego `SPLIT_DIR`) i testy; trening B2 na pacjentach Spectralis z `train` (19 wolumenów × 49 przekrojów) | zueps; trening ≈ 2–3 h [W: zakładam czas epoki ∝ liczbie przekrojów; 8,5 min/epokę dla pełnego `train`] + ewaluacja; kod ≈ 0,5 dnia | Ewaluować na **wszystkich 24 wolumenach Cirrus** (żaden nie był w treningu) i na Spectralis-test jako kontroli; porównać z modelem trenowanym na wszystkich urządzeniach |
| R-4 | Rozbicie wyników per urządzenie (Cirrus/Spectralis/Topcon) dla istniejących modeli | PLAN §6 Etap IV (generalizacja); `plan_projektu` 5.1.2 | Skrypt: osobny `SegmentationMetrics` per urządzenie (prefiks nazwy pliku) + checkpointy na zueps (nowy test19: eval ≈ 3 min; RETFound 80 ep: ≈ 11 min) | zueps; ≈ 0,5 dnia kodu | Test: Cirrus 3, Topcon 2, Spectralis 2 pacjentów — małe n |
| R-5 | Przedziały ufności i testy istotności | PLAN §9 K1 („pogłębiona analiza”) | Statystyki per przekrój/pacjent z R-4; bootstrap po pacjentach (7 klastrów) i/lub po przekrojach w klastrach | CPU, ≈ 1 dzień | Dla n = 7 dwustronny dokładny test Wilcoxona ma minimalne p = 2/2⁷ = 0,0156 [obliczenie] — wynik istotny tylko przy zgodności wszystkich 7 pacjentów |
| R-6 | Wariancja między ziarnami (≥ 2 dodatkowe ziarna recepty bazowej) | PLAN §9 K1 | `SEED` w configu | zueps; 2 × ≈ 11,4 h | Alternatywa: zadeklarować w „Ograniczeniach”. Różnica test19 czerwiec vs październik (+0,0096) jest zmieszana ze zmianą post-processingu, więc nie jest czystą miarą wariancji |
| R-7 | SegFormer-B3 w finalnym pipeline (`base.yaml` + `MODEL_NAME: nvidia/mit-b3`), 80 epok | PLAN §6 Model 2; §9 K2 | — | zueps; ≈ 27 h (test17: 19,5–20 min/epokę) | Daje B3 per klasa/HD95/ASD/czas i uczciwe B2 vs B3 (I-15). `mit_b3_sam.yaml` (SAM = 2× koszt) nierealne [W] |
| R-8 | Ablacje RETFound: bez gałęzi detali, zamrożony enkoder (powtórka nieudanych test21/test22) | `EXP` „Planned: RETFound-OCT ablations”; `ROADMAP.md` | Uruchamiać z `E:\python\oct-project`. Notatki zueps: C: wolne ≈ 25,5 GB (E: ≈ 434 GB), a przyczyną crashu test21/22 był pełny C: podczas `torch.save` | zueps; dla budżetu 25 epok (`retfound_lora.yaml`): LoRA ≈ 7,5 h + nodetail ≈ 7,2 h + frozen ≈ 3 h + 3 × 11 min eval ≈ **18,3 h** (`scripts/run_retfound_ablation.sh` zaczyna od powtórki LoRA). Budżet 80 epok: ≈ 24 + 23 + 9,6 h | Referencja powinna być z tej samej maszyny (nowy test20 = 80 epok; test23 = 25 epok na P100) |
| R-9 | Ekspert IRF + hybryda na **nowej bazie test19** (`ROADMAP.md`: „Test 19: IRF expert + hybrid evaluation”) | wewn. cel IRF; PLAN (ensemble, Etap V) | Checkpoint bazy z zueps; `python -m octseg.pipeline_hybrid --base-weights <test19>/best_model.pth --promote` (trening eksperta 60 ep, sweep 14 wariantów na val, ewaluacja testowa) | zueps; czas eksperta na RTX 3060 **[N]** (P100: 3,3 min/epokę; cały `pipeline_hybrid` = 3 h 32 min) | Dotychczasowe hybrydy (test22/24) mają bazę SAM z P100 |
| R-10 | **Benchmark na RTX 3060 jako główny**, P100 uzupełniający, CPU opisany | Decyzja Main; PLAN §6 („czas inferencji GPU/CPU”) | Checkpointy: B2 (nowy test19), RETFound (nowy test20), ekspert B0 (z P100 lub z R-9), B3 (R-7; do samej latencji wystarczy losowa inicjalizacja [W]), Swin (R-1). Komendy: `ROADMAP.md` „Lab runs after test19” | zueps; ≈ 2–3 h + opis | Zmierzyć **hybrydę** bezpośrednio (tryb `hybrid`), nie sumować. Zapisać model CPU i wersje (benchmark.yaml nie zawiera nazwy CPU: `device_name: CPU`). Brak obciążenia GPU podczas pomiaru |
| R-11 | Ablacja 2D vs 2.5D w finalnej recepcie | Teza §7.2 pkt 1 (TEX:600) bez dowodu | `USE_25D: false`; sprawdzić, czy na zueps są katalogi `denoised_images`/`edge_map_images` — jeśli tak, ścieżka `USE_MULTIMODAL` zadziała zamiast czystego 2D (`octseg/dataset.py`: brak plików → kopia `orig`) | zueps; ≈ 11,4 h | PLAN dopuszcza 2D dla SegFormera; Student 1 ma ablację 2D/2.5D dla CNN |
| R-12 | Attention: analiza ilościowa (np. udział masy uwagi w masce GT/RPE) + porównanie z feature maps CNN; więcej niż 3 przekroje | PLAN §6 Etap III–IV; §3 „Rozdz. 4” | Checkpoint B2; dane/checkpoint CNN od Eryka | zueps / dev; ≈ 1–2 dni | `test19/attention_maps` ma bloki 0–15 dla 3 przekrojów |
| R-13 | Analiza błędów (failure cases) | `plan_projektu` 6.2; PLAN §9 | `failures/` w `experiments/test19`, `test20`, `test21` (top-5 najgorszych) — istnieją | dev; ≈ 1 dzień (opis + rysunki, po R-2 z porównaniem do nnUNet) | |
| R-14 | Ensemble CNN + Transformer (opcja) | PLAN §6 Etap V | Checkpoint CNN od Eryka (ten sam wejściowy format 512×512) | zueps; kod ≈ 1 dzień + minuty GPU | |
| R-15 | AROI, MedSAM2, multi-task (opcje) | PLAN §6 Etap IV–V | Zgoda promotora | ≥ kilka dni każda [W] | Rekomendacja: nie podejmować przed R-1…R-5 |
| R-16 | Ujednolicona re-ewaluacja kluczowych modeli jednym post-processingiem | Rzetelność Tab. 5.1 | Checkpointy: test19 (nowy), test20 (nowy RETFound); P100: SAM/ASAM/ekspert/test23 [N: dostępność z zueps]; stare (test11-gold) tylko na labie [N] | zueps; B2 ≈ 3 min/model, RETFound ≈ 11 min | Odpowiada na I-05 |
| R-17 | Artefakty dla test22-calibrated (lub powtórzenie) | Integralność wyniku nagłówkowego | Baza = SAM z P100, ekspert z P100 (`calibrated_hybrid.yaml`) | P100 / zueps; < 1 h po zebraniu checkpointów | Albo zamienić wynik nagłówkowy na hybrydę z R-9 |

---

## 5. Niespójności (praca ↔ dokumenty ↔ CSV ↔ kod)

### 5.0 Stan katalogów `experiments/` po commicie `c196a76` (2026-12-15, „experiments_sync_test19-22_from_lab_pc”)

Notatki zueps (`docs/INFRASTRUCTURE.md`): rebase z konfliktem AA na `experiments/test20..22`, rozstrzygnięty `--theirs`;
lokalne przebiegi lab-PC nie były wcześniej w git. Skutek (sprawdzony na plikach i `git show --stat c196a76`) [Z]:

| Katalog | Nowe pliki (lab PC, RTX 3060, 2026-10) | Pozostałe stare pliki (P100 lub płaski snapshot) |
|---|---|---|
| `test19` | `config.yaml`, `experiment.log`, `metrics.yaml` (0,7125 / 0,8220), `metrics.png`, `predictions.png`, `failures/`, `git.txt` (commit `861adc6`), `requirements.txt`, `splits/`, `src/`, `attention_maps/*_block{0..15}.png` | Snapshot płaskiego pipeline z przebiegu 2026-06-18 (commit `0851b69`): `config.py`, `main.py`, `train.py`, `eval.py`, `README.md`, `plan.md`, `Dokumentacja.md` …, `attention_maps/*_stage*.png` + `GT_OVERLAY/GT_MASK` |
| `test20` | `config.yaml` (RETFound LoRA 80 ep), `experiment.log`, `metrics.yaml` (0,6744 / 0,7936), `metrics.png`, `predictions.png`, `failures/`, `git.txt`, `src/` | `attention_maps/` (z SAM, P100), `requirements.txt`, `splits/` |
| `test21` | `config.yaml` (RETFound **nodetail**), `experiment.log` (**crash** po epoce 1), `git.txt`, `src/` | `metrics.yaml` (0,7005 — ASAM), `metrics.png`, `predictions.png`, `failures/`, `attention_maps/`, `splits/` |
| `test22` | `config.yaml` (RETFound **frozen**), `experiment.log` (**crash** po epoce 1), `git.txt`, `src/` | `metrics.yaml` (0,7233 — hybryda), `predictions.png`, `expert/`, `expert_config.yaml`, `sweep/`, `sweep.yaml`, `splits/` |
| `series_test20-test20.md` | test20 ok; test21, test22 **FAILED** | — |

Stare wersje test20–22 są odzyskiwalne: `git show c196a76^:experiments/<test>/<plik>` [Z: wykonane]. `test23`, `test24`, `benchmarks/` — nienaruszone.
Przyczyna crashu test21/22: pełny dysk C: podczas `torch.save` (notatki zueps) — log pokazuje `RuntimeError: … inline_container.cc:672 unexpected pos …`.

### 5.1 Lista

| ID | Gdzie | Niespójność | Dowód | Korekta | Prior. |
|---|---|---|---|---|---|
| I-01 | `experiments/test19–22` | Kolizja numeracji między hostami (lab PC i P100 numerowały niezależnie); katalogi zmieszane (5.0) | j.w. | Zdecydować: przywrócić P100 z `c196a76^` pod nowymi nazwami albo oznaczyć lab-runy (np. `rtx3060-…`); numeracja z jednego hosta. Zaktualizować CSV (`scripts/build_results_csv.py`) | P0 |
| I-02 | `EXP:8,34-37,74,100`; `README.md:24-26`; `AGENTS.md:14,43`; `METHODS.md:58`; `ROADMAP.md` | Indeks i sekcje test19–22 opisują stare przebiegi (test19 czerwiec, test20 SAM, test21 ASAM, test22 hybryda); „Only test19 and legacy_root are tracked” nieaktualne (śledzone: test19–24, benchmarks); `METHODS.md:58` wskazuje `experiments/test19/config.py` jako migawkę raportowanego przebiegu (plik stary, obok nowego `config.yaml`); ROADMAP nie zna nieudanych ablacji ani 80-epokowego RETFound | `EXP:34-37`; zawartość katalogów | Przepisać indeks z kolumną `host/maszyna` i `record_state`; dodać errata | P0 |
| I-03 | `EXP:114-115`; `CHANGELOG` (test20) | „Beats test19 (0.6967/0.8212; SRF), (0.6111/0.7586; PED)”, „mHD95 75.31 → 73.58, mASD 27.24 → 25.42” — baza „test19” z **trzecim** zestawem liczb; sekcja test19 (EXP:74-98) ma 0,6981/0,8222, 0,6082/0,7564, 73,75, 25,62; nowy test19 ma 0,7065/0,8280, 0,6426/0,7824, 72,63, 25,35. Źródło trzeciego zestawu: **NIEZNANE** | `experiments/test19/metrics.yaml`; log czerwcowy (`git show c196a76^:experiments/test19/experiment.log`) | Usunąć lub oznaczyć źródło | P1 |
| I-04 | `EXP:108` | Progi test20 „IRF 0.35, SRF 0.50, PED 0.40” vs `config.yaml` tego przebiegu: 0,30/0,80/0,80, `MIN_REGION_SIZE 80` (CSV `thr_*` zgodne z configiem) | `git show c196a76^:experiments/test20/config.yaml` | Poprawić EXP | P1 |
| I-05 | Tab. 5.1 | Wiersze mieszają post-processing (test18/19-czerwiec: 0,30/0,40/0,40, 50 px; test20/19-nowy: 0,30/0,80/0,80, 80 px; test21: 0,25/0,80/0,80, regiony {20,80,80}), sprzęt (RTX 3060 vs P100) i efektywny batch (32 vs 30). Wniosek [W]: baseline o tym samym post-processingu dla test20/21 to **nowy test19 (0,7125 / 0,8220)** (inny sprzęt i batch); względem niego test20 −0,0090 mIoU, test21 −0,0120, a hybryda test22 +0,0108 (zysk pochodzi z eksperta IRF). Claim „SAM poprawia” nie ma współmiernego baseline’u | CSV; `git show c196a76^:experiments/test2{0,1}/config.yaml` | Kolumna „proweniencja” (data, maszyna, post-proc., batch) + re-ewaluacja (R-16) | P0 |
| I-06 | Tab. 5.1 „Skalibrowany Test 22”; EXP:test22-calibrated | Wynik nagłówkowy 0,7239 / 0,8310 bez `metrics.yaml`/`calibration.yaml`; średnia z podanych IoU klas (0,9757; 0,5786; 0,7225; 0,6174) = 0,7236 ≠ 0,7239 [obliczenie]; EXP wskazuje `experiments/test20/best_model.pth` (nie istnieje w repo; `*.pth` nie są commitowane) | CSV (`notes`), `experiments/test22` | R-17 | P0 |
| I-07 | TEX:332 i Tab. 5.2 („mHD95 [px]”) vs TEX:403, 497, 603 („mm”); EXP, CHANGELOG | HD95/ASD w px i mm jednocześnie. Kod: `medpy.hd95` bez `voxelspacing` (`octseg/metrics.py:97`) → **piksele na przekroju 512×512 po przeskalowaniu** | `octseg/metrics.py:97` | „mm” → „px” w pracy, EXP, CHANGELOG; zaznaczyć brak skali fizycznej (po przeskalowaniu do 512×512 piksel ma inny rozmiar fizyczny dla każdego urządzenia) | P0 |
| I-08 | TEX:326-330 (równ. 5.2, C=3) vs kod | `mIoU`/`mDice` = średnia z 4 klas z tłem. Sprawdzone: test19 (nowy) 0,7125 = (0,9725 + 0,5284 + 0,7065 + 0,6426)/4; średnia z 3 klas płynu to 0,6258; mDice 0,8220 vs 0,7673 (Aneks A) | `octseg/metrics.py` (`compute`), CSV | Raportować obie (mIoU3/mDSC3 i 4-klasowe) lub zmienić równanie; ustalić definicję u Eryka | P0 |
| I-09 | TEX:297-299 vs TEX:473-474 | §4.5.2: IRF 0,30, SRF/PED 0,40, region < 50 px; §5.3.2: IRF 0,30, SRF 0,80, PED 0,80, 20–80 px. Bieżący `base.yaml`: 0,30/0,80/0,80, 80 px | `ROADMAP.md` („the thesis must state the values that produced its numbers”) | Jedna spójna tabela parametrów per przebieg | P0 |
| I-10 | TEX:212 | „Reprezentacja wielomodalna: mapy krawędzi + obrazy odszumione” — w kodzie `if USE_25D … elif USE_MULTIMODAL` (`octseg/dataset.py`), a wszystkie wiersze transformerowe Tab. 5.1 poza Testem 14 mają `USE_25D: true` (CSV `use_25d`) → dla nich gałąź wielomodalna **nie jest używana** | `octseg/dataset.py`; configi | Usunąć/zawęzić do Testu 14 (`USE_25D = False`) | P0 |
| I-11 | TEX:275 | „zanikanie wielomianowe” vs kod: cosinus z rozgrzewką (`octseg/train.py:136`, `METHODS.md:26`); plan: poly | j.w. | Poprawić; dodać „80 epok”, „bez early stopping (nowy pipeline)”, „wcześniejsze testy z early stopping” | P0 |
| I-12 | CSV `epochs_logged` vs PLAN „min. 80 epok” | Test11-gold (Tab. 5.1, „model optymalny”) trenowany 40 epok (early stopping, najlepsza walidacja w epoce 30); testy 3–15 wcześnie zatrzymane | CSV | Odnotować; ewentualnie powtórzyć (≈ 11,4 h) | P1 |
| I-13 | TEX:118, 267, 594 | SwinUNETR: w zakresie / „poza ramy niniejszego raportu” (relikt słownictwa raportu czerwcowego) / „wstępna walidacja”. Brak jakiegokolwiek przebiegu (`METHODS.md:160`). Ponadto `c3e351b:docs/archive/plan.md` (l. 39-40): „SwinUNETR Review … overfitting (Test 10)” — test10 to **SegFormer-B3** | `git grep -i swin`, CSV | Po R-1: wyniki; do tego czasu usunąć „wstępną walidację” | P0 |
| I-14 | TEX:362, 484 (mDice 0,8521 „model optymalny”) vs TEX:603 („najwyższa jakość w projekcie: 0,7239 / 0,8310”) | Dwa różne „najlepsze” modele w jednej pracy; Tab. 5.1: Test 11-gold 0,7529 / 0,8521 > 0,7239 / 0,8310. EXP: „definitive empirical record” | Tab. 5.1 | Jedna kwalifikowana definicja („najlepszy powtarzalny w bieżącym pipeline” vs „najlepszy ogółem”) | P0 |
| I-15 | TEX:359 | „spadek metryk na zbiorze walidacyjnym o ponad 5 %” (B3 vs B2): CSV: najlepsza walidacja test10 (B3) 0,7453 vs test9 0,7497, test11-gold 0,743 — brak spadku; spadek 0,057–0,069 mIoU dotyczy **testu**. Najlepszy B3 (test17-standalone, 80 epok): 0,7109 / 0,8224, DSC 0,7461 / 0,7788 / 0,7770 ≈ B2 (nowy test19 0,7125 / 0,8220); mDSC3 obu = 0,7673 (Aneks A) | CSV | Przeformułować; R-7 | P1 |
| I-16 | Tab. 5.1 „Single-slice Baseline (Test 9)”; TEX:493 „2.5D w Teście 12”; TEX:600 | Test9 ma `USE_25D = True` (`git show 4657305:experiments/test9/config.py` l. 16); 2.5D było już w test7 (l. 16) i w PODS z 22.05. Brak ablacji izolującej 2.5D (w Tab. 5.1 jedyny wiersz bez 2.5D to test14 `USE_25D = False`, różniący się też stratą i augmentacjami) | git `4657305`; PODS s. 1 | Poprawić etykietę/opis; R-11 | P0 |
| I-17 | TEX:610 | „Pełna ocena wymaga dłuższego treningu (25 z planowanych 80 epok)” vs nowy test20 (80 epok): 0,6744 < 0,6868 (25 epok). Wybór checkpointu: val 0,7151 (ep. 56) vs test 0,6744; val liczone potokiem `argmax` (`METHODS.md` §2), test — TTA + progi, więc luka val–test nie jest czystą miarą generalizacji | CSV; `experiments/test20` | Zaktualizować wniosek | P0 |
| I-18 | TEX:456 vs TEX:478 | Tab. 5.3 (stopka): CPU 1068,39 / 6338,71 / 7676,00 ms (pomiar 2026-11-13); §5.3.3: 8,11 s / 29,96 s / 38,09 s i „25–80 minut” (pomiar 2026-11-03 pod obciążeniem) | `benchmarks.csv` | Jedne liczby; wolumen ≈ 5–16 min [obliczenie] | P0 |
| I-19 | Tab. 5.3 (TEX:433-457) | „Hybryda”: 51,16 ms, 336,13 ms, 7676,00 ms i VRAM 931,3 MB to sumy/kopie pomiarów B2 i B0 (39,89 + 11,27; 262,00 + 74,13; 6338,71 + 1337,28), nie pomiar hybrydy. Jedyny pomiar hybrydy: 2026-11-03 (pod obciążeniem): 890,43 ms GPU, 38 088 ms CPU | `benchmarks.csv` | R-10 (mierzyć) | P0 |
| I-20 | TEX:480 | „RTX 3060/4060 (≥ 6 GB): wolumen < 45 s” — brak pomiaru na tych GPU; wynik z ekstrapolacji P100 | `benchmarks.csv` (tylko P100/CPU) | R-10 | P0 |
| I-21 | TEX:505 i 4.6 vs podpisy rysunków | Tekst: „na etapach 6 i 7” / „indeksy 6 lub 7”; podpisy poprawnie „Blok” (indeksy bloków enkodera 0–15) | `METHODS.md` §5 | „etapach” → „blokach” | P1 |
| I-22 | Tab. 5.3 | Znacznik `‡` w stopce bez odnośnika w tabeli; kolumna FPS = 1000/forward (nie potok), w tekście FPS potoku (2,98; 0,86) | TEX:433-457 | Opisać definicję FPS, naprawić przypis | P2 |
| I-23 | `bibliografia.bib` | `foret2021sam`, `kwon2021asam` niecytowane, choć SAM/ASAM są w Tab. 5.1; Vaswani 2017 i Tang 2022 (lista PLAN) brak; `ronneberger2015unet`: „Philipp arms Fischer”; wpis `hatamizadeh2022swinunetr` ma tytuł „Swin UNETR…” i dane WACV 2022 s. 574–584 — [W] to dane UNETR, zweryfikować; źródła rysunków 2.1/2.2/4.1: Medium i dokumentacja HF; Rys. 2.2 i 4.1 to ten sam plik `segformer-schema.png` | `bibliografia.bib`; analiza `\cite` (13 kluczy użytych) | Uzupełnić/poprawić; dodać opis SAM/ASAM w rozdz. 4 | P1 |
| I-24 | PLAN, `c3e351b:docs/archive/plan.md`, PODS | Daty 2025 w treści planu vs metadane/commity 2026; `plan.md`: „Deadline 15.06.2025”, „29.05.2025”; PODS i repo: 2026 | 1.3 | Potwierdzić z promotorem | P0 |
| I-25 | `c3e351b:docs/archive/plan.md` (l. 15-16) | „Test 16 … 0.7621 mIoU (epoch 37)” (val) vs indeks 0,7037 / standalone 0,7122; „Test 17 ACTIVE” (zakończony; ewaluacja zakończona błędem `UnboundLocalError`, standalone 0,7109); „Finalize comparison table” niezaznaczone od maja | CSV | Zarchiwizowane — dopisać adnotację w ROADMAP | P2 |
| I-26 | `ROADMAP.md` „Vacation plan status” (l. 11-19) | „Test19 IRF expert + hybrid — pending”, „RETFound no-detail/frozen — pending”: brak informacji o wykonanych hybrydach P100 (baza SAM), o nieudanych ablacjach i o przebiegu 80 epok RETFound; „okres wakacyjny” nie występuje już w `Maksymilian.tex` (usunięte w `dcd2bf3`) | `git log -S"okres wakacyjny"` | Zaktualizować po I-01 | P1 |
| I-27 | Rozdz. 4/5 vs niezmienniki projektu | Brak w pracy: polityki HD95 (`skip` w tabelach vs `penalty100` w walidacji), jawnego „Boundary Loss pominięty z powodu niestabilności”, wygładzania Laplace’a i capu tła 0,2, liczby epok (80) | `METHODS.md:53`, `config`; TEX | Dopisać do §4.5.1/§5.1 | P0 |
| I-28 | Tab. 5.1 (wiersze CNN) i Tab. 5.3 | Liczby CNN (0,7446, 0,7141 itd.; 24,44 i 31,17 mln par.) bez źródła w repo; nie wiadomo, czy zbiór testowy i definicja metryk są te same | `grep` 0,7141/0,7446 → tylko TEX | R-2 | P0 |
| I-29 | PODS vs indeks | PODS: „Test 8: B2 + Tversky + CLAHE”, a B3 „spadek do 0,7080”; indeks: test8 = MiT-B3, 0,7080 | EXP:23; CSV | Odnotować w errata | P2 |
| I-30 | TEX drobne | Literówki: TEX:131 „trójwymiarowe”, §6.5.3 „wewnątrzsiatkowkowym”; kolory klas na Rys. 3.1 (SRF zielony, PED niebieski) różnią się od schematu UI z PLAN §5 (SRF niebieski, PED zielony) — istotne tylko przy wspólnej pracy | TEX; PLAN §5 Etap IV | Poprawić | P2 |

### 5.2 Co nowe przebiegi z zueps zmieniają w narracji pracy

* **SAM/ASAM:** przy tym samym post-processingu (0,30/0,80/0,80, 80 px) nowy test19 (0,7125 / 0,8220) jest wyższy niż test20-SAM (0,7035 / 0,8142)
  i test21-ASAM (0,7005 / 0,8127). Zysk SAM/ASAM względem baseline’u o tym samym post-processingu nie jest potwierdzony [Z: CSV]. Stary test19 (0,7029)
  miał inny post-processing (0,30/0,40/0,40, 50 px), więc dotychczasowe „SAM poprawia” opierało się na niewspółmiernym baseline’ie. Zastrzeżenie [W]:
  nowy test19 był liczony na RTX 3060 (batch 8 × 4 = 32), SAM/ASAM na P100 (10 × 3 = 30), więc porównanie nadal nie jest idealne.
* **Hybryda z ekspertem IRF:** względem nowego test19 daje +0,0108 mIoU (test22 0,7233) i IRF Dice 0,6914 → 0,7331, ale wykorzystuje bazę SAM z P100;
  na nowej bazie nie była przetestowana (R-9).
* **RETFound:** pełny przebieg 80 epok (0,6744 / 0,7936) jest gorszy niż przerwany po 25 epokach (0,6868 / 0,8023) — teza „dłuższy trening pomoże”
  (TEX:610) nie ma poparcia w tej konfiguracji; jedyna pozostała dźwignia to ablacje (R-8).
* **Rozrzut:** różnice między przebiegami rzędu ≤ 0,01 mIoU (SAM, ASAM, RETFound 25 vs 80 ep., B2 vs B3) nie są odróżnialne od szumu przy jednym ziarnie
  i 7 pacjentach testowych; wnioski w pracy powinny być sformułowane ostrożnie albo poparte R-5/R-6.

---

## 6. Priorytetyzowana lista TODO

Estymaty wysiłku (dni robocze) są moje [W]; czasy GPU pochodzą z logów (Aneks B). „Agent” = szablony z `.omp/agents/`;
maszyna treningowa = **zueps (RTX 3060)**, dostęp `ssh student@zueps` (Tailscale, klucz).

### P0 — blokujące lub krytyczne dla wiarygodności

| ID | Zadanie | Powód | Wysiłek | Kto / gdzie | Zależności |
|---|---|---|---|---|---|
| P0-01 | Potwierdzić z promotorem: termin(y) i rok, jedna vs dwie prace, liczenie 50 stron, status raportu czerwcowego, RETFound ≙ MedSAM2, AROI/cross-device obowiązkowe?, wymóg W&B i struktury repo, kod statystyk IRF/SRF (PLAN §10) | 1.3; T1–T8; N5, N7 | 1 h + oczekiwanie | Maksymilian (lista pytań w §7) | — |
| P0-02 | Inwentaryzacja zueps: `best_model.pth` (test19 `2026-10-08_21-54-27`, test20 `2026-10-14_15-33-33`, starsze runy) — po przeniesieniu repo z C: na E: sprawdzić, gdzie leży `outputs/`; wolne miejsce; katalogi `denoised_images`/`edge_map_images`; `pip freeze > requirements-lab-freeze.txt`; model CPU; kopia checkpointów poza labem | Odblokowuje R-1, R-4, R-8…R-11 | 0,25 d | `ml-training-engineer` (SSH) | — |
| P0-03 | Naprawa dowodów: rozwiązać kolizję test19–22 (I-01), przepisać indeks EXP/README/AGENTS/ROADMAP/CSV (I-02, I-26), dodać artefakty lub źródło dla test22-calibrated (I-06/R-17), usunąć „trzeci test19” (I-03) | Integralność wyników pracy | 0,5 d | Main + `repo-organizer` (poza moim zakresem: `experiments/` read-only) | P0-02 |
| P0-04 | **SwinUNETR**: pobrać wagi, smoke 2 epoki, zmierzyć czas epoki, pełny trening, `evaluate3d`, benchmark; rozdz. 4.3.2/5/6 | PLAN Etap IV, §9 K3; I-13 | 0,5 d zaangażowania + czas GPU **[N]** do pomiaru | `ml-training-engineer`; zueps (alt. P100) | P0-02 |
| P0-05 | Dane od Eryka (R-2) i integracja: tabela zbiorcza, ujednolicona definicja metryk | PLAN §9 K1, K2, K4; I-08, I-28 | 0,5 h + 0,5 d | Maksymilian ↔ Eryk; `segmentation-eval-specialist` | — |
| P0-06 | Ujednolicić metryki: raportować mIoU3/mDSC3 obok 4-klasowych; poprawić równ. 5.2 lub kod; opisać HD95 (px, `skip`), zdefiniować ASD | I-07, I-08, I-27 | 0,5 d | `segmentation-eval-specialist` + `thesis-and-docs-specialist` | P0-05 (definicja CNN) |
| P0-07 | Naprawić twierdzenia i liczby w pracy: I-07…I-21, I-27 (jednostki, progi, wielomodalność, LR/epoki, SwinUNETR, „najlepszy model”, Test 9/2.5D, RETFound 80 ep., CPU, hybryda, RTX 3060/4060) | Wiarygodność wniosków | 1–1,5 d | `thesis-and-docs-specialist` | P0-03, P0-06 |
| P0-08 | Benchmark RTX 3060 jako główny + P100 uzupełniający; zmierzona hybryda; Tab. 5.3 do przebudowy | Decyzja Main; I-18…I-20 | 0,5 d + 2–3 h GPU | `ml-training-engineer`; zueps | P0-02 (i P0-04 dla Swin) |
| P0-09 | Bezpieczeństwo: odwołać/przenieść do credential helpera token GitHub (PAT) w URL `origin` na zueps (notatki zueps) | Sekret w plaintext | 0,1 d | Maksymilian | — |

**Kolejność wykonania:** (1) P0-01, P0-02 i P0-09 równolegle (godziny); (2) P0-03 i P0-05; (3) uruchomić w tle na zueps P0-04 (smoke → pełny
trening), a w tym czasie robić prace bez GPU (P0-06, P0-07); (4) P0-08 dopiero na **bezczynnym GPU** — nie równolegle z treningiem
(pomiar z 2026-11-03 miał zawyżone czasy przez kontener działający na tym samym GPU, patrz przypis ‡ w Tab. 5.3 i CHANGELOG „Idle-GPU Benchmark Refresh”) [Z].

### P1 — wymagane do kompletności pracy względem planu

| ID | Zadanie | Powód | Wysiłek | Kto / gdzie | Zależności |
|---|---|---|---|---|---|
| P1-01 | Cross-device Spectralis → Cirrus (R-3) | PLAN Etap IV | 1 d kod/analiza + ≈ 3 h GPU | `ml-training-engineer` + `segmentation-eval-specialist`; zueps | P0-02 |
| P1-02 | Ewaluacja per urządzenie + bootstrap CI + testy (R-4, R-5), nowy skrypt zapisujący statystyki per przekrój | PLAN §9 K1; rygor | 1,5 d + minuty GPU | `segmentation-eval-specialist`; zueps | P0-02 |
| P1-03 | Ekspert IRF + hybryda na nowej bazie test19 (R-9) | ROADMAP „next run”; porównywalność | 0,5 d + ≈ 3–4 h GPU (P100-proxy) | `ml-training-engineer`; zueps | P0-02 |
| P1-04 | Ablacje RETFound (R-8), z `E:` | Zamknięcie planu EXP | 0,25 d + ≈ 18,3 h GPU | `ml-training-engineer`; zueps | P0-02 |
| P1-05 | Ablacja 2D vs 2.5D (R-11) | Teza §7.2 pkt 1 | 0,25 d + ≈ 11,4 h GPU | `ml-training-engineer`; zueps | P0-02 |
| P1-06 | SegFormer-B3 w finalnym pipeline (R-7) | PLAN Model 2; I-15 | 0,25 d + ≈ 27 h GPU | `ml-training-engineer`; zueps | P0-02 |
| P1-07 | Analiza błędów + wizualizacje predykcji + „kiedy transformer wygrywa/przegrywa” (R-13, C7, E4) | PLAN §9 K4; `plan_projektu` 5.2.1, 6.1, 6.2 | 2 d | `interpretability-and-viz-specialist` + `thesis-and-docs-specialist` | P0-05 |
| P1-08 | Attention: analiza ilościowa + feature maps CNN (R-12) | PLAN Etap III–IV | 1–2 d | `interpretability-and-viz-specialist` | P0-05 |
| P1-09 | Rozbudowa pracy do ≥ 50 stron: przegląd literatury, SegFormer/Swin/MAE/LoRA/SAM w rozdz. 2–4, środowisko i implementacja, ograniczenia, załączniki (konfiguracje, polecenia), streszczenie | PLAN §9; §3 | 4–6 d (rozłożone) | `thesis-and-docs-specialist`, `ml-research-scout` (literatura) | P0-07 |
| P1-10 | Bibliografia (I-23): Vaswani, Tang 2022, cytowania SAM/ASAM, przegląd RETOUCH/Lee 2022; poprawić wpisy | PLAN §6 Etap I | 0,5 d | `ml-research-scout` | — |
| P1-11 | Prezentacja 15–20 slajdów + scenariusz dema (attention maps) | PLAN §6 Etap VI | 1–1,5 d | `thesis-and-docs-specialist` | P1-07, P1-08 |
| P1-12 | Wariancja: ≥ 2 dodatkowe ziarna lub deklaracja ograniczenia (R-6) | Rygor | 0,25 d + ≈ 22,8 h GPU | `ml-training-engineer`; zueps | P0-02 |

### P2 — opcjonalne / kosmetyczne

| ID | Zadanie | Wysiłek | Kto |
|---|---|---|---|
| P2-01 | Ensemble CNN + Transformer (R-14) | 1 d + minuty GPU | `ml-training-engineer` (po danych Eryka) |
| P2-02 | AROI, multi-task, MedSAM2 (R-15) — tylko za zgodą promotora | kilka dni każda | `ml-strategy-architect` (decyzja) |
| P2-03 | W&B/TensorBoard lub uzasadnienie odstępstwa w pracy (N5) | 0,5 d | `ml-training-engineer` |
| P2-04 | Skrypt/opis konwersji .mhd → PNG „cropped” + statystyki klas per wolumen (D3, D10) | 0,5–1 d | `segmentation-eval-specialist` |
| P2-05 | Mapowanie struktury repo na §8 PLAN w README/załączniku (N7) | 2 h | `thesis-and-docs-specialist` |
| P2-06 | Wymogi formalne wydziału (streszczenie, oświadczenia, format) [N] | 0,5–1 d | Maksymilian |
| P2-07 | Errata PODS/plan.md, literówki, kolory klas, przypisy tabel (I-22, I-25, I-29, I-30) | 0,5 d | `thesis-and-docs-specialist` |
| P2-08 | Reprodukcja test11-gold na bieżącym kodzie (jeśli ma zostać wynikiem nagłówkowym) | ≈ 11,4 h GPU | `ml-training-engineer` |
| P2-09 | Dodać `docs/source/` do git (źródło wymagań) | 5 min | Main |

**Budżet GPU na zueps (RTX 3060)**, tylko pozycje z pomiarem: P0-08 ≈ 2–3 h; P1-01 ≈ 3 h; P1-03 ≈ 3–4 h (proxy P100); P1-04 ≈ 18,3 h;
P1-05 ≈ 11,4 h → **≈ 38–40 h bez B3 i ziaren**; P1-06 ≈ 27 h, P1-12 ≈ 22,8 h dodatkowo; SwinUNETR (P0-04) **[N]** do pomiaru.
Przebiegi są sekwencyjne (12 GB VRAM).

---

## 7. Pytania otwarte i rzeczy NIEZNANE

**Do promotora (dr inż. A. Stankiewicz):**

1. Obowiązujący rok i data złożenia pracy oraz obrony (PLAN mówi „Grudzień 2025”, metadane pliku: 2026). Czy raport z 15.06 został złożony i przyjęty?
2. Jedna wspólna praca dwóch autorów czy dwie osobne (PLAN §3 „unikalne rozdziały”)? Kto pisze rozdziały wspólne (1, 2, 3, 6)?
3. Jak liczone jest „min. 50 stron” (z spisami, bibliografią, załącznikami)?
4. Czy natywny 3D SwinUNETR spełnia wymóg (PLAN: „img_size=(96,96) lub pełny B-scan”, opcjonalnie 3D)? Czy RETFound zastępuje opcjonalny MedSAM2?
5. Czy AROI i test cross-device są obowiązkowe, czy wystarczy Spectralis → Cirrus na RETOUCH?
6. Czy wymagany jest wspólny projekt W&B/TensorBoard i struktura repo z §8? Prośba o „Kod do statystyki zmian IRF/SRF” (§10).
7. Wymogi formalne wydziału (streszczenie, oświadczenia, szablon).

**Do Eryka:**

1. nnUNet 2D: wersja, konfiguracja, `fold all` czy 5-fold, czy trening/ocena na dokładnie `splits/{train,val,test}_patients.txt` (56/7/7), wejście (PNG 512×512 czy oryginał).
2. Definicja mIoU/mDice (z tłem?), DSC/IoU per klasa, HD95/ASD (2D px czy 3D), polityka brakujących klas; czy liczby w Tab. 5.1 to test czy val.
3. Pliki: wyniki w formacie `metrics.yaml`, maski predykcji dla 674 przekrojów, logi, checkpointy (U-Net ResNet34), czasy inferencji GPU/CPU i sprzęt, liczba parametrów.
4. Który wiersz CNN jest finalny; kto utrzymuje rozdziały CNN i wspólną tabelę.

**Do zueps / labu:**

1. Gdzie fizycznie leżą checkpointy test19 (nowy), test20 (nowy) i starsze (test11-gold: `experiments\run_2026-05-29_13-59-49\` [N]) po przeniesieniu repo na `E:`; czy dostępne są katalogi `denoised_images`/`edge_map_images`.
2. Czy `model_swinvit.pt` jest pobrany; faktyczne wersje bibliotek; model CPU (dziś w pracy: „Intel Core i5-8600”, artefakty benchmarków zapisują tylko `CPU`) i na której maszynie mierzono CPU.
3. Czy checkpointy z P100 (baza SAM test20, ekspert test22, test23) są dostępne dla zueps.

**Nieznane w repo (do ustalenia przez odpowiedzi powyżej):** termin, status raportu czerwcowego, wspólny/oddzielny charakter pracy,
źródło „trzeciego” test19 (I-03), czy `mit_b3_sam.yaml` był uruchomiony, proweniencja i definicje liczb CNN.

---

## Aneks A — średnie 3-klasowe (tylko IRF, SRF, PED) vs raportowane 4-klasowe (z tłem)

Obliczenia własne z kolumn per klasa `docs/results/all_experiments.csv`. W kodzie raportowane `mIoU`/`mDice` to średnia z 4 klas (z tłem; `octseg/metrics.py`).

| Przebieg | mIoU (raport., 4 kl.) | mIoU 3 kl. | mDice (raport., 4 kl.) | mDSC 3 kl. |
|---|---|---|---|---|
| test10 (B3, 34 ep.) | 0,6844 | 0,5883 | 0,8014 | 0,7398 |
| test11-gold (B2) | 0,7529 | 0,6777 | 0,8521 | 0,8064 |
| test17-standalone (B3, 80 ep.) | 0,7109 | 0,6227 | 0,8224 | 0,7673 |
| test19 czerwiec (`0851b69`) | 0,7029 | 0,6133 | 0,8150 | 0,7581 |
| test19 październik (RTX 3060, `experiments/test19`) | 0,7125 | 0,6258 | 0,8220 | 0,7673 |
| test20 SAM (P100, `c196a76^`) | 0,7035 | 0,6142 | 0,8142 | 0,7572 |
| test20 RETFound LoRA 80 ep. (RTX 3060, `experiments/test20`) | 0,6744 | 0,5764 | 0,7936 | 0,7302 |
| test21 ASAM (P100, `c196a76^`) | 0,7005 | 0,6094 | 0,8127 | 0,7547 |
| test22 hybryda (P100, `c196a76^`) | 0,7233 | 0,6392 | 0,8306 | 0,7783 |
| test22-calibrated (EXP) | 0,7239 | 0,6395 | 0,8310 | 0,7783 |
| test23 RETFound (P100, 25 ep.) | 0,6868 | 0,5931 | 0,8023 | 0,7418 |
| test24 RETFound + ekspert (P100) | 0,7096 | 0,6217 | 0,8211 | 0,7660 |

Dla porównania z CNN (nnU-Net 0,7141 / 0,8332; U-Net ResNet34 0,7446 / 0,8459) potrzebna jest definicja po stronie Eryka [N].

## Aneks B — czasy przebiegów z logów

| Przebieg | GPU | Czas | Źródło |
|---|---|---|---|
| B2, 80 ep. (nowy test19, 2026-10-08/09) | RTX 3060 | 11 h 24 min trening (21:54 → 09:18) + 2 min 52 s ewaluacja; peak VRAM 9374 MB | `experiments/test19/experiment.log` |
| B3, 80 ep. (test17, 2026-06-06/08) | RTX 3060 | 27 h 07 min; 19,5–20 min/epokę | `git show 4657305:experiments/test17/experiment.log` |
| B2, 80 ep. (test18, 2026-06-08) | RTX 3060 | 11 h 34 min; ≈ 8,8 min/epokę | `git show 4657305:experiments/test18/experiment.log` |
| RETFound LoRA + detail, 80 ep. (nowy test20, 2026-10-14/15) | RTX 3060 | ≈ 24 h (18 min/epokę) + 11 min ewaluacja; peak VRAM 5868 MB | `experiments/test20/experiment.log` |
| RETFound nodetail (test21, nieudany) | RTX 3060 | 17,2 min na epokę 1 → ≈ 7,2 h / 25 ep. | `experiments/test21/experiment.log` |
| RETFound frozen (test22, nieudany) | RTX 3060 | 7,2 min na epokę 1 → ≈ 3 h / 25 ep. | `experiments/test22/experiment.log` |
| B2 + SAM, 80 ep. (stary test20) | P100 | 31 h 09 min; ≈ 23,3 min/epokę | `git show c196a76^:experiments/test20/experiment.log` |
| Ekspert B0 60 ep. + sweep + ewaluacja (stary test22) | P100 | 3 h 32 min; ≈ 3,3 min/epokę | `git show c196a76^:experiments/test22/experiment.log` |
| RETFound LoRA, 25 ep. (test23) | P100 | ≈ 1 h/epokę | `EXP` (test23) |
