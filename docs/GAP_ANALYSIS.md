# Analiza luk: co jeszcze trzeba przygotować (praca inżynierska, Student 2 — transformery)

Stan na 2026-12-15, HEAD `c3e351b`. Autor: ThesisGapAnalyst. Analiza tylko do odczytu: zmieniono wyłącznie ten plik
i wpis w `CHANGELOG.md` (`docs/thesis/`, `experiments/`, `octseg/` nie były edytowane).

Numery linii i cytowane dokumenty (`ROADMAP.md`, `EXPERIMENTS.md`, `README.md`, `AGENTS.md`, `METHODS.md`) dotyczą stanu z HEAD `c3e351b`,
sprzed porządkowania dokumentacji (zob. `CHANGELOG.md` [Unreleased]); usunięte pliki odczytać przez `git show c3e351b:<ścieżka>`.
Pozycje o naprawie indeksu/ROADMAP (I-01, I-02, I-26, P0-03) są zrealizowane: `ROADMAP.md` przepisany, a 2026-12-15 numeracja `experiments/` została
uporządkowana chronologicznie (`docs/results/test_numbering.csv`, sekcja „Numbering” w `EXPERIMENTS.md`, przebudowane CSV).

> **Aktualizacja 2026-12-25.** Zamknięte: P0-04 (SwinUNETR 3D = `test32`: mIoU 0,5695 / mDice 0,7009, benchmark zmierzony), P0-03b wraz z I-06 i R-17
> (test26-calibrated oceniony ponownie na RTX 3060, zgodny z zapisem z P100) oraz P2-09 (`docs/source/` jest w git). **Tekst pracy nie jest jeszcze
> poprawiony** (P0-07): nadal zawiera m.in. 71,21 i „wstępną walidację” SwinUNETR; gotowe poprawki: `docs/projects/thesis-worksheet.md`.
> Jedna aktualna lista otwartych zadań: `docs/ROADMAP.md` „Open items”.
>
> **Plan eksperymentów z 2026-12-25 (bez wyników).** Kolejność: porównanie skanerów (P1-02), ablacja 2D (P1-05), eksperci binarni SRF i PED, a Spectralis → Cirrus (P1-01)
> tylko, jeśli zostanie czas. Eksperymenty kończą się z końcem dnia 2026-12-30. Decyzje: `docs/decisions/` 0011–0018; liczby płynu per pacjent: `docs/knowledge/dataset-limits.md`.
>
> **Stan kolejki, 2026-12-25.** Porównanie skanerów (P1-02) jest zrobione, wynik nierozstrzygnięty: średni Dice płynu na pacjenta +0,0175, 95% przedział [−0,0323; +0,0689],
> 7 pacjentów (`docs/EXPERIMENTS.md` „Scanner comparison”).
>
> **Aktualizacja 2026-12-26.** Ablacja 2D kontra 2.5D (P1-05, R-11 = `test33`) jest zrobiona, wynik nierozstrzygnięty: średni Dice płynu na pacjenta, 2D minus 2.5D (test20),
> −0,0304, 95% przedział [−0,0970; +0,0205], 7 pacjentów. Wyniki łączne wskazują w przeciwną stronę (mIoU 0,7203 / mDice 0,8277 wobec 0,7125 / 0,8220), bo dominują w nich
> pacjenci z dużą ilością płynu (`docs/EXPERIMENTS.md` „test33”).
>
> **Trzej eksperci binarni, 2026-12-26 (`test34`).** Zrobione, wynik nierozstrzygnięty: średni Dice płynu na pacjenta, skalibrowani eksperci minus test20,
> −0,0126, 95% przedział [−0,0844; +0,0607], 7 pacjentów. Wynik łączny jest wyższy (mIoU 0,7282 / mDice 0,8324 wobec 0,7132 / 0,8225 przy tym samym czyszczeniu),
> ale nie jest kryterium (`docs/EXPERIMENTS.md` „test34”). Z planu GPU zostaje tylko opcjonalny test Spectralis → Cirrus (P1-01); eksperymenty kończą się
> z końcem dnia 2026-12-30 (ADR 0018).

> **Aktualizacja 2026-12-15 (po renumeracji i potwierdzeniu terminu).** (1) Identyfikatory `testN` w całym dokumencie są już **nowe, chronologiczne**
> (dawny „nowy test19” z RTX 3060 = `test20`, dawny P100-`test20` = `test24`; `test19` = przebieg z czerwca); dawne numery pojawiają się tylko
> przy cytowaniu commitów, logów i katalogów hostów (§5.0). (2) Termin oddania pracy: **grudzień 2026** (potwierdzone przez użytkownika; P0-01 w zakresie
> daty zamknięte) — §6 przeliczono na horyzont ≈ 2 tygodni i jedną kartę RTX 3060; pozycje, które się nie mieszczą, oznaczono „poza zakresem – opisać
> jako ograniczenie”. (3) Dane CNN od Eryka dostarczy użytkownik później (zależność P0, nie blokuje pozostałych prac). (4) Checkpointy P100 leżą na zueps w
> `outputs\p100_models\` (`p100_test20_base` = test24, `p100_test21_base` = test25, `p100_test22_irf_expert` = ekspert test26, `p100_test23_retfound` = test27).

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

1. **SwinUNETR: wynik jest, w pracy go nie ma.** `test32` (3D, 300 epok, RTX 3060): mIoU 0,5695 / mDice 0,7009, wyraźnie poniżej
   SegFormer-B2 (test20: 0,7125 / 0,8220). Praca jest w tym miejscu sprzeczna sama ze sobą:
   zakres (TEX:118) obejmuje SwinUNETR, §4.3.2 (TEX:267) uznaje go za „poza ramy”, a §7.1 (TEX:594) twierdzi „wstępną walidację”.
2. **Tabela porównawcza niekompletna i niewspółmierna.** Brak per klasa / HD95 / ASD / czasu dla nnUNet i U-Net, brak HD95/ASD/czasu
   dla B3, brak wiersza SwinUNETR (wynik: `test32`). Liczby CNN nie mają proweniencji w repo. Raportowane mIoU/mDice to średnie z **4 klas z tłem**, a równanie
   w pracy (TEX:330) deklaruje C=3 — definicja metryk po stronie CNN jest nieznana.
3. **Długość i brakujące części pracy:** 37 stron PDF (treść ≈ 30) wobec minimum 50; brak analizy błędów (failure cases), sekcji
   „kiedy transformer wygrywa/przegrywa z CNN”, opisu środowiska, ograniczeń, przeglądu literatury, załączników, streszczenia.
   Prezentacja (15–20 slajdów) nie istnieje.
4. **Test cross-device Spectralis→Cirrus: brak** (i wymaga zmiany kodu — `SPLIT_DIR` jest zakodowany na stałe).
5. **Integralność dowodów:** kolizja `experiments/test19–22` (commit `c196a76`) rozwiązana 2026-12-15 numeracją chronologiczną
   (`docs/results/test_numbering.csv`); wynik nagłówkowy test26-calibrated (mIoU 0,7239) ma od 2026-12-25 artefakt
   (`experiments/reproduction_rtx3060/test26-calibrated/`), który daje mHD95 72,71 px, a nie 71,21 jak w pracy; Tab. 5.1 miesza post-processing, sprzęt i rozmiar batcha.
6. **Benchmarki:** pomiar RTX 3060 (główna platforma) wykonano 2026-12-17 (B2, ekspert B0, hybryda zmierzona bezpośrednio, RETFound; CPU: B2 i hybryda); Tab. 5.3
   w pracy wymaga jeszcze przebudowy (P0-07): czasy „hybrydy” są tam sumami, nie pomiarami, a liczby CPU są niespójne (8,11 s vs 1,07 s).
   SwinUNETR 3D zmierzony 2026-12-25 (forward 64,0 / pipeline 131,1 ms na B-skan). Niezmierzone: RETFound na CPU zuepsa (próby zbiegły się z awariami
   sterownika GPU; przyczyna nieustalona).
7. **Rygor statystyczny:** jedno ziarno, zbiór testowy = 7 pacjentów (3 Cirrus / 2 Topcon / 2 Spectralis), przedziały ufności na teście tylko dla porównań test26-calibrated z test24 i test20, test33 (2D) z test20 oraz wariantów test34 z test20 i test26-calibrated (wszystkie zawierają 0);
   różnica między test19 (czerwiec) a test20 (październik) (+0,0096 mIoU, częściowo z innego post-processingu) jest większa niż raportowane „zyski” SAM/ASAM
   (względem test20: SAM = test24 −0,0090, ASAM = test25 −0,0120).
8. **Wnioski rozdz. 7 niepoparte lub sprzeczne z danymi:** 2.5D (ablacja `test33` nie potwierdziła korzyści; „Single-slice Baseline (Test 9)” ma `USE_25D = True`),
   B3 „przeucza się” (najlepszy B3 ≈ B2), RETFound „wymaga dłuższego treningu” (jest przebieg 80 epok: gorszy), „najwyższa jakość
   w projekcie” (Test 11-gold wyższy w tej samej tabeli).
9. **Attention maps:** jakościowo, 3 przekroje, jeden model (test18), tylko SegFormer; brak miary ilościowej i porównania z feature
   maps CNN (wymaganie Etapu IV).
10. **Infrastruktura z planu:** brak W&B/TensorBoard, brak konwersji .mhd→NIfTI i formatu nnUNet w repo, AROI nigdy nieużyte, struktura
    repo inna niż §8 planu. **Termin oddania/obrony: grudzień 2026** (potwierdzone 2026-12-15, patrz 1.3; horyzont planu ≈ 2 tygodnie).

Skala: z 56 pozycji macierzy (§2.1–2.7) — 11 ZROBIONE, 20 CZĘŚCIOWO, 3 ODSTĘPSTWO, 14 BRAK, 7 NIEZNANE, 1 NIE SPEŁNIONE (T2 przesunięte z NIEZNANE do CZĘŚCIOWO po potwierdzeniu terminu 2026-12-15, E1 z CZĘŚCIOWO do ZROBIONE 2026-12-25).

Co jest w dobrym stanie: zamrożony podział 56/7/7 stratyfikowany po urządzeniu (zgodny z planem), augmentacje (nadzbiór listy z planu),
metryki DSC/HD95/ASD w kodzie, SegFormer-B2/B3, TTA, mapy uwagi (kod), ekspert IRF + hybryda, RETFound + LoRA, benchmark P100/CPU, testy
jednostkowe, README/METHODS/EXPERIMENTS.

---

## 1. Źródła, metoda, terminy

### 1.1 Źródło główne

`docs/source/plan_pracy_OCT_segmentacja.docx` — „Plan pracy dyplomowej”, 10 stron wg `docProps/app.xml`, sekcje 1–10. Student 2 =
Maksymilian Naskręt: sekcje 3 (podział zadań), 4 (harmonogram), 6 (plan Studenta 2), 9 (kryteria), a także 2 (dane), 7 (narzędzia),
8 (dokumentacja). Cytuję jako `PLAN §N / Etap / pozycja` (docx nie ma stałych numerów stron ani linii). Plik jest śledzony przez git.

### 1.2 Źródła wtórne

PODS (2 s., 22.05.2026); `docs/thesis/plan_projektu.md` (docelowy spis treści); `Maksymilian.tex/.toc/.pdf/.bib`; `docs/ROADMAP.md`,
`EXPERIMENTS.md`, `METHODS.md`, `docs/archive/*`, `README.md`, `CHANGELOG.md`, `AGENTS.md`; CSV; katalogi `experiments/*`; kod `octseg/`;
`docs/INFRASTRUCTURE.md` (dawniej `docs/archive/zueps_host_notes.md`); poprzednie wersje pracy w git (np. `2c3d767`, lista „okres wakacyjny”).

### 1.3 Terminy — termin oddania potwierdzony: grudzień 2026

* PLAN podaje: „Termin I – raport częściowy: 15 czerwca 2025”, „Termin II – praca finalna: Grudzień 2025”, „Poznań, kwiecień 2025” [Z].
* Metadane tego samego pliku (`docProps/core.xml`): `created 2026-04-17`, `modified 2026-05-08`, `lastModifiedBy Agnieszka Stankiewicz`,
  rewizja 5 [Z]. Pierwszy commit repo: 2026-05-03; PODS utworzony 2026-05-22 i mówi „Etap III (19.05–15.06)”; okładka pracy: „Poznań, 2026” [Z].
* Dziś (data repo): 2026-12-15.
* **Rozstrzygnięte 2026-12-15 (potwierdzenie użytkownika):** rok „2025” w treści planu był przeoczeniem; obowiązuje **grudzień 2026**, czyli bieżący
  miesiąc. Dokładny dzień złożenia i obrony nie jest zapisany w repo, więc §6 planuje na **horyzont ≈ 2 tygodni** od 2026-12-15 (do ok. 2026-12-29)
  i jedną kartę RTX 3060 (jeden przebieg naraz).
* Nadal niewyjaśnione (nie zależą od daty): (a) czy termin I (15.06.2026, minął) był rozliczony i czy raport czerwcowy przyjęto (T1, C8, K6); (b) czy
  obowiązuje próg 50 stron i jak jest liczony. Pytania zebrane w §7 (P1-13); **odpowiedzi nie blokują prac** — do czasu odpowiedzi planuję ostrożnie [W]:
  ≥ 50 stron samej treści, jedna wspólna praca.

### 1.4 Zasady raportowania wyników w tym dokumencie

Liczby pochodzą z CSV / `metrics.yaml` / logów. Średnie „3-klasowe” (tylko IRF, SRF, PED) w Aneksie A to moje obliczenia z kolumn
per klasa CSV. Czasy w Aneksie B to różnice znaczników czasu w logach; wartości „≈ … / 25 ep.” w §4 to mnożenie czasu epoki z logu
przez liczbę epok [W].

---

## 2. Macierz wymagań (PLAN, Student 2) → status → dowód

### 2.1 Terminy, ocena, dokumentacja

| ID | Wymaganie (źródło) | Status | Dowód / stan faktyczny | Czego brakuje |
|---|---|---|---|---|
| T1 | Raport częściowy ≥ 15 stron: SegFormer na RETOUCH, porównanie z nnUNet, pierwsze attention maps (PLAN §4 „Kluczowe terminy”, §6 Etap III, §9 „Raport czerwcowy”) | NIEZNANE | W repo nie ma raportu. Jest 2-stronicowy PODS (22.05.2026) i checklista `git show c3e351b:docs/archive/plan.md` (l. 27-29) z trzema niezaznaczonymi pozycjami (opis SegFormera, metodyka 2.5D i percentyli, wyniki ilościowe) [Z]. Bibliografia ma wpisy „Dostęp: 2026-06-14”, wersja TEX z 2026-10-01 mówi „niniejszym raporcie”, a TEX:267 nadal „niniejszego raportu” [Z: `git show 2c3d767:…tex`]; [W] tekst pracy wyewoluował z raportu czerwcowego | Potwierdzić z promotorem, czy raport złożono i przyjęto (termin 15.06.2026 minął; nie blokuje prac); brak dowodu w repo |
| T2 | Praca finalna i obrona w grudniu (PLAN §4, §6 Etap VI) | CZĘŚCIOWO (w toku; termin znany) | Termin: **grudzień 2026** (potwierdzone 2026-12-15, patrz 1.3); praca i eksperymenty w toku, plan na ≈ 2 tygodnie w §6 | Dokładny dzień złożenia i obrony (poda użytkownik); realizacja listy z §6 |
| T3 | Praca ≥ 50 stron, jasna metodologia, poprawne wnioski, działający kod (PLAN §9, wiersz „Praca dyplomowa”) | CZĘŚCIOWO (długość: nie spełnione) | `pdfinfo Maksymilian.pdf`: **37 stron** (kompilacja 2026-11-13). Wg `.toc`: rozdz. 1 s. 5, 2 s. 7, 3 s. 11, 4 s. 15, 5 s. 20, 6 s. 28, 7 s. 32–34, bibliografia s. 35–36 → treść ≈ 30 s. Kod działa i ma testy (`tests/`, CPU) [Z] | ≥ 13 stron (próg liczony od całości) lub ≥ 20 (od samej treści) [W]; sposób liczenia stron NIEZNANY |
| T4 | Prezentacja 15–20 slajdów (PLAN §6 Etap VI) | BRAK | glob `**/*.pptx;*.odp;*prezent*` → 0 plików [Z] | Cała prezentacja |
| T5 | Demonstracja wizualizacji segmentacji z attention maps (PLAN §6 Etap VI) | CZĘŚCIOWO | Artefakty są: `attention_maps/` w `experiments/test20` (RTX 3060), `test24`, `test25` (P100) (bloki 0–15, przekroje 283/331/556), `predictions.png`, `failures/` [Z] | Scenariusz dema i slajdy; `test19/attention_maps` to stare mapy `stage*` (czerwiec), nowe `block*` są w `test20` |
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
| C1 | Model 1 — SegFormer-B2, fine-tuning `nvidia/mit-b2` | ZROBIONE | testy 2–28 (CSV); `experiments/test20` (0,7125 / 0,8220) | — |
| C2 | `in_channels=1`, `num_labels=4` | ODSTĘPSTWO | Wejście 3-kanałowe 2.5D (t−1, t, t+1) (`octseg/dataset.py`), `NUM_LABELS=4` [Z] | Odnotować w rozdz. 3/4 jako świadome rozszerzenie |
| C3 | Model 2 — SegFormer-B3 | CZĘŚCIOWO | Przebiegi: test6/7/8/10/17 (stary pipeline). W pracy tylko test10 (34 epoki, 0,6844 / 0,8014, kolumny per klasa „--”). CSV ma per klasa: test10 DSC 0,7524 / 0,7750 / 0,6921, HD95 43,54 / 114,96 / 82,64; test17-standalone (80 epok) 0,7109 / 0,8224, DSC 0,7461 / 0,7788 / 0,7770 [Z] | B3 nie był trenowany w finalnym pipeline (`base.yaml`); `configs/mit_b3_sam.yaml` bez zapisanego przebiegu [N]; brak czasu/VRAM dla B3 |
| C4 | Trening: AdamW, lr = 6e-5 (poly decay), batch = 8, min. 80 epok | ODSTĘPSTWO | Obecnie lr 5e-5, harmonogram cosinusowy z 15 epokami rozgrzewki (`octseg/train.py:136`), batch 8 × 4 akumulacje (eff. 32), 80 epok, **brak early stopping** w `train.py`. Testy 3–15 zatrzymane wcześniej (29–66 epok; test11-gold = 40), lr 6e-5 tylko w test13–16 [Z: CSV `epochs_logged`, `lr`]. PODS (s. 1): „10 epok LR Warmup” | Praca opisuje „zanik wielomianowy” (TEX:275), nie podaje liczby epok ani early stoppingu; uzasadnić odstępstwa; „min. 80 epok” nie spełnia test11-gold (nagłówkowy w Tab. 5.1). Również RETFound test27, test30 i test31 trenowane po 25 epok (redukcja budżetu GPU; lr 1e-4, cosinus) — poniżej minimum planu, do opisania jako ograniczenie |
| C5 | Analiza attention maps: które obszary B-skanu są diagnostycznie istotne | CZĘŚCIOWO | `octseg/attention_visualizer.py`; Rys. 6.1–6.3: 3 przekroje (331 IRF, 283 SRF, 556 PED), bloki 0/3/6/7/11, z testu 18 [Z] | Tylko jakościowo, 1 przekrój/klasa, tylko SegFormer; brak miary ilościowej; brak map dla RETFound/Swin |
| C6 | Tabela: nnUNet 2D vs B2 vs B3 (DSC per klasa, HD95) | CZĘŚCIOWO | Tab. 5.1 (TEX:363-): mIoU/mDice dla wszystkich; DSC per klasa tylko dla transformerów; HD95/ASD nie ma w tabeli zbiorczej (HD95 tylko w Tab. 5.2); wiersze CNN bez per klasa [Z] | Uzupełnić B2/B3 z CSV i nnUNet z danych Eryka |
| C7 | Wizualizacje: przykłady, gdzie Transformer wygrywa/przegrywa z nnUNet | BRAK | W pracy **nie ma żadnego rysunku predykcji**; `predictions.png` i `failures/` leżą w `experiments/`, nieużyte; brak predykcji nnUNet [Z] | Rysunek porównawczy (B-scan, GT, nnUNet, SegFormer) |
| C8 | Raport częściowy (opis SegFormera, fine-tuning, wyniki walidacyjne, porównanie, pierwsze maps) | NIEZNANE | patrz T1 | — |

### 2.4 Etap IV (PLAN §4, §6 Etap IV)

| ID | Wymaganie | Status | Dowód / stan faktyczny | Czego brakuje |
|---|---|---|---|---|
| E1 | Model 3 — SwinUNETR (MONAI): `feature_size=48`, `in_channels=1`, `out_channels=4`, `img_size=(96,96)` lub pełny B-scan, pretrained Swin-B (ImageNet/MSD) | ZROBIONE 2026-12-25 (wariant 3D) | `test32` (`configs/swin_unetr_3d.yaml`: 3D, `feature_size 48`, ROI 32×160×160, 300 epok, wagi `model_swinvit.pt`; RTX 3060): mIoU 0,5695 / mDice 0,7009, mHD95 97,09 px, mASD 32,49 px, DSC IRF / SRF / PED 0,6474 / 0,6583 / 0,5198; najlepszy val mIoU 0,5817; VRAM treningu 6717 MB. Benchmark: 64,0 / 131,1 ms na B-skan, 6335 MB (`experiments/benchmarks/2026-12-25_15-45-00_bench-swin3d-gpu`) [Z] | Opis wyniku w pracy (P0-07, P0-11). Jedno ziarno (drugi przebieg miał to samo ziarno i identyczne metryki). Wariant 2D z planu: niezaimplementowany (stary kod miał gałąź SwinUNETR tylko w ewaluacji, usuniętą w 2.0.0 — CHANGELOG „… and the SwinUNETR/monai branch”, `experiments/test13/eval.py:88` w git `4657305`; czy była 2D: [N]). Źródło wag (MONAI `model_swinvit.pt`) vs „Swin-B ImageNet/MSD” z planu — udokumentować wybór |
| E2 | MedSAM2 fine-tuning (opcja) | BRAK (opcja) | Tylko `docs/ROADMAP.md:111` jako „post-thesis idea”. Zamiast tego wykonano RETFound-OCT (model fundamentalny) [Z] | [W] potwierdzić z promotorem, że RETFound zastępuje element opcjonalny MedSAM2 |
| E3 | Tabela zbiorcza: nnUNet / UNet S1 / SegFormer-B2 / SegFormer-B3 / SwinUNETR; DSC per klasa, DSC średnie, HD95, ASD, parametry, czas GPU/CPU (PLAN §6, §9 „Wdrożenie”) | CZĘŚCIOWO | Tab. 5.1 + 5.3. B2: mIoU/mDice, DSC per klasa i parametry/czas (P100) są, HD95/ASD tylko fragmentarycznie (Tab. 5.2, tekst), RTX 3060 brak; B3: tylko mIoU/mDice (test10), bez czasu; SwinUNETR: komplet w `test32` i `benchmarks.csv` (bez czasu CPU), w pracy brak; nnUNet/U-Net: mIoU/mDice + liczba par., brak per klasa/HD95/ASD/czasu [Z] | Patrz §4 (R-1, R-2, R-7, R-10) |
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
| X5 | (poza planem) ekspert IRF, trzej eksperci binarni bez bazy (`test34`), SAM/ASAM, filtr 3D, RETFound + LoRA | ZROBIONE, wymaga rzetelnego raportowania | patrz §5 |

### 2.6 Narzędzia, repo, infrastruktura (PLAN §6 Etap I, §7, §8)

| ID | Wymaganie | Status | Dowód / stan faktyczny |
|---|---|---|---|
| N1 | Python 3.10+, PyTorch 2.x, HF Transformers, MONAI | ZROBIONE | `.python-version` 3.13; piny labu: `torch==2.11.0`, `transformers==5.7.0`, `monai==1.6.1` (`experiments/test20/requirements.txt`); faktycznie zainstalowane wersje na zueps [N] (`ROADMAP.md`: „pip freeze … unknown”) |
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
| K1 | Jakość modelu: DSC Transformer ≥ DSC CNN baseline **lub** pogłębiona analiza dlaczego nie | CZĘŚCIOWO (ryzyko) | Tab. 5.1: mDice nnU-Net 0,8332, U-Net ResNet34 0,8459; transformery: test11-gold 0,8521 (stary pipeline, niepowtarzalny na obecnym kodzie), nowsze SegFormer-B2 (test20, test24–test26) 0,8127–0,8310 (test26-calibrated 0,8310 < nnU-Net), trzej eksperci B0 (test34) 0,8324 (też < nnU-Net). Warunek „≥” spełnia tylko test11-gold. Brak sekcji „dlaczego nie”. Definicja mDice po stronie CNN [N] |
| K2 | Kompleksowa tabela CNN vs Transformer: DSC / HD95 / czas / parametry | CZĘŚCIOWO | patrz E3 |
| K3 | Porównanie ≥ 3 architektur transformer-based; analiza attention maps | CZĘŚCIOWO | Wytrenowane i ocenione: SegFormer MiT-B2, MiT-B3 (+ B0 jako ekspert), RETFound ViT-L/16 oraz SwinUNETR 3D (`test32`) → 3 rodziny; SwinUNETR (planowany wprost w §6, w zakresie pracy TEX:118) jeszcze nieopisany w pracy; mapy uwagi tylko SegFormer |
| K4 | Analiza wyników: porównanie ze Studentem 1; kiedy transformery wygrywają/przegrywają | CZĘŚCIOWO / BRAK | patrz E4, C7 |
| K5 | Praca ≥ 50 stron | NIE SPEŁNIONE | patrz T3 |
| K6 | Raport czerwcowy: wyniki SegFormer, porównanie z nnUNet, ≥ 15 stron | NIEZNANE | patrz T1 |

### 2.8 Zobowiązania wtórne (poza planem promotora)

| Źródło | Zobowiązanie | Status | Dowód |
|---|---|---|---|
| PODS s. 2, pkt 4 | Analiza Testu 8 (Tversky na małe cysty) + attention maps | CZĘŚCIOWO | Tversky/High-Recall opisane (test18, §5.2.5, §6.4); w indeksie `test8` to **MiT-B3**, nie „B2 + Tversky + CLAHE” jak w PODS (niejednoznaczna numeracja) |
| PODS s. 2, pkt 4 | SwinUNETR: baseline 2D w MONAI | ODSTĘPSTWO | wykonano wariant 3D (`test32`), patrz E1 |
| PODS s. 2, pkt 4 | Struktura raportu na Overleafie | CZĘŚCIOWO | rozdz. 2 pracy jest bardzo krótki (po jednym akapicie na sekcję) |
| TEX:110-121 „Cel i zakres” | 5 punktów zakresu | CZĘŚCIOWO | nnU-Net: tylko liczba (D11); SwinUNETR: wynik w `test32`, w pracy brak; metryki (DSC, mIoU, HD95): są; mapy uwagi: częściowo |
| TEX:123-125 `1.4 Struktura pracy` | „rozdział szósty zawiera … analizę błędów” | BRAK | §6.2 to analiza nieudanego eksperymentu 13, nie przypadków błędów (patrz §3) |
| Lista „okres wakacyjny” (TEX z 2026-10-01, commit `2c3d767`; usunięta w `dcd2bf3`; odwołanie w `ROADMAP.md:3-4`) | (1) benchmark czasu/VRAM GPU dla transformerów i nnU-Net | CZĘŚCIOWO | P100/CPU i RTX 3060 (2026-12-17: B2, ekspert B0, hybryda, RETFound GPU; B2 i hybryda CPU) zmierzone; SwinUNETR GPU zmierzony 2026-12-25; RETFound CPU (zueps), nnU-Net, B3: brak |
| j.w. | (2) „pozyskanie nowych wolumenów OCT” | poza zakresem | `ROADMAP.md`: „More training data — out of scope” |
| j.w. | (3) SwinUNETR 3D | ZROBIONE (2026-12-25) | `test32` + benchmark (E1) |
| j.w. | (4) ekspert IRF (Test 19) | ZROBIONE (2026-12-16) | test26/28 na P100 (baza test24 / test27); na bazie test19: `test19-expert` (zueps, 2026-12-15, ≈ 5,3 h, najlepszy val mIoU 0,7440), sweep 14 wariantów na val wybrał `replace`, jedna ocena testowa = `test29` (mIoU 0,7142 / mDice 0,8238; P0-10 zamknięte) |
| `ROADMAP.md` „Targets” | IRF IoU > 0,65; IRF Dice > 0,73; mHD95 < 68; liczba regionów IRF → GT; CPU < 500 ms/B-scan; hybryda < 1 s/przekrój | CZĘŚCIOWO | IRF Dice 0,7331 (test26) tak, 0,7224 (test29, baza test19) nie (blisko); IRF IoU 0,5786 (test26) / 0,5655 (test29) nie; mHD95 72,71–74,55 nie (tylko test11-gold 67,31); regiony 5,7 (test26) / 5,6 (test29) vs 8,9 nie; CPU B2 (zueps, 2026-12-17) forward 676 ms, pipeline 4559 ms nie; hybryda GPU 277,5 ms (RTX 3060, zmierzona 2026-12-17) tak, hybryda CPU 5631 ms nie |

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
| 5. Wyniki, s. 20–27 | 5.1 metryki, 5.2 analiza (Tab. 5.1, RETFound, High-Recall), 5.3 zasoby/inferencja (Tab. 5.3) | CZĘŚCIOWO | Brak: 5.1.1 pełnego porównania CNN vs Transformer; 5.1.2 analizy per klasa (jest kolumna, nie ma tekstu); 5.2.1 wizualizacji predykcji; wyników SwinUNETR; rozbicia per urządzenie i przedziału ufności (gotowe do wklejenia w `docs/projects/thesis-worksheet.md`); RTX 3060 w 5.3; czasów nnUNet/B3/Swin |
| 6. Analiza jakościowa, s. 28–31 | 6.1 interpretacja (1 akapit), 6.2 „porażki” (eksperyment 13), 6.3 filtr 3D, 6.4 High-Recall, 6.5 attention (3 rys.) | CZĘŚCIOWO | Brak 6.1 „przypadki, gdzie transformery przewyższają CNN”; brak prawdziwej analizy przypadków błędnych (w `experiments/*/failures/` są top-5 najgorszych przekrojów, nieużyte); brak oceny użyteczności klinicznej poza deklaracjami |
| 7. Podsumowanie, s. 32–34 | 7.1 realizacja celu, 7.2 „Wnioski końcowe”, 7.3 kierunki | CZĘŚCIOWO | Brak sekcji „Ograniczenia” (plan 7.2): 7 pacjentów testowych, jedno ziarno, jeden zbiór, px zamiast mm, 12 GB VRAM. §7.1 zawiera nieprawdziwe twierdzenie o SwinUNETR; §7.3 o RETFound nieaktualny (I-17) |
| Elementy ogólne | Strona tytułowa, spis treści/rysunków/tabel, bibliografia (13 pozycji cytowanych) | CZĘŚCIOWO | Brak streszczenia (PL/EN), wykazu skrótów, załączników (PLAN §6: „Literatura \| Załączniki – kod, konfiguracje”), informacji o dostępności kodu. Wymogi formalne wydziału (streszczenie, oświadczenia, format): [N], poza planem promotora |

### 3.1 Nieaktualne liczby i etykiety w pracy

| Miejsce | W pracy | Stan aktualny w repo |
|---|---|---|
| Tab. 5.1, „Test 19” (TEX:385), §5.2.4, §7.3 | 0,7029 / 0,8150; DSC 0,6958 / 0,8222 / 0,7564 | To przebieg z 2026-06-18 (płaski pipeline; progi 0,30/0,40/0,40, 50 px) = `experiments/test19` (po renumeracji znów jedyny przebieg w tym katalogu). Osobny przebieg z 2026-10-08 (RTX 3060, pakiet `octseg`, progi 0,30/0,80/0,80, 80 px) to **`test20`: 0,7125 / 0,8220**, DSC 0,6914 / 0,8280 / 0,7824, mHD95 72,63 — w pracy nieobecny |
| Tab. 5.1, „Test 24 / 25 / 26 / 27 / 28” (w pracy dawniej „Test 20–24”) | wartości z P100 (SAM, ASAM, hybryda, RETFound, hybryda fundamentalna) | Zgodne z `experiments/test24` … `test28`; numery w pracy zmieniono mechanicznie 2026-12-15 (dawniej kolizja z lab-runami w `test20`–`test22`, I-01). RETFound 80 epok na RTX 3060 = `test21` (0,6744 / 0,7936) |
| Tab. 5.1, „Skalibrowany Test 26” | 0,7239 / 0,8310; mHD95 71,21 | mIoU/mDice potwierdzone; mHD95 **72,71 px**, HD95 IRF / PED 58,13 / 74,81, DSC 0,7319 / 0,8387 / 0,7656 (`experiments/reproduction_rtx3060/test26-calibrated/`, I-06) |
| §5.2.4, §7.3 | RETFound „25 z planowanych 80 epok”, „wymaga dłuższego treningu” | Jest pełny przebieg 80 epok na RTX 3060: mIoU **0,6744**, mDice 0,7936, DSC 0,6767 / 0,7595 / 0,7544 — gorszy od 25 epok (0,6868) (I-17) |
| Tab. 5.3 | Pomiary wyłącznie P100 (+ CPU i5-8600) | RTX 3060: zmierzone 2026-12-17 (R-10; `benchmarks.csv`, `docs/EXPERIMENTS.md` „Benchmarki RTX 3060”); tabela w pracy do przebudowy (P0-07) |
| §5.3.3 (TEX:478) | CPU: forward 8,11 s, pipeline 29,96 s, hybryda 38,09 s; wolumen 25–80 min | Przy pomiarach z 2026-11-13 (używanych w Tab. 5.3): 1,07 s / 6,34 s / (7,68 s = suma); wolumen ≈ 5–16 min (49 × 6,34 s … 128 × 7,68 s) (I-18) |

---

## 4. Brakujące eksperymenty i wyniki

Czasy GPU wyprowadzone z logów (Aneks B) dla **RTX 3060 (zueps)**; „[N]” = brak pomiaru na tej maszynie. Zasada wspólna dla wszystkich
nowych przebiegów: (1) ten sam post-processing (`base.yaml`: 0,30/0,80/0,80, 80 px), (2) zapis statystyk **per przekrój** (nie tylko
agregatów), (3) nazwy przebiegów z identyfikatorem hosta, (4) następny wolny numer to `test35` (numeracja chronologiczna; `git pull` przed startem przebiegu). „dev” = stacja deweloperska (Linux; trening
nie jest tu planowany).

| ID | Brakujący wynik | Wymaganie | Wymagania wstępne | Maszyna / czas | Uwagi |
|---|---|---|---|---|---|
| R-1 | **ZROBIONE 2026-12-25 (`test32` + benchmark; poniżej plan wyjściowy).** **SwinUNETR 3D**: trening, ewaluacja (`evaluate3d`), benchmark (`--volumes 3`) | PLAN §6 Etap IV; §9 K3 | Pobrać `model_swinvit.pt` do `outputs/pretrained/`; smoke `python -m octseg.pipeline --config configs/swin_unetr_3d.yaml --name swin3d-smoke --epochs 2` (wg `ROADMAP.md`: `Peak training VRAM` < 11000 MB, inaczej `SWIN_ROI: [32,128,128]`, potem `SWIN_FEATURE_SIZE: 24` + `SWIN_PRETRAINED: null`) | zueps; czas **[N]** — zmierzyć z smoke runu i ekstrapolować na 300 epok. Alternatywy: P100 16 GB (jeśli 12 GB wymusza mniejszy ROI; z adnotacją o różnicy sprzętu) lub Colab (PLAN §7.2 zaleca go dla SwinUNETR; dostępność [N]) | Wariant 2D z planu niezaimplementowany. Mapy uwagi dla Swin: `attention_visualizer` nie obsługuje (komunikat w starym kodzie: „SwinUNETR attention visualization is not yet supported”) |
| R-2 | Dane CNN: nnUNet 2D, U-Net ResNet34, Attention U-Net — per klasa DSC/IoU, HD95, ASD, parametry, czas GPU/CPU, predykcje testowe, definicja mIoU | PLAN §6 Etap III–IV; §9 K1, K2, K4 | Eryk (lista pytań w §7); **dane dostarczy użytkownik później (ustalenie 2026-12-15) — zależność nieblokująca** | Eryk / użytkownik; 0,5 h prośba + 2–4 h integracja | Bez tego nie da się zrealizować C6, C7, E3, E4, E5 |
| R-3 | **Cross-device Spectralis → Cirrus** | PLAN §6 Etap IV | Zmiana kodu: konfigurowalny split (np. pole konfiguracji zamiast stałego `SPLIT_DIR`) i testy; trening B2 na pacjentach Spectralis z `train` (19 wolumenów × 49 przekrojów) | zueps; trening ≈ 2–3 h [W: zakładam czas epoki ∝ liczbie przekrojów; 8,5 min/epokę dla pełnego `train`] + ewaluacja; kod ≈ 0,5 dnia | Ewaluować na **wszystkich 24 wolumenach Cirrus** (żaden nie był w treningu) i na Spectralis-test jako kontroli; porównać z modelem trenowanym na wszystkich urządzeniach |
| R-4 | **ZROBIONE 2026-12-25** (`docs/results/scanner_comparison_test.md`, `docs/results/scanner_comparison_val.md`; opisowe, bez wniosku o trudności aparatów). Rozbicie wyników per urządzenie (Cirrus/Spectralis/Topcon): skalibrowany test26 kontra test24 (ADR 0016) | PLAN §6 Etap IV (generalizacja); `plan_projektu` 5.1.2 | Macierz pomyłek per pacjent + checkpointy na zueps | zueps; ≈ 0,5 dnia kodu | Test: Cirrus 3, Topcon 2, Spectralis 2 pacjentów — małe n, porównanie tylko opisowe; walidacja w osobnej tabeli; u pacjentów Spectralis w teście brak SRF i PED |
| R-5 | **CZĘŚCIOWO 2026-12-25:** sparowany bootstrap po pacjentach dla test26-calibrated kontra test24: +0,0175 [−0,0323; +0,0689], nierozstrzygnięte; **2026-12-26:** test33 (2D) kontra test20: −0,0304 [−0,0970; +0,0205], oraz skalibrowani eksperci (test34) kontra test20: −0,0126 [−0,0844; +0,0607], oba nierozstrzygnięte. Przedziały ufności i testy istotności | PLAN §9 K1 („pogłębiona analiza”) | Statystyki per przekrój/pacjent z R-4; bootstrap po pacjentach (7 klastrów) i/lub po przekrojach w klastrach | CPU, ≈ 1 dzień | Dla n = 7 dwustronny dokładny test Wilcoxona ma minimalne p = 2/2⁷ = 0,0156 [obliczenie] — wynik istotny tylko przy zgodności wszystkich 7 pacjentów |
| R-6 | Wariancja między ziarnami (≥ 2 dodatkowe ziarna recepty bazowej) | PLAN §9 K1 | `SEED` w configu | zueps; 2 × ≈ 11,4 h | Alternatywa: zadeklarować w „Ograniczeniach”. Różnica test19 (czerwiec) vs test20 (październik) (+0,0096) jest zmieszana ze zmianą post-processingu, więc nie jest czystą miarą wariancji |
| R-7 | SegFormer-B3 w finalnym pipeline (`base.yaml` + `MODEL_NAME: nvidia/mit-b3`), 80 epok | PLAN §6 Model 2; §9 K2 | — | zueps; ≈ 27 h (test17: 19,5–20 min/epokę) | Daje B3 per klasa/HD95/ASD/czas i uczciwe B2 vs B3 (I-15). `mit_b3_sam.yaml` (SAM = 2× koszt) nierealne [W] |
| R-8 | **ZROBIONE 2026-12-17 (`test30`: bez gałęzi detali, mIoU 0,6057 / mDice 0,7333, DSC 0,5480 / 0,7446 / 0,6632; `test31`: zamrożony enkoder, 0,5801 / 0,7125, DSC 0,6106 / 0,5876 / 0,6742; referencja test27 0,6868 / 0,8023; 25 epok każdy, poniżej minimum 80 epok z planu — otwarte: powtórka 80-epokowa ≈ 27 h + 11 h; wyniki nie są zbieżne).** Ablacje RETFound: bez gałęzi detali, zamrożony enkoder (powtórka nieudanych test22/test23) | `EXP` „test30 / test31”; `ROADMAP.md` | Uruchamiać z `E:\python\oct-project`. Notatki zueps: C: wolne ≈ 25,5 GB (E: ≈ 434 GB), a przyczyną crashu test22/23 był pełny C: podczas `torch.save` | zueps; dla budżetu 25 epok (`retfound_lora.yaml`): LoRA ≈ 7,5 h + nodetail ≈ 7,2 h + frozen ≈ 3 h + 3 × 11 min eval ≈ **18,3 h** (`scripts/run_retfound_ablation.sh` zaczyna od powtórki LoRA). Budżet 80 epok: ≈ 24 + 23 + 9,6 h | Referencja powinna być z tej samej maszyny (test21 = 80 epok na RTX 3060; test27 = 25 epok na P100) |
| R-9 | Ekspert IRF + hybryda na bazie **test19** (czerwiec; `ROADMAP.md`: „Test 19: IRF expert + hybrid evaluation”) — **ZROBIONE 2026-12-16 (`test29`; poniżej plan wyjściowy)** | wewn. cel IRF; PLAN (ensemble, Etap V) | `test19-expert` trenuje na zueps (60 ep., start 2026-12-15 16:46); potem sweep 14 wariantów na val i jedna ewaluacja testowa: `python -m octseg.pipeline_hybrid --base-weights experiments\test19\best_model.pth --expert-weights outputs\runs\2026-12-15_16-46-09_test19-expert\best_model.pth --promote` (wynik dostanie `test29`) | zueps; ekspert ≈ 8 min/epokę ≈ 8 h [Z: log `outputs\eval\expert.log`], sweep + test ≈ 0,5–1 h [W] (P100: cały `pipeline_hybrid` = 3 h 32 min) | Dotychczasowe hybrydy (test26/28) mają bazę SAM (test24) z P100 |
| R-10 | **ZROBIONE 2026-12-17, SwinUNETR 3D 2026-12-25 (poza RETFound na CPU — niezmierzone).** **Benchmark na RTX 3060 jako główny**, P100 uzupełniający, CPU opisany | Decyzja Main; PLAN §6 („czas inferencji GPU/CPU”) | Checkpointy: B2 (test19 lub test20), RETFound (test21; test27 w `outputs\p100_models\p100_test23_retfound.pth`), ekspert B0 (`outputs\p100_models\p100_test22_irf_expert.pth` lub z R-9), B3 (R-7; do samej latencji wystarczy losowa inicjalizacja [W]), Swin (R-1). Komendy: `README.md`, `python -m octseg.benchmark --help` | zueps; ≈ 2–3 h + opis | Zmierzyć **hybrydę** bezpośrednio (tryb `hybrid`), nie sumować. Zapisać model CPU i wersje (benchmark.yaml nie zawiera nazwy CPU: `device_name: CPU`). Brak obciążenia GPU podczas pomiaru |
| R-11 | **ZROBIONE 2026-12-26 (`test33`; nierozstrzygnięte: 2D minus 2.5D −0,0304 [−0,0970; +0,0205], jedno ziarno na wariant).** Ablacja 2D vs 2.5D w finalnej recepcie | Teza §7.2 pkt 1 (TEX:600) nadal bez dowodu | Ten sam przekrój powtórzony trzy razy (`NEIGHBOR_OFFSET: 0`), reszta jak w test20 (ADR 0015). Nie `USE_25D: false`: ta ścieżka dokłada obraz odszumiony i mapę krawędzi | zueps; ≈ 11,4 h | PLAN dopuszcza 2D dla SegFormera; Student 1 ma ablację 2D/2.5D dla CNN |
| R-12 | Attention: analiza ilościowa (np. udział masy uwagi w masce GT/RPE) + porównanie z feature maps CNN; więcej niż 3 przekroje | PLAN §6 Etap III–IV; §3 „Rozdz. 4” | Checkpoint B2; dane/checkpoint CNN od Eryka (dostarczy użytkownik później) | zueps / dev; ≈ 1–2 dni | `test20/attention_maps` (RTX 3060) i `test24/attention_maps` (P100) mają bloki 0–15 dla 3 przekrojów; `test19/attention_maps` — stare `stage*` |
| R-13 | Analiza błędów (failure cases) | `plan_projektu` 6.2; PLAN §9 | `failures/` w `experiments/test20`, `test21`, `test24`, `test25`, `test27` (top-5 najgorszych) — istnieją | dev; ≈ 1 dzień (opis + rysunki, po R-2 z porównaniem do nnUNet) | |
| R-14 | Ensemble CNN + Transformer (opcja) | PLAN §6 Etap V | Checkpoint CNN od Eryka (ten sam wejściowy format 512×512) | zueps; kod ≈ 1 dzień + minuty GPU | |
| R-15 | AROI, MedSAM2, multi-task (opcje) | PLAN §6 Etap IV–V | Zgoda promotora | ≥ kilka dni każda [W] | Rekomendacja: nie podejmować przed R-1…R-5 |
| R-16 | Ujednolicona re-ewaluacja kluczowych modeli jednym post-processingiem | Rzetelność Tab. 5.1 | Checkpointy: test19 (`experiments\test19\best_model.pth`), test20 i test21 (RETFound 80 ep.) w `outputs\runs\` na zueps; P100: SAM (test24), ASAM (test25), ekspert (test26), RETFound 25 ep. (test27) — dostępne na zueps w `outputs\p100_models\`; stare (test11-gold) tylko na labie [N] | zueps; B2 ≈ 3 min/model, RETFound ≈ 11 min | Odpowiada na I-05 |
| R-17 | **ZROBIONE 2026-12-25** (`experiments/reproduction_rtx3060/test26-calibrated/`: mHD95 72,71, HD95 IRF 58,13 / PED 74,81, DSC IRF 0,7319; zgodne z P100). Artefakty dla test26-calibrated (lub powtórzenie) | Integralność wyniku nagłówkowego | Baza = `p100_test20_base.pth` (test24), ekspert = `p100_test22_irf_expert.pth` (test26) — oba już na zueps w `outputs\p100_models\` (`calibrated_hybrid.yaml`). Na P100 leży niezatwierdzony `outputs/runs/calibrated_test22_eval/metrics.yaml`: mIoU 0,7239 / mDice 0,8310, ale mHD95 72,69, HD95 IRF 58,05, PED 74,80 (praca: 71,21 / 52,60 / 75,63) | zueps; < 1 h (checkpointy dostępne) | Albo zamienić wynik nagłówkowy na hybrydę z R-9 |

---

## 5. Niespójności (praca ↔ dokumenty ↔ CSV ↔ kod)

### 5.0 (historyczne, ROZWIĄZANE) Stan katalogów `experiments/` po commicie `c196a76` („experiments_sync_test19-22_from_lab_pc”)

Notatki zueps (`docs/INFRASTRUCTURE.md`): rebase z konfliktem AA na `experiments/test20..22` (stare id), rozstrzygnięty `--theirs`;
lokalne przebiegi lab-PC nie były wcześniej w git. Skutek (sprawdzony na plikach i `git show --stat c196a76`) [Z]. Tabela używa **starych** identyfikatorów
z `c196a76`; po renumeracji 2026-12-15: `test19` → `test19` + `test20`, `test20` → `test21` + `test24`, `test21` → `test22` + `test25`, `test22` → `test23` + `test26`,
`test23` → `test27`, `test24` → `test28`, `series_test20-test20.md` → `series_test21-test21.md`:

| Katalog w `c196a76` (stary id) | Nowe pliki (lab PC, RTX 3060, 2026-10) | Pozostałe stare pliki (P100 lub płaski snapshot) |
|---|---|---|
| `test19` | `config.yaml`, `experiment.log`, `metrics.yaml` (0,7125 / 0,8220), `metrics.png`, `predictions.png`, `failures/`, `git.txt` (commit `861adc6`), `requirements.txt`, `splits/`, `src/`, `attention_maps/*_block{0..15}.png` | Snapshot płaskiego pipeline z przebiegu 2026-06-18 (commit `0851b69`): `config.py`, `main.py`, `train.py`, `eval.py`, `README.md`, `plan.md`, `Dokumentacja.md` …, `attention_maps/*_stage*.png` + `GT_OVERLAY/GT_MASK` |
| `test20` | `config.yaml` (RETFound LoRA 80 ep), `experiment.log`, `metrics.yaml` (0,6744 / 0,7936), `metrics.png`, `predictions.png`, `failures/`, `git.txt`, `src/` | `attention_maps/` (z SAM, P100), `requirements.txt`, `splits/` |
| `test21` | `config.yaml` (RETFound **nodetail**), `experiment.log` (**crash** po epoce 1), `git.txt`, `src/` | `metrics.yaml` (0,7005 — ASAM), `metrics.png`, `predictions.png`, `failures/`, `attention_maps/`, `splits/` |
| `test22` | `config.yaml` (RETFound **frozen**), `experiment.log` (**crash** po epoce 1), `git.txt`, `src/` | `metrics.yaml` (0,7233 — hybryda), `predictions.png`, `expert/`, `expert_config.yaml`, `sweep/`, `sweep.yaml`, `splits/` |
| `series_test20-test20.md` | test20 ok; test21, test22 **FAILED** | — |

**Rozwiązanie (2026-12-15):** lab-runy przeniesiono (`git mv`) do `test20`–`test23`, przebiegi czerwcowy i P100 odtworzono z `c196a76^` jako `test19`, `test24`–`test26`
(zawartość plików niezmieniona), P100 `test23`/`test24` → `test27`/`test28`; pełne mapowanie: `docs/results/test_numbering.csv`.
Przyczyna crashu test22/23 (dawniej test21/22 na lab PC): pełny dysk C: podczas `torch.save` (notatki zueps) — log pokazuje `RuntimeError: … inline_container.cc:672 unexpected pos …`.

### 5.1 Lista

| ID | Gdzie | Niespójność | Dowód | Korekta | Prior. |
|---|---|---|---|---|---|
| I-01 | `experiments/test19–22` (stare id) | Kolizja numeracji między hostami (lab PC i P100 numerowały niezależnie); katalogi zmieszane (5.0) | j.w. | **ROZWIĄZANE 2026-12-15:** numeracja chronologiczna niezależna od hosta (`docs/results/test_numbering.csv`): lab-runy w `test20`–`test23`, P100 w `test24`–`test28`; CSV przebudowane (`scripts/build_results_csv.py`) | zamknięte |
| I-02 | `EXP:8,34-37,74,100`; `README.md:24-26`; `AGENTS.md:14,43`; `METHODS.md:58`; `ROADMAP.md` | Indeks i sekcje test19–22 (stan sprzed renumeracji, stare id) opisują stare przebiegi (test19 czerwiec, test20 SAM, test21 ASAM, test22 hybryda); „Only test19 and legacy_root are tracked” nieaktualne (wtedy śledzone: test19–24, benchmarks); `METHODS.md:58` wskazuje `experiments/test19/config.py` jako migawkę raportowanego przebiegu (plik stary, obok nowego `config.yaml`); ROADMAP nie zna nieudanych ablacji ani 80-epokowego RETFound | `EXP:34-37`; zawartość katalogów | **ROZWIĄZANE 2026-12-15:** indeks `EXPERIMENTS.md` i CSV przepisane na numerację chronologiczną (kolumna `record_state` zbędna — każdy id jest unikalny; host/maszyna w `test_numbering.csv`); AGENTS/README/METHODS/ROADMAP zaktualizowane | zamknięte |
| I-03 | `EXP:114-115`; `CHANGELOG` (test24) | „Beats test19 (0.6967/0.8212; SRF), (0.6111/0.7586; PED)”, „mHD95 75.31 → 73.58, mASD 27.24 → 25.42” — baza „test19” z **trzecim** zestawem liczb; sekcja test19 (EXP:74-98) ma 0,6981/0,8222, 0,6082/0,7564, 73,75, 25,62; test20 ma 0,7065/0,8280, 0,6426/0,7824, 72,63, 25,35. Źródło trzeciego zestawu: **NIEZNANE** | `experiments/test20/metrics.yaml`; log czerwcowy (`experiments/test19/experiment.log`) | Usunąć lub oznaczyć źródło | P1 |
| I-04 | `EXP:108` | Progi test24 „IRF 0.35, SRF 0.50, PED 0.40” vs `config.yaml` tego przebiegu: 0,30/0,80/0,80, `MIN_REGION_SIZE 80` (CSV `thr_*` zgodne z configiem) | `experiments/test24/config.yaml` | **ROZWIĄZANE 2026-12-26:** progi w sekcji test24 EXP poprawione do 0,30/0,80/0,80, `MIN_REGION_SIZE` 80 | zamknięte |
| I-05 | Tab. 5.1 | Wiersze mieszają post-processing (test18/test19: 0,30/0,40/0,40, 50 px; test20/test24: 0,30/0,80/0,80, 80 px; test25: 0,25/0,80/0,80, regiony {20,80,80}), sprzęt (RTX 3060 vs P100) i efektywny batch (32 vs 30). Wniosek [W]: baseline o tym samym post-processingu dla SAM/ASAM (test24/25) to **test20 (0,7125 / 0,8220)** (inny sprzęt i batch); względem niego test24 −0,0090 mIoU, test25 −0,0120, a hybryda test26 +0,0108 (zysk pochodzi z eksperta IRF). Claim „SAM poprawia” nie ma współmiernego baseline’u | CSV; `experiments/test2{4,5}/config.yaml` | Kolumna „proweniencja” (data, maszyna, post-proc., batch) + re-ewaluacja (R-16) | P0 |
| I-06 | Tab. 5.1 „Skalibrowany Test 26”; EXP:test26-calibrated | Wynik nagłówkowy 0,7239 / 0,8310 bez `metrics.yaml`/`calibration.yaml`; średnia z podanych IoU klas (0,9757; 0,5786; 0,7225; 0,6174) = 0,7236 ≠ 0,7239 [obliczenie]; EXP wskazywał `experiments/test20/best_model.pth` (poprawiono na lokalizacje z `test_numbering.csv`; `*.pth` nie są commitowane). **Uzupełnienie 2026-12-15:** na P100 jest niezatwierdzony `outputs/runs/calibrated_test22_eval/metrics.yaml` (mIoU 0,7239 / mDice 0,8310, ale mHD95 72,69, HD95 IRF 58,05 / PED 74,80 — inne niż w pracy: 71,21 / 52,60 / 75,63). **ROZWIĄZANE w repo 2026-12-25:** ponowna ocena na RTX 3060 daje 72,71 / 58,13 / 74,81 i IoU klas 0,9758; 0,5771; 0,7223; 0,6203 (średnia 0,7239); wartości per klasa z EXP były kopią nieskalibrowanego test26. EXP i CSV poprawione | `experiments/reproduction_rtx3060/test26-calibrated/metrics.yaml` | W pracy: 71,21 → 72,71 (P0-07) | P0 (tylko tekst pracy) |
| I-07 | TEX:332 i Tab. 5.2 („mHD95 [px]”) vs TEX:403, 497, 603 („mm”); EXP, CHANGELOG | HD95/ASD w px i mm jednocześnie. Kod: `medpy.hd95` bez `voxelspacing` (`octseg/metrics.py:97`) → **piksele na przekroju 512×512 po przeskalowaniu** | `octseg/metrics.py:97` | „mm” → „px” w pracy, EXP, CHANGELOG; zaznaczyć brak skali fizycznej (po przeskalowaniu do 512×512 piksel ma inny rozmiar fizyczny dla każdego urządzenia) | P0 |
| I-08 | TEX:326-330 (równ. 5.2, C=3) vs kod | `mIoU`/`mDice` = średnia z 4 klas z tłem. Sprawdzone: test20 0,7125 = (0,9725 + 0,5284 + 0,7065 + 0,6426)/4; średnia z 3 klas płynu to 0,6258; mDice 0,8220 vs 0,7673 (Aneks A). **Dane Eryka są; definicje identyczne (4 klasy z tłem), brak prowenancji Tab. 5.1 (CLAHE/TTA/1024 px/nnU-Net) i `tabela_wyniki.xlsx`.** | `octseg/metrics.py` (`compute`), CSV, `cnn_vs_transformer.md` §2 | Raportować obie (mIoU3/mDSC3 obok 4-klasowych); poprawić równanie 5.2 | P0 |
| I-09 | TEX:297-299 vs TEX:473-474 | §4.5.2: IRF 0,30, SRF/PED 0,40, region < 50 px; §5.3.2: IRF 0,30, SRF 0,80, PED 0,80, 20–80 px. Bieżący `base.yaml`: 0,30/0,80/0,80, 80 px | `ROADMAP.md` („the thesis must state the values that produced its numbers”) | Jedna spójna tabela parametrów per przebieg | P0 |
| I-10 | TEX:212 | „Reprezentacja wielomodalna: mapy krawędzi + obrazy odszumione” — w kodzie `if USE_25D … elif USE_MULTIMODAL` (`octseg/dataset.py`), a wszystkie wiersze transformerowe Tab. 5.1 poza Testem 14 mają `USE_25D: true` (CSV `use_25d`) → dla nich gałąź wielomodalna **nie jest używana** | `octseg/dataset.py`; configi | Usunąć/zawęzić do Testu 14 (`USE_25D = False`) | P0 |
| I-11 | TEX:275 | „zanikanie wielomianowe” vs kod: cosinus z rozgrzewką (`octseg/train.py:136`, `METHODS.md:26`); plan: poly | j.w. | Poprawić; dodać „80 epok”, „bez early stopping (nowy pipeline)”, „wcześniejsze testy z early stopping” | P0 |
| I-12 | CSV `epochs_logged` vs PLAN „min. 80 epok” | Test11-gold (Tab. 5.1, „model optymalny”) trenowany 40 epok (early stopping, najlepsza walidacja w epoce 30); testy 3–15 wcześnie zatrzymane | CSV | Odnotować; ewentualnie powtórzyć (≈ 11,4 h) | P1 |
| I-13 | TEX:118, 267, 594 | SwinUNETR: w zakresie / „poza ramy niniejszego raportu” (relikt słownictwa raportu czerwcowego) / „wstępna walidacja”. Od 2026-12-25 jest pełny przebieg i ocena testowa (`test32`). Ponadto `c3e351b:docs/archive/plan.md` (l. 39-40): „SwinUNETR Review … overfitting (Test 10)” — test10 to **SegFormer-B3** | CSV (`test32`) | Zastąpić „poza ramy” i „wstępną walidację” wynikiem `test32` | P0 |
| I-14 | TEX:362, 484 (mDice 0,8521 „model optymalny”) vs TEX:603 („najwyższa jakość w projekcie: 0,7239 / 0,8310”) | Dwa różne „najlepsze” modele w jednej pracy; Tab. 5.1: Test 11-gold 0,7529 / 0,8521 > 0,7239 / 0,8310. EXP: „definitive empirical record” | Tab. 5.1 | Jedna kwalifikowana definicja („najlepszy powtarzalny w bieżącym pipeline” vs „najlepszy ogółem”) | P0 |
| I-15 | TEX:359 | „spadek metryk na zbiorze walidacyjnym o ponad 5 %” (B3 vs B2): CSV: najlepsza walidacja test10 (B3) 0,7453 vs test9 0,7497, test11-gold 0,743 — brak spadku; spadek 0,057–0,069 mIoU dotyczy **testu**. Najlepszy B3 (test17-standalone, 80 epok): 0,7109 / 0,8224, DSC 0,7461 / 0,7788 / 0,7770 ≈ B2 (test20 0,7125 / 0,8220); mDSC3 obu = 0,7673 (Aneks A) | CSV | Przeformułować; R-7 | P1 |
| I-16 | Tab. 5.1 „Single-slice Baseline (Test 9)”; TEX:493 „2.5D w Teście 12”; TEX:600 | Test9 ma `USE_25D = True` (`git show 4657305:experiments/test9/config.py` l. 16); 2.5D było już w test7 (l. 16) i w PODS z 22.05. Ablację izolującą 2.5D wykonano dopiero 2026-12-26 (`test33`, nierozstrzygnięta; w Tab. 5.1 jedyny wiersz bez 2.5D to test14 `USE_25D = False`, różniący się też stratą i augmentacjami) | git `4657305`; PODS s. 1 | Poprawić etykietę/opis; R-11 | P0 |
| I-17 | TEX:610 | „Pełna ocena wymaga dłuższego treningu (25 z planowanych 80 epok)” vs test21 (80 epok): 0,6744 < 0,6868 (test27, 25 epok). Wybór checkpointu: val 0,7151 (ep. 56) vs test 0,6744; val liczone potokiem `argmax` (`METHODS.md` §2), test — TTA + progi, więc luka val–test nie jest czystą miarą generalizacji | CSV; `experiments/test21` | Zaktualizować wniosek | P0 |
| I-18 | TEX:456 vs TEX:478 | Tab. 5.3 (stopka): CPU 1068,39 / 6338,71 / 7676,00 ms (pomiar 2026-11-13); §5.3.3: 8,11 s / 29,96 s / 38,09 s i „25–80 minut” (pomiar 2026-11-03 pod obciążeniem) | `benchmarks.csv` | Jedne liczby; wolumen ≈ 5–16 min [obliczenie] | P0 |
| I-19 | Tab. 5.3 (TEX:433-457) | „Hybryda”: 51,16 ms, 336,13 ms, 7676,00 ms i VRAM 931,3 MB to sumy/kopie pomiarów B2 i B0 (39,89 + 11,27; 262,00 + 74,13; 6338,71 + 1337,28), nie pomiar hybrydy. Pomiar hybrydy: 2026-11-03 (pod obciążeniem): 890,43 ms GPU, 38 088 ms CPU; **2026-12-17 (RTX 3060, bezczynny): 277,53 ms GPU, 5630,87 ms CPU** | `benchmarks.csv` | R-10 (zmierzone; do wpisania w Tab. 5.3, P0-07) | P0 |
| I-20 | TEX:480 | „RTX 3060/4060 (≥ 6 GB): wolumen < 45 s” — brak pomiaru na tych GPU; wynik z ekstrapolacji P100 | `benchmarks.csv`: RTX 3060 zmierzona 2026-12-17 (pipeline 201,71 ms/przekrój dla B2) — przepisać twierdzenie na pomiar | R-10 | P0 |
| I-21 | TEX:505 i 4.6 vs podpisy rysunków | Tekst: „na etapach 6 i 7” / „indeksy 6 lub 7”; podpisy poprawnie „Blok” (indeksy bloków enkodera 0–15) | `METHODS.md` §5 | „etapach” → „blokach” | P1 |
| I-22 | Tab. 5.3 | Znacznik `‡` w stopce bez odnośnika w tabeli; kolumna FPS = 1000/forward (nie potok), w tekście FPS potoku (2,98; 0,86) | TEX:433-457 | Opisać definicję FPS, naprawić przypis | P2 |
| I-23 | `bibliografia.bib` | `foret2021sam`, `kwon2021asam` niecytowane, choć SAM/ASAM są w Tab. 5.1; Vaswani 2017 i Tang 2022 (lista PLAN) brak; `ronneberger2015unet`: „Philipp arms Fischer”; wpis `hatamizadeh2022swinunetr` ma tytuł „Swin UNETR…” i dane WACV 2022 s. 574–584 — [W] to dane UNETR, zweryfikować; źródła rysunków 2.1/2.2/4.1: Medium i dokumentacja HF; Rys. 2.2 i 4.1 to ten sam plik `segformer-schema.png` | `bibliografia.bib`; analiza `\cite` (13 kluczy użytych) | Uzupełnić/poprawić; dodać opis SAM/ASAM w rozdz. 4 | P1 |
| I-24 | PLAN, `c3e351b:docs/archive/plan.md`, PODS | Daty 2025 w treści planu vs metadane/commity 2026; `plan.md`: „Deadline 15.06.2025”, „29.05.2025”; PODS i repo: 2026 | 1.3 | **ROZWIĄZANE 2026-12-15:** obowiązuje 2026 (termin: grudzień 2026); daty „2025” w planie i `plan.md` to przeoczenia — odnotować w errata (P2-07) | zamknięte |
| I-25 | `c3e351b:docs/archive/plan.md` (l. 15-16) | „Test 16 … 0.7621 mIoU (epoch 37)” (val) vs indeks 0,7037 / standalone 0,7122; „Test 17 ACTIVE” (zakończony; ewaluacja zakończona błędem `UnboundLocalError`, standalone 0,7109); „Finalize comparison table” niezaznaczone od maja | CSV | Zarchiwizowane — dopisać adnotację w ROADMAP | P2 |
| I-26 | `ROADMAP.md` „Vacation plan status” (l. 11-19) | „Test19 IRF expert + hybrid — pending”, „RETFound no-detail/frozen — pending”: brak informacji o wykonanych hybrydach P100 (baza SAM), o nieudanych ablacjach i o przebiegu 80 epok RETFound; „okres wakacyjny” nie występuje już w `Maksymilian.tex` (usunięte w `dcd2bf3`) | `git log -S"okres wakacyjny"` | **ZROBIONE 2026-12-15:** ROADMAP przepisany (nieudane ablacje test22/test23, RETFound 80 ep. = test21) | zamknięte |
| I-27 | Rozdz. 4/5 vs niezmienniki projektu | Brak w pracy: polityki HD95 (`skip` w tabelach vs `penalty100` w walidacji), jawnego „Boundary Loss pominięty z powodu niestabilności”, wygładzania Laplace’a i capu tła 0,2, liczby epok (80) | `METHODS.md:53`, `config`; TEX | Dopisać do §4.5.1/§5.1 | P0 |
| I-28 | Tab. 5.1 (wiersze CNN) i Tab. 5.3 | Liczby CNN (0,7446, 0,7141 itd.; 24,44 i 31,17 mln par.) bez źródła w repo; nie wiadomo, czy zbiór testowy i definicja metryk są te same | `grep` 0,7141/0,7446 → tylko TEX | R-2 | P0 |
| I-29 | PODS vs indeks | PODS: „Test 8: B2 + Tversky + CLAHE”, a B3 „spadek do 0,7080”; indeks: test8 = MiT-B3, 0,7080 | EXP:23; CSV | Odnotować w errata | P2 |
| I-30 | TEX drobne | Literówki: TEX:131 „trójwymiarowe”, §6.5.3 „wewnątrzsiatkowkowym”; kolory klas na Rys. 3.1 (SRF zielony, PED niebieski) różnią się od schematu UI z PLAN §5 (SRF niebieski, PED zielony) — istotne tylko przy wspólnej pracy | TEX; PLAN §5 Etap IV | Poprawić | P2 |

### 5.2 Co nowe przebiegi z zueps zmieniają w narracji pracy

* **SAM/ASAM:** przy tym samym post-processingu (0,30/0,80/0,80, 80 px) test20 (0,7125 / 0,8220) jest wyższy niż test24-SAM (0,7035 / 0,8142)
  i test25-ASAM (0,7005 / 0,8127). Zysk SAM/ASAM względem baseline’u o tym samym post-processingu nie jest potwierdzony [Z: CSV]. test19 (0,7029)
  miał inny post-processing (0,30/0,40/0,40, 50 px), więc dotychczasowe „SAM poprawia” opierało się na niewspółmiernym baseline’ie. Zastrzeżenie [W]:
  test20 był liczony na RTX 3060 (batch 8 × 4 = 32), SAM/ASAM na P100 (10 × 3 = 30), więc porównanie nadal nie jest idealne.
* **Hybryda z ekspertem IRF:** względem test20 daje +0,0108 mIoU (test26 0,7233) i IRF Dice 0,6914 → 0,7331, ale wykorzystuje bazę SAM (test24) z P100;
  na bazie test19 oceniona: `test29` (zueps, wariant `replace`) daje mIoU 0,7142 / mDice 0,8238, względem ponownej oceny bazy (0,7058 / 0,8169) +0,0084 / +0,0069,
  IRF Dice 0,7224 (raportowany test19: 0,6958), ale mHD95 74,55 (baza 72,517) i poniżej test26 (0,7233 / 0,8306); cele IRF IoU > 0,65, IRF Dice > 0,73, mHD95 < 68 niespełnione (R-9).
* **RETFound:** pełny przebieg 80 epok (0,6744 / 0,7936) jest gorszy niż przerwany po 25 epokach (test21 vs test27: 0,6868 / 0,8023) — teza „dłuższy trening pomoże”
  (TEX:610) nie ma poparcia w tej konfiguracji. Ablacje (R-8, `test30`/`test31`, RTX 3060, 25 epok): bez gałęzi detali 0,6057 / 0,7333, zamrożony enkoder 0,5801 / 0,7125 — oba poniżej test27 (0,6868 / 0,8023; P100, inny harmonogram LR); różnice per klasa: zamrożony enkoder ma wyższe DSC IRF (0,6106 vs 0,5480), ale niższe SRF (0,5876 vs 0,7446). Jedno ziarno, walidacja ±0,03 mIoU; test30/test31 (25 epok) są poniżej minimum 80 epok z planu promotora (lr 1e-4, cosinus zamiast lr 6e-5 + zanik wielomianowy) — nie traktować jako zbieżnych wyników.
* **Rozrzut:** różnice między przebiegami rzędu ≤ 0,01 mIoU (SAM, ASAM, RETFound 25 vs 80 ep., B2 vs B3) nie są odróżnialne od szumu przy jednym ziarnie
  i 7 pacjentach testowych; wnioski w pracy powinny być sformułowane ostrożnie albo poparte R-5/R-6.

---

## 6. Priorytetyzowana lista TODO (horyzont ≈ 2 tygodnie: 2026-12-15 → ok. 2026-12-29)

Estymaty wysiłku (dni robocze) są moje [W]; czasy GPU pochodzą z logów (Aneks B). „Agent” = szablony z `.omp/agents/`;
maszyna treningowa = **zueps (RTX 3060)**, dostęp `ssh student@zueps` (Tailscale, klucz).

**Przeliczenie po potwierdzeniu terminu (2026-12-15).** Termin oddania: grudzień 2026 (P0-01 w zakresie daty zamknięte). Przy jednej karcie
(jeden przebieg naraz, 12 GB) wąskim gardłem jest pisanie pracy (K5: ≥ 50 stron, dziś 37), a nie czas GPU. Podział: **P0** — musi się zmieścić w horyzoncie;
**P1** — w podanej kolejności, jeśli starczy czasu i GPU; **P2** — poza zakresem horyzontu: opisać w pracy jako ograniczenie (albo opcja po obronie).
Dane CNN od Eryka dotarły (2026-12-15; `docs/results/cnn_vs_transformer.md`, `docs/results/cnn_eryk_experiments.csv`, `docs/source/eryk_experiments/`);
brakuje proweniencji wierszy CNN w Tab. 5.1 (patrz §7 „Do zapytania Eryka”) — wiersze CNN w Tab. 5.1 zostają z adnotacją o braku proweniencji. Przeniesione między poziomami: P1-03 → P0-10, P1-07 → P0-12, P1-09 → P0-11, P2-06 → P0-13; P1-06 i P1-12 → P2 (poza zakresem).

### Kolejka GPU na zueps (jeden przebieg naraz)

| Krok | Zadanie | Czas GPU | Uwagi |
|---|---|---|---|
| 0 | `test19-expert`, 60 ep. — **ZROBIONE** 2026-12-15 16:46 – 22:04 | ≈ 5,3 h [Z] | — |
| 1 | Sweep 14 wariantów na val + jedna ewaluacja testowa (P0-10) → wynik jako `test29` — **ZROBIONE** 2026-12-16 | sweep ≈ 10 min, test ≈ 5 min [Z: logi] | — |
| 2 | Benchmark RTX 3060 na bezczynnym GPU, z pomiarem hybrydy (P0-08) — **ZROBIONE** 2026-12-17, SwinUNETR 3D 2026-12-25 (poza RETFound CPU) | ≈ 2–3 h | przed każdym długim treningiem |
| 2a | Reprodukcja test26 / test28 / test29 na RTX 3060 z `outputs\p100_models\` (`experiments/reproduction_rtx3060/`) — **ZROBIONE** 2026-12-17: mIoU/mDice identyczne z zapisami z P100 (test26 0,7233 / 0,8306; test28 0,7096 / 0,8211; test29 0,7142 / 0,8238) | < 1 h | wynik: sprzęt treningowy nie zmienia liczb ewaluacji |
| 3 | SwinUNETR 3D (P0-04) — **ZROBIONE** 2026-12-20 (`test32`, pełne 300 epok) | 6 h 21 min i 15 h 46 min (dwa przebiegi tej samej konfiguracji) | harmonogramu nie skrócono |
| 4 | Artefakty test26-calibrated na checkpointach z `outputs\p100_models\` (P0-03b) — **ZROBIONE** 2026-12-25 | ≈ 5 min [Z: log] | — |
| 5 | Ablacje RETFound: nodetail + frozen (P1-04) — **ZROBIONE** 2026-12-17 (`test30`, `test31`; 25 epok) | ≈ 18,3 h | z `E:\python\oct-project` (dysk C: był pełny) |
| 6 | Porównanie skanerów: skalibrowany test26 kontra test24 (P1-02) — **ZROBIONE** 2026-12-25 | minuty | bez treningu; wynik nierozstrzygnięty |
| 7 | Ablacja 2D vs 2.5D (P1-05) — **ZROBIONE** 2026-12-26 (`test33`) | 12 h 17 min [Z: log] | wynik nierozstrzygnięty |
| 8 | Eksperci binarni SRF i PED, po 60 epok (ADR 0013), potem kalibracja i ocena — **ZROBIONE** 2026-12-26 (`test34`) | 3 h 21 min i 3 h 19 min trening, ≈ 20 min kalibracja i ocena [Z: logi] | wynik nierozstrzygnięty |
| 9 | Cross-device Spectralis → Cirrus (P1-01) | ≈ 3 h | tylko, jeśli zostanie czas do 2026-12-30; po zmianie kodu (konfigurowalny split) |
| – | B3 w finalnym pipeline, dodatkowe ziarna, reprodukcja test11-gold (P1-06, P1-12, P2-08) | ≈ 61 h | **poza zakresem** — opisać jako ograniczenia |

### P0 — musi się zmieścić w horyzoncie (blokujące lub krytyczne)

| ID | Zadanie | Powód | Wysiłek | Kto / gdzie | Zależności |
|---|---|---|---|---|---|
| P0-01 | **ZAMKNIĘTE 2026-12-15:** termin oddania = grudzień 2026 (potwierdzone przez użytkownika). Pozostałe pytania do promotora → P1-13 | 1.3; T2; I-24 | — | — | — |
| P0-02 | **ZROBIONE 2026-12-25** (`requirements-lab-freeze.txt`, kopia checkpointów poza labem; model CPU: i5-11400). Inwentaryzacja zueps: checkpointy P100 są już w `outputs\p100_models\` (test24, test25, ekspert test26, test27). Do sprawdzenia: `best_model.pth` przebiegów lab (test20 `2026-10-08_21-54-27`, test21 `2026-10-14_15-33-33`), baza test19 `experiments\test19\best_model.pth`; wolne miejsce na `E:`; katalogi `denoised_images`/`edge_map_images`; `pip freeze > requirements-lab-freeze.txt`; model CPU; kopia checkpointów poza labem | Odblokowuje R-1, R-4, R-8…R-11, R-16 | 0,25 d | `ml-training-engineer` (SSH) | — |
| P0-03 | **ZROBIONE 2026-12-15:** naprawa dowodów — kolizja test19–22 rozwiązana (renumeracja chronologiczna, `test_numbering.csv`), indeks EXP/README/AGENTS/METHODS/ROADMAP/CSV przepisane (I-01, I-02, I-26). Zostaje „trzeci test19” (I-03, P1) | Integralność wyników pracy | — | Main (wykonane) | — |
| P0-03b | **ZAMKNIĘTE 2026-12-25:** ponowna ewaluacja na RTX 3060 potwierdza zapis z P100 (mHD95 72,71 wobec 72,69); 71,21 nie ma pokrycia, EXP i CSV poprawione, praca jeszcze nie (P0-07). Artefakty dla test26-calibrated (I-06/R-17): ponowna kalibracja/ewaluacja na checkpointach z `outputs\p100_models\` albo zamiana wyniku nagłówkowego na hybrydę z P0-10; wyjaśnić rozbieżność mHD95 (72,69 na P100 vs 71,21 w pracy) | Integralność wyniku nagłówkowego | 0,25 d + < 1 h GPU | `ml-training-engineer`; zueps | P0-02 |
| P0-04 | **ZAMKNIĘTE 2026-12-25 (`test32`, 300 epok, benchmark); opis w rozdz. 4.3.2/5/6 pracy pozostaje w P0-07/P0-11.** **SwinUNETR**: pobrać wagi, smoke 2 epoki, zmierzyć czas epoki, ustalić limit epok (budżet ≈ 48 h GPU [W]), pełny trening, `evaluate3d`, benchmark; rozdz. 4.3.2/5/6. Jeśli smoke nie mieści się w 11 GB (ROI/`feature_size` wg `ROADMAP.md`) albo czas epoki przekracza budżet → skrócony harmonogram opisany w pracy; brak wyniku = jawne ograniczenie, nie „wstępna walidacja” | PLAN Etap IV, §9 K3; I-13 | 0,5 d zaangażowania + czas GPU **[N]** do pomiaru | `ml-training-engineer`; zueps | P0-02, P0-10, P0-08 (GPU: benchmark przed treningiem) |
| P0-05 | Dane od Eryka (R-2) i integracja: tabela zbiorcza, ujednolicona definicja metryk. **Dane są (2026-12-15); brak prowenancji Tab. 5.1 (CLAHE/TTA/1024 px/nnU-Net) i `tabela_wyniki.xlsx` — pytania w §7** | PLAN §9 K1, K2, K4; I-08, I-28 | 0,5 h + 0,5 d (po dostawie) | Maksymilian ↔ Eryk (przez użytkownika); `segmentation-eval-specialist` | — |
| P0-06 | Ujednolicić metryki (dane są; brak prowenancji Tab. 5.1): raportować mIoU3/mDSC3 obok 4-klasowych; poprawić równ. 5.2 lub kod; opisać HD95 (px, `skip`), zdefiniować ASD | I-07, I-08, I-27 | 0,5 d | `segmentation-eval-specialist` + `thesis-and-docs-specialist` | definicja CNN potwierdzona (4 klasy z tłem, HD95/ASD 2D w px); brak prowenancji Tab. 5.1 (P0-05) |
| P0-07 | Naprawić twierdzenia i liczby w pracy: I-07…I-21, I-27 (jednostki, progi, wielomodalność, LR/epoki, SwinUNETR, „najlepszy model”, Test 9/2.5D, RETFound 80 ep. = test21, CPU, hybryda, RTX 3060/4060). Numery testów w pracy przenumerowano mechanicznie 2026-12-15 | Wiarygodność wniosków | 1–1,5 d | `thesis-and-docs-specialist` | P0-06 |
| P0-08 | **ZROBIONE 2026-12-17, SwinUNETR 3D 2026-12-25 (RETFound CPU niezmierzone); Tab. 5.3 w pracy do przebudowy w P0-07.** Benchmark RTX 3060 jako główny + P100 uzupełniający; zmierzona hybryda (po P0-10); Tab. 5.3 do przebudowy. Uruchomić na **bezczynnym GPU** zaraz po P0-10, przed długimi treningami | Decyzja Main; I-18…I-20 | 0,5 d + 2–3 h GPU | `ml-training-engineer`; zueps | P0-02, P0-10 |
| P0-09 | Bezpieczeństwo: odwołać/przenieść do credential helpera token GitHub (PAT) w URL `origin` na zueps (notatki zueps) | Sekret w plaintext | 0,1 d | Maksymilian | — |
| P0-10 | **ZROBIONE 2026-12-16 (`test29`, `replace`; mIoU 0,7142 / mDice 0,8238; cele ROADMAP niespełnione).** Ekspert IRF + hybryda na bazie test19 (dawniej P1-03; R-9): `test19-expert` trenuje (koniec ≈ 2026-12-16 00:50) → sweep 14 wariantów na val → jedna ewaluacja testowa (`pipeline_hybrid --base-weights experiments\test19\best_model.pth --expert-weights outputs\runs\2026-12-15_16-46-09_test19-expert\best_model.pth --promote`) → wynik jako `test29`; decyzję wpisać do `configs/hybrid.yaml` (`HYBRID_*`) i ROADMAP | Porównywalność z hybrydą na bazie SAM (test26) | 0,5 d + ≈ 0,5–1 h GPU [W] | `ml-training-engineer`; zueps | koniec treningu eksperta |
| P0-11 | Rozbudowa pracy do ≥ 50 stron (dawniej P1-09): przegląd literatury, SegFormer/Swin/MAE/LoRA/SAM w rozdz. 2–4, środowisko i implementacja, ograniczenia (w tym pozycje „poza zakresem” z P2), załączniki (konfiguracje, polecenia, `test_numbering.csv`), streszczenie. **Ścieżka krytyczna pisania** — pisać równolegle z przebiegami GPU | PLAN §9; §3; K5 | 4–6 d (rozłożone) | `thesis-and-docs-specialist`, `ml-research-scout` (literatura) | P0-07 |
| P0-12 | Analiza błędów + rysunki predykcji (B-scan, GT, predykcja) + „kiedy transformer wygrywa/przegrywa” (dawniej P1-07; R-13, C7, E4) z `predictions.png`/`failures/` istniejących przebiegów; porównanie z nnUNet po dostawie danych (P0-05) | PLAN §9 K4; `plan_projektu` 5.2.1, 6.1, 6.2 | 2 d | `interpretability-and-viz-specialist` + `thesis-and-docs-specialist` | P0-05 (tylko część porównawcza) |
| P0-13 | Wymogi formalne wydziału: streszczenie PL/EN, oświadczenia, szablon, format (dawniej P2-06) [N] — blokują złożenie; wymagania poda użytkownik | Złożenie pracy | 0,5–1 d | Maksymilian | — |

Suma wysiłku P0 ≈ 11–12 dni roboczych [W] przy ≈ 10 dniach roboczych w horyzoncie: część pracy idzie równolegle do przebiegów GPU i agentów, ale to P0-11 jest
ścieżką krytyczną; jeśli się nie mieści, ciąć zakres P0-12 i P0-04 (skrócony harmonogram), nie P0-06/P0-07.

### P1 — w kolejności, jeśli starczy czasu i GPU

| ID | Zadanie | Powód | Wysiłek | Kto / gdzie | Zależności |
|---|---|---|---|---|---|
| P1-01 | Cross-device Spectralis → Cirrus (R-3) | PLAN Etap IV | 1 d kod/analiza + ≈ 3 h GPU | `ml-training-engineer` + `segmentation-eval-specialist`; zueps | P0-02 |
| P1-02 | **ZROBIONE 2026-12-25** (`docs/EXPERIMENTS.md` „Scanner comparison”; wynik nierozstrzygnięty; wklejenie do pracy w P0-07; ta sama ocena dla ablacji 2D i ekspertów jest w `test33` i `test34`). Ewaluacja per urządzenie, opisowa (R-4, ADR 0016), oraz Dice płynu per pacjent ze sparowanym bootstrapem (R-5, ADR 0014) | PLAN §9 K1; rygor | 1,5 d + minuty GPU | `segmentation-eval-specialist`; zueps | P0-02 |
| P1-04 | **ZROBIONE 2026-12-17 (test30, test31; 25 epok — otwarte: 80 epok wg planu).** Ablacje RETFound (R-8), z `E:` — rerun test22/test23 | Zamknięcie planu EXP | 0,25 d + ≈ 18,3 h GPU | `ml-training-engineer`; zueps | P0-04 (GPU) |
| P1-05 | **ZROBIONE 2026-12-26 (`test33`; wynik nierozstrzygnięty; wklejenie do pracy w P0-07).** Ablacja 2D vs 2.5D (R-11); tezę §7.2 pkt 1 zastąpić opisem wyniku | Teza §7.2 pkt 1 | 0,25 d + ≈ 11,4 h GPU | `ml-training-engineer`; zueps | P1-04 |
| P1-08 | Attention: analiza ilościowa + feature maps CNN (R-12); część CNN po dostawie danych | PLAN Etap III–IV | 1–2 d | `interpretability-and-viz-specialist` | P0-05 |
| P1-10 | Bibliografia (I-23): Vaswani, Tang 2022, cytowania SAM/ASAM, przegląd RETOUCH/Lee 2022; poprawić wpisy | PLAN §6 Etap I | 0,5 d | `ml-research-scout` | — |
| P1-11 | Prezentacja 15–20 slajdów + scenariusz dema (attention maps) | PLAN §6 Etap VI | 1–1,5 d | `thesis-and-docs-specialist` | P0-12, P1-08 |
| P1-13 | Pytania do promotora (jedna vs dwie prace, liczenie 50 stron, status raportu czerwcowego, RETFound ≙ MedSAM2, AROI/cross-device obowiązkowe?, W&B i struktura repo, kod statystyk IRF/SRF z PLAN §10, dokładny dzień złożenia i obrony); **wysłać dziś, odpowiedź nie blokuje prac** | 1.3; T1–T8; N5, N7 | 1 h + oczekiwanie | Maksymilian (lista w §7) | — |

### P2 — poza zakresem horyzontu: opisać jako ograniczenie (lub opcja po obronie)

| ID | Zadanie | Decyzja / sposób opisu w pracy | Wysiłek |
|---|---|---|---|
| P1-06 | SegFormer-B3 w finalnym pipeline (R-7) | **poza zakresem – opisać jako ograniczenie:** B3 tylko ze starego pipeline'u (test10; test17-standalone 0,7109 / 0,8224), bez czasu/VRAM i bez DSC/HD95/ASD z obecnego kodu | ≈ 27 h GPU |
| P1-12 | Dodatkowe ziarna (R-6) | **poza zakresem – opisać jako ograniczenie:** jedno ziarno, 7 pacjentów testowych; przedziały ufności po pacjentach (P1-02) łagodzą, ale nie zastępują wariancji między ziarnami | ≈ 22,8 h GPU |
| P2-01 | Ensemble CNN + Transformer (R-14) | **poza zakresem:** wymaga checkpointu CNN od Eryka; opisać jako kierunek rozwoju | 1 d + minuty GPU |
| P2-02 | AROI, multi-task, MedSAM2 (R-15) | **poza zakresem:** opisać RETFound-OCT jako model fundamentalny w miejsce opcjonalnego MedSAM2 (do potwierdzenia: P1-13) | kilka dni każda |
| P2-03 | W&B/TensorBoard (N5) | **poza zakresem – opisać odstępstwo:** logi `experiment.log`, `metrics.yaml`, powiadomienia Discord | 0,5 d |
| P2-04 | Skrypt konwersji .mhd → PNG „cropped” + statystyki klas per wolumen (D3, D10) | **poza zakresem – opisać pochodzenie PNG** i brak skryptu konwersji w „Ograniczeniach” | 0,5–1 d |
| P2-05 | Mapowanie struktury repo na §8 PLAN w README/załączniku (N7) | opcjonalne, tanie — jeśli starczy czasu | 2 h |
| P2-07 | Errata PODS/plan.md, literówki, kolory klas, przypisy tabel (I-22, I-25, I-29, I-30) | tylko krytyczne literówki w pracy; reszta poza zakresem | 0,5 d |
| P2-08 | Reprodukcja test11-gold na bieżącym kodzie | **poza zakresem – opisać:** Test 11-gold to wynik ze starego pipeline'u, niepowtarzalny na obecnym kodzie (I-14) | ≈ 11,4 h GPU |
| P2-09 | Dodać `docs/source/` do git (źródło wymagań) | **ZROBIONE:** katalog jest w git | — |

**Budżet GPU na zueps (RTX 3060)** w horyzoncie (jeden przebieg naraz): ekspert ≈ 5,3 h (zrobione); P0-10, P0-08, P0-03b, P0-04, P1-04 i P1-05 zrobione, tak samo P1-02 i eksperci SRF/PED (`test34`); pozostaje tylko opcjonalne P1-01, ≈ 3 h, do końca dnia 2026-12-30.
Zostawić zapas na awarie (pełny dysk C:, „GPU is lost”, `docs/INFRASTRUCTURE.md`). Pozycje poza zakresem (P1-06 ≈ 27 h, P1-12 ≈ 22,8 h, P2-08 ≈ 11,4 h) to dodatkowe ≈ 61 h.

**Kolejność wykonania:** aktualna lista w `docs/ROADMAP.md` „Open items”. Pomiar z 2026-11-03 miał zawyżone czasy przez kontener
na tym samym GPU (przypis ‡ w Tab. 5.3, CHANGELOG „Idle-GPU Benchmark Refresh”) — stąd P0-08 tylko na bezczynnym GPU [Z].

---

## 7. Pytania otwarte i rzeczy NIEZNANE

**Do promotora (dr inż. A. Stankiewicz):**

1. ~~Obowiązujący rok~~ — rozstrzygnięte 2026-12-15: grudzień 2026. Do podania: dokładny dzień złożenia pracy i obrony oraz czy raport z 15.06 został złożony i przyjęty.
2. Jedna wspólna praca dwóch autorów czy dwie osobne (PLAN §3 „unikalne rozdziały”)? Kto pisze rozdziały wspólne (1, 2, 3, 6)?
3. Jak liczone jest „min. 50 stron” (z spisami, bibliografią, załącznikami)?
4. Czy natywny 3D SwinUNETR spełnia wymóg (PLAN: „img_size=(96,96) lub pełny B-scan”, opcjonalnie 3D)? Czy RETFound zastępuje opcjonalny MedSAM2?
5. Czy AROI i test cross-device są obowiązkowe, czy wystarczy Spectralis → Cirrus na RETOUCH?
6. Czy wymagany jest wspólny projekt W&B/TensorBoard i struktura repo z §8? Prośba o „Kod do statystyki zmian IRF/SRF” (§10).
7. Wymogi formalne wydziału (streszczenie, oświadczenia, szablon).

**Do Eryka — odpowiedzi z paczki** (dane dotarły 2026-12-15; źródło: `docs/results/cnn_vs_transformer.md`, `docs/results/cnn_eryk_experiments.csv`, logi w `docs/source/eryk_experiments/`):

1. **Podział:** ten sam co `splits/test_patients.txt` (7 pacjentów; lista identyczna, ten sam kod i seed 42, `Train=56, Val=7, Test=7`).
2. **Definicje metryk identyczne:** mIoU/mDice = średnia z 4 klas z tłem; HD95/ASD 2D w pikselach.
3. **16 przebiegów** (nie 17). Najlepszy: A01 U-Net ResNet34 2D, test mIoU₄ 0,7556 / mDice₄ 0,8536, DSC IRF/SRF/PED 0,752 / 0,868 / 0,804. A01 i A02 mają identyczną konfigurację, a różnią się o 0,021 → ziarno nie jest ustawione. Najlepszy SegFormer-B2 (test11-gold, 0,7529 / 0,8521) to praktycznie remis. Parametry m.in. 24,43 M.
4. **Sprzęt:** trening na RTX 5070. Benchmark ONNX wyłącznie dla A02: CPU 72,4 ms, GPU 5,8 ms; sprzęt nienazwany w pliku.
5. **nnU-Net nie ma w paczce** (żadnej konfiguracji, logu ani wyniku).

**Do zapytania Eryka** (otwarte po paczce):

1. Etykiety w `tabela_wyniki.xlsx` (plik nie dotarł; w szczególności etykieta straty A14–A16).
2. Które przebiegi stoją za Tab. 5.1 w pracy (CLAHE, TTA, MRS 0/20, wejście 1024 px).
3. Konfiguracja i logi nnU-Net.
4. Maski predykcji dla 674 przekrojów testowych.
5. Wersje `segmentation_models_pytorch`, `torch`, `timm`.
6. Czasy PyTorch GPU + VRAM oraz nazwy sprzętu dla pomiarów PyTorch i ONNX.
7. Kod/konfiguracje przebiegów A08–A13 i A16 (brak w paczce).
8. Ziarna / powtórzenia oraz czy `cropped_images` są identyczne z naszymi.
9. Który wiersz CNN jest finalny i kto utrzymuje rozdziały CNN.

**Poprawki w pracy wynikające z danych Eryka:**

* Tab. 5.1: wiersze CNN nie mają oparcia w paczce (brak proweniencji: CLAHE, TTA, 1024 px, nnU-Net) — oznaczyć albo zastąpić liczbami z `cnn_eryk_experiments.csv`.
* Tab. 5.3: liczba parametrów 24,44 M odpowiada wariantowi z 3 kanałami wejściowymi (paczka: 24,43 M) — wskazać wariant.
* „mm” → „px” dla HD95/ASD (I-07).
* Raportować mIoU₃/mDSC₃ obok mIoU₄/mDice₄ (I-08).

**Do zueps / labu:**

1. Gdzie fizycznie leżą checkpointy test19 (`experiments\test19\best_model.pth`), test20 i test21 (`outputs\runs\2026-10-08_21-54-27_test19`, `2026-10-14_15-33-33_test20`) i starsze (test11-gold: `experiments\run_2026-05-29_13-59-49\` [N]) po przeniesieniu repo na `E:`; czy dostępne są katalogi `denoised_images`/`edge_map_images`.
2. Faktyczne wersje bibliotek; model CPU (dziś w pracy: „Intel Core i5-8600”, artefakty benchmarków zapisują tylko `CPU`) i na której maszynie mierzono CPU.
3. ~~Czy checkpointy z P100 są dostępne dla zueps~~ — rozstrzygnięte: tak, `outputs\p100_models\` na zueps (`p100_test20_base.pth` = test24, `p100_test21_base.pth` = test25, `p100_test22_irf_expert.pth` = ekspert test26, `p100_test23_retfound.pth` = test27).

**Nieznane w repo (do ustalenia przez odpowiedzi powyżej):** status raportu czerwcowego, dokładny dzień złożenia/obrony, wspólny/oddzielny charakter pracy,
źródło „trzeciego” test19 (I-03), czy `mit_b3_sam.yaml` był uruchomiony, proweniencja liczb CNN w Tab. 5.1 (definicje metryk potwierdzone).

---

## Aneks A — średnie 3-klasowe (tylko IRF, SRF, PED) vs raportowane 4-klasowe (z tłem)

Obliczenia własne z kolumn per klasa `docs/results/all_experiments.csv`. W kodzie raportowane `mIoU`/`mDice` to średnia z 4 klas (z tłem; `octseg/metrics.py`).

| Przebieg | mIoU (raport., 4 kl.) | mIoU 3 kl. | mDice (raport., 4 kl.) | mDSC 3 kl. |
|---|---|---|---|---|
| test10 (B3, 34 ep.) | 0,6844 | 0,5883 | 0,8014 | 0,7398 |
| test11-gold (B2) | 0,7529 | 0,6777 | 0,8521 | 0,8064 |
| test17-standalone (B3, 80 ep.) | 0,7109 | 0,6227 | 0,8224 | 0,7673 |
| test19 (czerwiec, `0851b69`) | 0,7029 | 0,6133 | 0,8150 | 0,7581 |
| test20 (październik, RTX 3060) | 0,7125 | 0,6258 | 0,8220 | 0,7673 |
| test21 RETFound LoRA 80 ep. (RTX 3060) | 0,6744 | 0,5764 | 0,7936 | 0,7302 |
| test24 SAM (P100) | 0,7035 | 0,6142 | 0,8142 | 0,7572 |
| test25 ASAM (P100) | 0,7005 | 0,6094 | 0,8127 | 0,7547 |
| test26 hybryda (P100) | 0,7233 | 0,6392 | 0,8306 | 0,7783 |
| test26-calibrated (RTX 3060) | 0,7239 | 0,6399 | 0,8310 | 0,7787 |
| test27 RETFound (P100, 25 ep.) | 0,6868 | 0,5931 | 0,8023 | 0,7418 |
| test28 RETFound + ekspert (P100) | 0,7096 | 0,6217 | 0,8211 | 0,7660 |
| test32 SwinUNETR 3D (RTX 3060) | 0,5695 | 0,4401 | 0,7009 | 0,6085 |
| test33 B2, wejście 2D (RTX 3060) | 0,7203 | 0,6360 | 0,8277 | 0,7747 |
| test34 trzej eksperci B0, kalibracja Platta (RTX 3060) | 0,7282 | 0,6447 | 0,8324 | 0,7801 |

Dla porównania z CNN (nnU-Net 0,7141 / 0,8332; U-Net ResNet34 0,7446 / 0,8459) potrzebna jest definicja po stronie Eryka [N].

## Aneks B — czasy przebiegów z logów

| Przebieg | GPU | Czas | Źródło |
|---|---|---|---|
| B2, 80 ep. (test20, 2026-10-08/09) | RTX 3060 | 11 h 24 min trening (21:54 → 09:18) + 2 min 52 s ewaluacja; peak VRAM 9374 MB | `experiments/test20/experiment.log` |
| B3, 80 ep. (test17, 2026-06-06/08) | RTX 3060 | 27 h 07 min; 19,5–20 min/epokę | `git show 4657305:experiments/test17/experiment.log` |
| B2, 80 ep. (test18, 2026-06-08) | RTX 3060 | 11 h 34 min; ≈ 8,8 min/epokę | `git show 4657305:experiments/test18/experiment.log` |
| RETFound LoRA + detail, 80 ep. (test21, 2026-10-14/15) | RTX 3060 | ≈ 24 h (18 min/epokę) + 11 min ewaluacja; peak VRAM 5868 MB | `experiments/test21/experiment.log` |
| RETFound nodetail (test22, nieudany) | RTX 3060 | 17,2 min na epokę 1 → ≈ 7,2 h / 25 ep. | `experiments/test22/experiment.log` |
| RETFound frozen (test23, nieudany) | RTX 3060 | 7,2 min na epokę 1 → ≈ 3 h / 25 ep. | `experiments/test23/experiment.log` |
| B2 + SAM, 80 ep. (test24) | P100 | 31 h 09 min; ≈ 23,3 min/epokę | `experiments/test24/experiment.log` |
| Ekspert B0 60 ep. + sweep + ewaluacja (test26) | P100 | 3 h 32 min; ≈ 3,3 min/epokę | `experiments/test26/experiment.log` |
| RETFound LoRA, 25 ep. (test27) | P100 | ≈ 1 h/epokę | `EXP` (test27) |
| SwinUNETR 3D, 300 ep. (test32, 2026-12-20) | RTX 3060 | 15 h 46 min z ewaluacją; ≈ 3 min/epokę; identyczny przebieg 2026-12-19: 6 h 21 min (przyczyna różnicy nieznana); peak VRAM 6717 MB | `experiments/test32/experiment.log`; `EXP` (test32) |
| B2, wejście 2D, 80 ep. (test33, 2026-12-25/26) | RTX 3060 | 12 h 13 min trening (19:55 → 08:08) + 3 min ewaluacja; peak VRAM 9375 MB | `experiments/test33/experiment.log` |
