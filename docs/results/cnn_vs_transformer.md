# CNN (Eryk Naumienko) vs Transformer (Maksymilian Naskręt) — porównanie wyników

Status: robocze zestawienie przygotowane 2026-12-15 z danych dostarczonych przez Eryka (`~/Downloads/experiments.zip`, 471 plików, 1,6 GB, **16** katalogów przebiegów, nie 17). Wszystkie liczby Eryka pochodzą z jego `experiment.log` (linie `Final …` i `Class …`); nic nie zostało przeliczone ponownie z modeli ani z predykcji. Liczby transformerów pochodzą z `docs/results/all_experiments.csv` (numeracja chronologiczna z `docs/results/test_numbering.csv`: dawne `test19@0851b69`→`test19`, dawne lab `test19`→`test20`, `test20@74eb6df`→`test24`, `test21@947d465`→`test25`, `test22@46ef8c3`→`test26`, `test22-calib`→`test26-calib`, `test23`→`test27`, `test24`→`test28`; patrz `docs/results/test_numbering.csv` dla nowej numeracji testów).

**Proweniencja.** Małe artefakty Eryka (logi `experiment.log` w UTF‑8, `config.py`/`train.py`/`eval.py`/`dataset.py`/`main.py`/`utils.py`, `test_patients.txt`, `metrics.png`, wyniki benchmarku ONNX) skopiowano do `docs/source/eryk_experiments/<przebieg>/` (łącznie ok. 1,3 MB). Nie skopiowano: `best_model.pth` (24–105 MB każdy), `*.onnx`, `predictions*.png`, `failures/`, `activation_maps/`. Zestawienie jeden‑wiersz‑na‑przebieg: `docs/results/cnn_eryk_experiments.csv`. Uwaga: `.gitignore` ignoruje `*.log` oraz `*.csv` (poza `docs/results/*.csv`), więc logi i `onnx_benchmark.csv` wymagają `git add -f`.

---

## 1. Wnioski w skrócie

1. **Ten sam podział testowy.** `test_patients.txt` we wszystkich 9 katalogach Eryka, które go zawierają, jest identyczny (ten sam zbiór 7 pacjentów, różnica tylko w znakach końca linii) z `splits/test_patients.txt` w tym repo. Kod podziału (`get_stratified_splits`, seed 42, 80/10/10 po pacjentach, stratyfikacja po urządzeniu) jest tym samym kodem co `octseg/splits.py`; logi mówią `Train=56, Val=7, Test=7`. Liczba przekrojów testowych nie jest zalogowana wprost — 22 batche po 32 lub 43 po 16 jest zgodne z 674 przekrojami (673–688), ale to wnioskowanie, nie pomiar.
2. **Te same definicje metryk co u Maksymiliana** (kod ewaluacji Eryka jest tej samej linii: ta sama klasa `BoundaryPrecisionAnalyzer`, macierz pomyłek globalnie po wszystkich przekrojach, `medpy.hd95/asd` bez `voxelspacing`, polityka `skip`): **mIoU/mDice = średnia z 4 klas z tłem**, IoU/DSC per klasa z globalnej macierzy pomyłek, HD95/ASD w **pikselach** na obrazie 512×512, uśredniane po przekrojach, w których klasa występuje jednocześnie w GT i w predykcji. Zatem liczby są bezpośrednio porównywalne; 3‑klasowe mIoU₃/mDSC₃ trzeba policzyć (sekcja 2).
3. **Najlepszy przebieg Eryka według mIoU na teście:** A01 `unet_resnet34_run_2026-11-05_20-43-54` (U‑Net ResNet34, 2D, Dice+BCE): mIoU₄ **0,7556**, mDice₄ **0,8536**, mIoU₃ 0,6808, mDSC₃ 0,8082; DSC IRF/SRF/PED 0,7520 / 0,8681 / 0,8044; mHD95 61,99 px; mASD 19,36 px. Najlepszy według mHD95: A06 Attention (scSE) U‑Net 2.5D‑3 (56,75 px, mIoU₄ 0,7204).
4. **Wybór „najlepszego” jest niestabilny.** A02 to **powtórzenie dokładnie tej samej konfiguracji** co A01 (te same `train.py`, `eval.py`, `dataset.py`; `config.py` różni się tylko `MODEL_NAME`) i daje mIoU₄ 0,7350 / mDice₄ 0,8389 — różnica **0,0206 / 0,0147** wynika wyłącznie z losowości (kod treningu Eryka nie ustawia żadnego seeda torch/numpy; seed 42 dotyczy tylko podziału pacjentów). Średnia z dwóch przebiegów: mIoU₄ 0,7453, mDice₄ 0,8463, mIoU₃ 0,6674, mDSC₃ 0,7986. Obie różnice (CNN vs transformer) są mniejsze lub porównywalne z tym rozrzutem. Model A01 wybrano według mIoU na **teście** spośród 16 przebiegów (tak samo, jak w wielu wierszach Maksymiliana), więc jest to estymata optymistyczna.
5. **Porównanie z SegFormerem:** najlepszy SegFormer‑B2 (`test11-gold`, post‑processing, 2.5D) ma mIoU₄ 0,7529 / mDice₄ 0,8521 — praktycznie remis z A01 i w obrębie rozrzutu seed‑to‑seed. Per klasa: IRF ≈ równo (CNN 0,7520, B2 0,7483; B2 „plain” `test2` 0,7566), SRF lepiej CNN (0,8681 vs 0,8489), PED lepiej B2 (0,8220 vs 0,8044). HD95/ASD są u CNN **niższe** (mHD95: A01 61,99, A02 66,43, A06 56,75 px vs B2 „gold” 67,31, `test2` 71,82, `test20` 72,63 px; mASD: A01 19,36, A06 15,30 vs 22,32, 21,15, 25,35 px), głównie przez SRF (HD95 SRF: A01 72,56, A02 79,26, A06 52,64 px vs B2 „gold” 86,48, `test19` 93,07 px) — ale patrz ograniczenia w sekcji 5 (różna liczba przekrojów wchodzących do HD95, brak pojedynczego seeda ↔ brak przedziałów ufności).
6. **Nie ma tu dowodu na tezę „transformer > CNN”** ani odwrotnej; przy 7 pacjentach testowych, jednym seedzie i opisanym rozrzucie różnice <0,02 mIoU nie są rozstrzygające. Hipotezy „kontekst globalny pomaga SRF/PED, cechy lokalne IRF” (PLAN §6 Etap IV) wymagają testu per pacjent / bootstrapu (sekcja 5).
7. **Wiersze CNN w pracy (Maksymilian.tex Tab. 5.1) nie mają pokrycia w tej paczce.** Tab. 5.1 podaje U‑Net ResNet34 0,7446/0,8459 („Wagi dynamiczne, CLAHE, TTA”), 0,7375/0,8406 („CLAHE, TTA”), 0,7166/0,8235 („Baseline”), Attention U‑Net 0,6718/0,7906 (1024 px), 0,6627/0,7838 (2.5D), 0,6336/0,7590 (MRS 20 + CLAHE), 0,5694/0,6973 (MRS 0) oraz nnU‑Net 2D 0,7141/0,8332. W paczce: 9 przebiegów z migawką `config.py` ma `USE_CLAHE=False`, `USE_TTA=False`, `MIN_REGION_SIZE=0` (dla pozostałych 7 konfiguracji nie zapisano), rozdzielczość 512 px (log ONNX), brak nnU‑Neta; żadna z tych liczb się nie pojawia w żadnym z 16 logów. Są to prawdopodobnie starsze przebiegi (wcześniejsze wiersze `tabela_wyniki.xlsx`, którego w paczce nie ma). Parametry U‑Net ResNet34 w Tab. 5.3 (24,44 M) odpowiadają dokładnie modelowi 3‑kanałowemu (24,4368 M; 1‑kanałowy ma 24,4305 M) — [WNIOSKOWANIE].

---

## 2. Definicje metryk i konwersja

| Element | Eryk (`eval.py`) | Maksymilian (`octseg/metrics.py`) | Zgodność |
|---|---|---|---|
| IoU/Dice per klasa | globalna macierz pomyłek po wszystkich przekrojach testowych, 4 klasy (0 = tło, 1 = IRF, 2 = SRF, 3 = PED), `tp/(tp+fp+fn+1e-6)`; brak klasy → 1,0 | to samo | tak |
| mIoU / mDice | `np.mean` po **4 klasach z tłem** | to samo (GAP I‑08) | tak |
| mHD95 / mASD | średnia z 3 klas płynu; klasa = średnia po przekrojach, gdzie GT i predykcja nie są puste (`skip`); gdy brak takich przekrojów: 100,0 (HD95) / 50,0 (ASD) | średnia z klas, które mają wartości; `skip` | tak (poza wartością zastępczą, w praktyce nieużywaną) |
| Jednostka HD95/ASD | **piksele**, `medpy` bez `voxelspacing`, maska po `A.Resize(512,512)` | piksele, 512×512 | tak (obie strony błędnie podpisują „mm” w części dokumentów — GAP I‑07) |
| Rozdzielczość oceny | logity → `F.interpolate` do 512×512, ewaluacja na masce po `A.Resize(512,512)` | to samo (`AUG_SIZE=(512,512)`) | tak |
| Normalizacja wejścia | przycięcie do percentyli 1–99 per obraz, `cropped_images/`, `cropped_masks/` | to samo (`octseg/dataset.py`) | tak |
| Post‑processing przy ewaluacji | **brak** (`MIN_REGION_SIZE=0`, `USE_TTA=False`, brak progów per klasa, brak filtra wolumetrycznego; potwierdzone w 9 migawkach `config.py`/`eval.py`, dla 7 katalogów bez kodu nieznane, ale ten sam wariant `eval.py`/logu) | w najlepszych przebiegach: `min_region_size` 50–80, progi 0,3/0,8/0,8, filtr 3D, TTA, wyostrzanie PED | **różni się** |
| Walidacja (early stopping) | mIoU₄ globalny na 7 pacjentach walidacyjnych, patience 20 | podobnie | zasadniczo tak |

**Konwersja 4 → 3 klasy** (`IoU_bg` Eryka nie jest logowane, ale wynika z równania; błąd zaokrąglenia ≤ 2·10⁻⁴):

`mIoU₃ = (IoU_IRF + IoU_SRF + IoU_PED)/3 = (4·mIoU₄ − IoU_bg)/3`, analogicznie `mDSC₃ = (4·mDice₄ − DSC_bg)/3`.

Wyprowadzone wartości tła u Eryka: IoU_bg 0,9689–0,9800, DSC_bg 0,9841–0,9899 (kolumna `iou_bg_derived` w CSV). Spójność sprawdzona: A14: (0,9761 + 0,5348 + 0,7168 + 0,5379)/4 = 0,6914 = zalogowane mIoU₄. Ponieważ tło ≈ 0,98, mIoU₄ ≈ 0,25 + 0,75·mIoU₃ (i podobnie mDice₄), więc różnice 4‑klasowe są ~0,75× różnic 3‑klasowych.

---

## 3. Wszystkie przebiegi Eryka (test, 512×512, bez post‑processingu)

Dane treningowe wspólne dla wszystkich przebiegów (potwierdzone w `config.py`/`train.py` dla 9 katalogów z kodem): AdamW, lr 1e‑4, weight decay 1e‑4, `CosineAnnealingLR(T_max=100)` bez rozgrzewki (przy early stoppingu 32–74 epoki lr nie spada do zera), AMP, maks. 100 epok, patience 20 na val mIoU₄, enkoder z wagami ImageNet, augmentacje „jak w SegFormerze” (RandomResizedCrop 0,8–1, flip 0,5, obrót ±10° p 0,5, Elastic/GridDistortion p 0,4, jasność/kontrast 0,2, szum 0,2), 2.5D = sąsiednie przekroje z tego samego woluminu (3 lub 5 kanałów, brzegi powielane). Strata Dice+BCE: `smp.DiceLoss(multilabel)` + `BCEWithLogits` z `pos_weight` = wagi dynamiczne [0,0092; 1,0382; 1,5427; 1,4099]. GPU: NVIDIA GeForce RTX 5070 (11,91 GB). Daty 2026‑11‑05…13.

| ID | Katalog (`docs/source/eryk_experiments/…`) | Architektura (smp) | Enkoder | Wejście | Strata | Param. [M] | mIoU₄ | mDice₄ | mIoU₃ | mDSC₃ | DSC IRF | DSC SRF | DSC PED | mHD95 [px] | mASD [px] | ep. (najl. val) | czas tren. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A01 | `unet_resnet34_run_2026-11-05_20-43-54` | Unet | resnet34 | 2D | Dice+BCE | 24,43 | 0,7556 | 0,8536 | 0,6808 | 0,8082 | 0,7520 | 0,8681 | 0,8044 | 61,99 | 19,36 | 39 (19) | 1:01:18 |
| A02 | `unet_run_2026-11-06_01-57-42` | Unet | resnet34 | 2D | Dice+BCE | 24,43 | 0,7350 | 0,8389 | 0,6540 | 0,7889 | 0,7511 | 0,8555 | 0,7601 | 66,43 | 20,65 | 61 (41) | 1:36:27 |
| A03 | `unet_run_2026-11-06_13-37-40` | Unet | resnet34 | 2.5D (3 kan.) | Dice+BCE | 24,44 | 0,7022 | 0,8118 | 0,6111 | 0,7532 | 0,7263 | 0,8631 | 0,6702 | 61,48 | 18,13 | 39 (19) | 1:02:36 |
| A04 | `unet_run_2026-11-06_19-29-31` | Unet | resnet34 | 2.5D (5 kan.) | Dice+BCE | 24,44 | 0,6661 | 0,7860 | 0,5637 | 0,7192 | 0,7380 | 0,7668 | 0,6528 | 71,42 | 21,70 | 37 (17) | 1:00:19 |
| A05 | `attention_unet_run_2026-11-07_02-17-55` | Unet + scSE | resnet34 | 2D | Dice+BCE | 24,54 | 0,7175 | 0,8257 | 0,6309 | 0,7714 | 0,7445 | 0,8437 | 0,7261 | 61,54 | 16,80 | 32 (12) | 1:21:51 |
| A06 | `attention_unet_run_2026-11-07_12-53-08` | Unet + scSE | resnet34 | 2.5D (3 kan.) | Dice+BCE | 24,55 | 0,7204 | 0,8285 | 0,6346 | 0,7751 | 0,7332 | 0,8294 | 0,7628 | 56,75 | 15,30 | 38 (18) | 1:44:12 |
| A07 | `attention_unet_run_2026-11-07_15-56-08` | Unet + scSE | resnet34 | 2.5D (5 kan.) | Dice+BCE | 24,56 | 0,6158 | 0,7404 | 0,4981 | 0,6592 | 0,7281 | 0,5312 | 0,7182 | 81,95 | 25,76 | 34 (14) | 1:34:47 |
| A08 | `unetplusplus_run_2026-11-08_01-14-12` | UnetPlusPlus | efficientnet-b2 | 2D | Dice+BCE | 10,40 | 0,6618 | 0,7839 | 0,5583 | 0,7165 | 0,7256 | 0,7178 | 0,7061 | 72,26 | 21,86 | 55 (35) | 1:54:36 |
| A09 | `unetplusplus_run_2026-11-08_14-57-10` | UnetPlusPlus | efficientnet-b2 | 2.5D (3 kan.) | Dice+BCE | 10,40 | 0,6996 | 0,8133 | 0,6074 | 0,7551 | 0,7257 | 0,7909 | 0,7488 | 62,43 | 17,94 | 50 (30) | 1:45:24 |
| A10 | `unetplusplus_run_2026-11-09_00-12-02` | UnetPlusPlus | efficientnet-b2 | 2.5D (5 kan.) | Dice+BCE | 10,40 | 0,6825 | 0,7997 | 0,5854 | 0,7374 | 0,7376 | 0,7817 | 0,6930 | 73,85 | 21,70 | 56 (36) | 2:00:48 |
| A11 | `unet_run_2026-11-10_02-47-57` | Unet | efficientnet-b0 | 2D | Dice+BCE | 6,25 | 0,6877 | 0,8033 | 0,5919 | 0,7420 | 0,7288 | 0,8028 | 0,6943 | 70,47 | 21,04 | 74 (54) | 1:43:26 |
| A12 | `unet_run_2026-11-11_02-23-55` | Unet | efficientnet-b2 | 2D | Dice+BCE | 10,05 | 0,7267 | 0,8326 | 0,6429 | 0,7805 | 0,7140 | 0,8395 | 0,7879 | 68,52 | 23,06 | 64 (44) | 1:41:21 |
| A13 | `unet_run_2026-11-11_04-25-21` | Unet | timm-mobilenetv3_large_100 | 2D | Dice+BCE | 6,69 | 0,6624 | 0,7834 | 0,5588 | 0,7157 | 0,7218 | 0,7615 | 0,6638 | 79,83 | 24,21 | 45 (25) | 0:57:30 |
| A14 | `unet+tversky_run_2026-11-12_02-05-34` | Unet | resnet34 | 2D | Tversky | 24,43 | 0,6914 | 0,8049 | 0,5965 | 0,7438 | 0,6969 | 0,8350 | 0,6995 | 63,03 | 16,64 | 50 (30) | 1:11:12 |
| A15 | `unetplusplus_run_2026-11-12_03-49-59` | UnetPlusPlus | resnet34 | 2D | Tversky | 26,07 | 0,7170 | 0,8252 | 0,6300 | 0,7707 | 0,6991 | 0,8290 | 0,7839 | 63,11 | 14,59 | 58 (38) | 2:29:01 |
| A16 | `unetplusplus_run_2026-11-13_03-27-06` | UnetPlusPlus | efficientnet-b2 | 2D | Tversky | 10,40 | 0,6740 | 0,7910 | 0,5737 | 0,7256 | 0,7164 | 0,8116 | 0,6487 | 70,07 | 20,07 | 57 (37) | 1:56:58 |

Uwagi:
- mIoU₄/mDice₄ = wartości zalogowane („Final …”); mIoU₃/mDSC₃ policzone ze średniej trzech klas płynu; HD95/ASD w px.
- A14 i A15 mają migawkę kodu z `smp.losses.TverskyLoss(mode='multiclass', alpha=0.7, beta=0.3)`. Katalogi A08–A13 i A16 nie mają migawki kodu; funkcję straty wywnioskowano z numerów linii w logu (`train_model:311` = wariant z Dice+BCE, `:315` = wariant z Tversky; różnica = 4 linie kodu) — [WNIOSKOWANIE], spójne we wszystkich 16 logach. **Nazwa katalogu nie zawsze mówi o stracie:** `unetplusplus_run_2026-11-12_03-49-59` (A15) i `…2026-11-13_03-27-06` (A16) używają Tversky; `unet+tversky_…` został przez kogoś przemianowany (w logu: `experiments\unet_run_2026-11-12_02-05-34`). `main.py` zapisuje do `tabela_wyniki.xlsx` na sztywno „Dice+BCE”, więc wiersze A14–A16 w jego arkuszu mogą mieć błędną etykietę straty.
- W `smp` w `TverskyLoss` **alpha waży FP, a beta waży FN** (dokumentacja smp); komentarz w kodzie Eryka („alpha = waga dla False Negatives”) jest odwrotny, tj. alpha 0,7/beta 0,3 karze fałszywie dodatnie mocniej niż pominięcia. W repo Maksymiliana `TverskyLoss` (`octseg/losses.py`) używa tej samej konwencji (alpha·FP + beta·FN).
- „Attention U‑Net” Eryka to `smp.Unet` z `decoder_attention_type='scse'` (bloki scSE), a nie bramki uwagi Oktaya i in.; w pracy warto to nazwać wprost.
- Wejście 2.5D nie daje stabilnej poprawy: względem 2D tej samej rodziny U‑Net ResNet34 (A02) A03 (3 kanały) −0,033, A04 (5 kanałów) −0,069 mIoU₄; Attention U‑Net: A06 +0,003, A07 −0,102 względem A05; U‑Net++ EffNet‑B2: A09 +0,038, A10 +0,021 względem A08. 5 kanałów jest gorsze niż 3 w każdej rodzinie.
- Czasy: 57 min–2 h 29 min na przebieg, 76–167 s/epokę (średnio, RTX 5070); `best_model.pth` ma 25–105 MB; VRAM treningu nie jest zalogowany.

---

## 4. Tabela porównawcza: najlepsze CNN vs SegFormer (test, 674 przekr., 512×512)

Wszystkie wartości z logów/CSV; mIoU₃ i mDSC₃ = średnia z IRF, SRF, PED. „PP” = post‑processing przy ewaluacji (to **nie** są te same warunki co u Eryka — patrz sekcja 5). HD95/ASD w px.

| Model | Źródło | PP / 2.5D | Param. [M] | mIoU₄ | mDice₄ | mIoU₃ | mDSC₃ | DSC IRF | DSC SRF | DSC PED | mHD95 | mASD |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **U‑Net ResNet34 (najlepszy test)** | Eryk A01 | brak / 2D | 24,43 | **0,7556** | **0,8536** | 0,6808 | 0,8082 | 0,7520 | **0,8681** | 0,8044 | 61,99 | 19,36 |
| U‑Net ResNet34 (ta sama konfiguracja, powtórka) | Eryk A02 | brak / 2D | 24,43 | 0,7350 | 0,8389 | 0,6540 | 0,7889 | 0,7511 | 0,8555 | 0,7601 | 66,43 | 20,65 |
| U‑Net ResNet34 — średnia A01+A02 | Eryk | brak / 2D | 24,43 | 0,7453 | 0,8463 | 0,6674 | 0,7986 | 0,7516 | 0,8618 | 0,7823 | 64,21 | 20,01 |
| Attention (scSE) U‑Net, 2.5D‑3 | Eryk A06 | brak / 2.5D | 24,55 | 0,7204 | 0,8285 | 0,6346 | 0,7751 | 0,7332 | 0,8294 | 0,7628 | **56,75** | 15,30 |
| U‑Net EfficientNet‑B2 | Eryk A12 | brak / 2D | 10,05 | 0,7267 | 0,8326 | 0,6429 | 0,7805 | 0,7140 | 0,8395 | 0,7879 | 68,52 | 23,06 |
| U‑Net++ ResNet34, Tversky | Eryk A15 | brak / 2D | 26,07 | 0,7170 | 0,8252 | 0,6300 | 0,7707 | 0,6991 | 0,8290 | 0,7839 | 63,11 | **14,59** |
| SegFormer‑B2 „plain” | M. `test2` | brak / 2D | 27,35 | 0,7125 | 0,8220 | 0,6245 | 0,7665 | **0,7566** | 0,8359 | 0,7071 | 71,82 | 21,15 |
| SegFormer‑B2 + wagi klas | M. `test5` | brak / 2D | 27,35 | 0,7322 | 0,8378 | 0,6502 | 0,7874 | 0,7511 | 0,8157 | 0,7954 | 72,45 | 22,63 |
| SegFormer‑B2 „gold” (log) | M. `test11-gold` | min. region 50 / 2.5D | 27,35 | 0,7529 | 0,8521 | 0,6777 | 0,8064 | 0,7483 | 0,8489 | **0,8220** | 67,31 | 22,32 |
| SegFormer‑B2 „gold” (ewaluacja standalone) | M. `test11-gold-standalone` | min. region 50 / 2.5D | 27,35 | 0,7510 | 0,8509 | 0,6753 | 0,8049 | 0,7491 | 0,8438 | 0,8217 | 70,80 | 23,06 |
| SegFormer‑B2 (refaktoryzowany potok, baza) | M. `test20` | min. region 80, progi per klasa / 2.5D | 27,35 | 0,7125 | 0,8220 | 0,6258 | 0,7673 | 0,6914 | 0,8280 | 0,7824 | 72,63 | 25,35 |
| SegFormer‑B2 + SAM‑AdamW | M. `test24` | j.w. / 2.5D | 27,35 | 0,7035 | 0,8142 | 0,6142 | 0,7572 | 0,6698 | 0,8383 | 0,7634 | 73,58 | 25,42 |
| SegFormer‑B3 (najlepszy) | M. `test17-standalone` | min. region 5 / 2.5D | — | 0,7109 | 0,8224 | 0,6227 | 0,7673 | 0,7461 | 0,7788 | 0,7770 | 70,56 | 25,35 |
| SegFormer‑B2 + ekspert MiT‑B0 IRF (hybryda, skalibrowana) | M. `test26-calib` | filtr 3D, min. region 80 / 2.5D | 27,35 + 3,71 | 0,7239 | 0,8310 | 0,6399 | 0,7787 | 0,7319 | 0,8387 | 0,7656 | 72,71 | 23,14 |
| RETFound ViT‑L + LoRA | M. `test27` | min. region 80 / 2.5D | 308,4 | 0,6868 | 0,8023 | 0,5931 | 0,7418 | 0,6623 | 0,8049 | 0,7583 | 73,45 | 26,06 |
| SwinUNETR 3D | M. `test32` | min. region 80, progi per klasa / 3D | 62,19 | 0,5695 | 0,7009 | 0,4401 | 0,6085 | 0,6474 | 0,6583 | 0,5198 | 97,09 | 32,49 |

Źródła Maksymiliana: `docs/results/all_experiments.csv` (kolumny `miou`, `mdice`, `iou_*`, `dice_*`, `mhd95`, `masd`; wiersze `test2`/`test5`/`test11-gold` nie mają ASD per klasa, a `test5`/`test11-gold` nie mają `n_test_slices`). Średnia A01+A02 liczona jako zwykła średnia arytmetyczna dwóch przebiegów (nie ważona).

Porównanie wyłącznie „bez post‑processingu”: Eryk A01/A02 vs Maksymilian `test2`/`test5` (SegFormer‑B2, 2D): mIoU₄ 0,7350–0,7556 vs 0,7125–0,7322; mDice₄ 0,8389–0,8536 vs 0,8220–0,8378; mDSC₃ 0,7889–0,8082 vs 0,7665–0,7874. W tej parze CNN jest o ~0,02 powyżej, czyli w obrębie rozrzutu seed‑to‑seed Eryka (0,02) i rozrzutu Maksymiliana (`test19` — stary potok vs `test20` — refaktoryzowany: 0,7029 vs 0,7125 — ten sam przepis, ale przeniesiony do refaktoryzowanego pakietu, więc nie jest to czysty seed).

Czas i zasoby (tylko orientacyjnie, inne GPU i inna metoda pomiaru): Eryk — trening 1 h–2,5 h na RTX 5070 przy batchu 32 (lub 16×2), średnio 76–167 s/epokę; inferencja tylko dla U‑Net ResNet34 (A02, ONNX `model_simplified.onnx`, wejście 1×512×512): **CPU 72,4 ms/przekrój, GPU 5,8 ms/przekrój (batch 1, 100 prób)**; model GPU/CPU nie jest nazwany w pliku (log treningu: RTX 5070 — [WNIOSKOWANIE] dla GPU). Maksymilian (`docs/results/benchmarks.csv`): SegFormer‑B2 forward 39,9 ms (P100, batch 1), 1068 ms (CPU, 6 wątków) — to sam forward w PyTorch, nie ONNX, i inny sprzęt.

---

## 5. Czego brakuje do uczciwego porównania

1. **Ten sam podział testowy — potwierdzone** (7 pacjentów, identyczna lista; ten sam kod i seed 42). Do domknięcia: liczba przekrojów testowych u Eryka (zgodna z 674, niezalogowana) oraz identyczność zestawu plików `cropped_images` (nazwy plików i skrót; Eryk: `data_folder\cropped_images`).
2. **Post‑processing.** Najlepsze wiersze Maksymiliana używają `min_region_size` 50–80, progów per klasa, 2.5D, w hybrydach filtra 3D; Eryk — nic z tego. Uczciwie porównywać: (a) Eryk bez PP vs Maksymilian bez PP (`test2`, `test5`), albo (b) policzyć PP Maksymiliana na predykcjach Eryka (wymaga checkpointu — jest — i uruchomienia `octseg.evaluate` na jego modelu), albo (c) przetestować U‑Net Eryka z `MIN_REGION_SIZE`=50–80.
3. **Losowość.** Po jednym seedzie na konfigurację, z wyjątkiem pary A01/A02 (rozrzut 0,021 mIoU₄). Potrzebne ≥3 seedy dla najlepszych konfiguracji obu stron albo bootstrap po pacjentach (7 pacjentów testowych → szerokie przedziały) i test różnic per klasa.
4. **Selekcja na teście.** Zarówno Eryk (16 przebiegów), jak i Maksymilian (kilkanaście) wybierają „najlepszy” po wyniku na teście. Do tabeli w pracy: wybór po val mIoU (A01 i A02 mają identyczne val mIoU₄ 0,8005 — remis, a test 0,7556 vs 0,7350) albo raport średniej ± sd z kilku seedów.
5. **Budżet strojenia nierówny.** Eryk: 16 przebiegów (architektura, enkoder, 2.5D, strata), jeden zestaw hiperparametrów (lr 1e‑4, brak rozgrzewki, patience 20); Maksymilian: ok. 25 różnych przebiegów w `all_experiments.csv`, lr 5e‑5/1e‑4, rozgrzewka, wagi klas, losses, SAM itd. Opisać w pracy lub ujednolicić (np. strata Dice+BCE dla SegFormera Maksymiliana).
6. **HD95/ASD.** Jednostka i polityka są takie same (px, 512×512, `skip`), ale liczba przekrojów wchodzących do średniej zależy od modelu (przekroje, w których model niczego nie przewidział albo w których GT jest puste, są pomijane). Do uczciwego porównania potrzebne: liczba przekrojów wchodzących do HD95 per klasa (Eryk jej nie loguje; Maksymilian ma `class_hd95` bez n) albo polityka `penalty100` na obu stronach. Dodatkowo piksel 512×512 ma różny rozmiar fizyczny dla Cirrus/Spectralis/Topcon — brak skali mm (GAP I‑07).
7. **Brak metryk niezależnych od przekroju**: IoU/DSC liczone globalnie (dominują duże obszary SRF/PED); brak DSC per pacjent i per urządzenie — potrzebne do hipotezy „kiedy transformer > CNN” (PLAN §6 Etap IV, §9).
8. **Wiersze CNN z Tab. 5.1 pracy** (U‑Net 0,7446/0,7375/0,7166, Attention U‑Net 0,6718…0,5694, nnU‑Net 2D 0,7141/0,8332) nie wynikają z paczki — należy je albo zastąpić liczbami z `cnn_eryk_experiments.csv`, albo dostać od Eryka brakujące przebiegi i konfigurację nnU‑Neta (wersja, `fold all` vs 5‑fold, czy ocena na 674 przekrojach).
9. **Predykcje do testu istotności**: Eryk dał tylko wizualizacje PNG i checkpointy; brak masek predykcji (674 PNG), brak `metrics.yaml`, brak `tabela_wyniki.xlsx`. Z checkpointów (`best_model.pth`, state_dict `smp`) można je wygenerować, ale wymaga to `segmentation_models_pytorch` (nie jest zainstalowane w `venv` tego repo) i wersji zgodnej z `smp` Eryka (nieznana; `requirements.txt` nie ma w paczce).
10. **Zasoby**: brak VRAM treningu i inferencji GPU w PyTorch u Eryka; ONNX‑owe czasy dotyczą tylko A02; sprzęt CPU i GPU w benchmarku nienazwany. Pomiar powinien być wykonany jedną metodą dla obu stron (ten sam skrypt `octseg.benchmark`‑podobny, batch 1, 512×512, forward bez PP, ta sama maszyna).

---

## 6. Stan pytań z `docs/GAP_ANALYSIS.md` §7 („Do Eryka”) po tej paczce

| # | Pytanie | Odpowiedź z paczki | Nadal otwarte |
|---|---|---|---|
| 1 | nnUNet 2D: wersja, konfiguracja, fold, podział, wejście | **Brak nnU‑Neta w paczce.** Wejście dla smp: PNG z `cropped_images`, 1 kanał (lub 3/5 sąsiednich przekrojów), przycięcie 1–99 percentyl, resize 512×512 | wszystko o nnU‑Necie |
| 2 | Definicja mIoU/mDice, DSC/IoU per klasa, HD95/ASD, polityka brakujących klas; czy Tab. 5.1 to test czy val | mIoU/mDice: 4 klasy z tłem; per klasa z globalnej macierzy pomyłek; HD95/ASD 2D per przekrój w px, `skip`; liczby w logach to **test** (7 pacjentów); selekcja checkpointu po val mIoU₄ | które przebiegi stoją za wierszami Tab. 5.1 (nie ma ich w paczce) |
| 3 | Pliki: metrics.yaml, maski predykcji, logi, checkpointy, czasy GPU/CPU, parametry | logi: tak (16); checkpointy: tak (`best_model.pth` ×16; ONNX ×3); parametry: policzone ze state_dict (tabela); czasy: ONNX CPU/GPU tylko A02; **brak**: `metrics.yaml`, masek predykcji, `tabela_wyniki.xlsx`, `requirements.txt`/wersji smp | maski 674 przekrojów, xlsx, czasy GPU PyTorch + VRAM |
| 4 | Który wiersz CNN jest finalny; kto utrzymuje rozdziały CNN | wg testu: A01; wg val: remis A01/A02 | decyzja Eryka/Maksymiliana, który wiersz do tabeli końcowej |

Poza GAP §7: kto zmienił nazwę katalogu na `unet+tversky_…` i czy `tabela_wyniki.xlsx` ma poprawną etykietę straty dla A14–A16 (`main.py` wpisuje „Dice+BCE” na sztywno).
