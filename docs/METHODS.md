# Metodologia

Opis metod zgodny z kodem w `octseg/` (wersja po reorganizacji). Zastępuje dawne `Dokumentacja.md` i `summary.md`
(usunięte; wersje historyczne: `git show c3e351b:docs/archive/<plik>`); niezgodności z kodem zostały poprawione
(patrz "Różnice względem starych opisów").

## 1. Zadanie i dane

Segmentacja semantyczna płynów w obrazach OCT (RETOUCH; urządzenia Cirrus, Spectralis, Topcon):
0 = tło, 1 = **IRF** (płyn wewnątrzsiatkówkowy), 2 = **SRF** (podsiatkówkowy), 3 = **PED** (odwarstwienie
nabłonka barwnikowego).

* Pliki: `data_folder/cropped_images/{device}_{patient}_{slice}.tiff` i `data_folder/cropped_masks/` (ta sama nazwa).
* **Podział** wg pacjentów, stratyfikowany po urządzeniu (`octseg/splits.py`, seed 42): 56 / 7 / 7 pacjentów
  (6922 przekroje). Podział jest zamrożony w `splits/{train,val,test}_patients.txt`; trening, ewaluacja
  i wizualizacje czytają te pliki, nie przeliczają podziału.
* **Kontekst 2.5D** (`octseg/dataset.py`): kanały = przekroje *t-1, t, t+1* (na brzegu woluminu brakujący sąsiad
  jest zastępowany przekrojem środkowym). Każdy kanał jest normalizowany osobno (clipping 1–99 percentyla).

## 2. Model i trening (`octseg/train.py`)

* SegFormer **MiT-B2** (`nvidia/mit-b2`, wagi ImageNet), 4 klasy; dropout 0,2 (hidden/attention/classifier).
  Mniejsze modele (B0) i większe (B3) wybiera się w YAML-u; rozmiar batcha wynika z backbone'u
  (B2/B3: 8 × 4 akumulacje, B0/B1: 16 × 2; efektywny batch = 32). B2 jest kompromisem dla małej kohorty
  (56 pacjentów treningowych): MiT-B3 (44 M parametrów) nie przewyższył B2 na zbiorze testowym (podejrzenie
  zapamiętywania szumu plamkowego); szczegóły w `docs/EXPERIMENTS.md` (test10, test17), porównanie ilościowe — zadanie R-7
  w `docs/GAP_ANALYSIS.md`.
* Optymalizator **AdamW**, `lr = 5e-5`, `weight_decay = 5e-2`, przycinanie gradientu do normy 1,0, AMP.
* Opcjonalna regularyzacja geometrii funkcji straty: **SAM (Sharpness-Aware Minimization)** (Foret et al., 2021) oraz **ASAM (Adaptive SAM)** (Kwon et al., 2021) z bazowym optymalizatorem AdamW (`configs/sam_adamw.yaml`, `configs/test25.yaml`, `USE_SAM: true`). SAM minimalizuje jednocześnie wartość funkcji straty oraz jej lokalną ostrość: $\min_w \max_{\|\epsilon\|_2 \le \rho} \mathcal{L}(w + \epsilon)$. W wariancie adaptacyjnym (`SAM_ADAPTIVE: true`, $\rho = 0{,}5$, $\eta = 0{,}01$) perturbacja jest niezmiennicza względem skali wag: $T_w = |w| + \eta$, $e_w = \rho \frac{T_w^2 \odot \nabla_w \mathcal{L}}{\| T_w \odot \nabla_w \mathcal{L} \|_2}$, co chroni drobne filtry mikrotorbieli (IRF) w początkowych blokach MiT przed nadmiernym wygładzeniem gradientowym przy zachowaniu silnej regularyzacji dużych macierzy projekcji. W pełni kompatybilny z AMP GradScaler i wielokrotną akumulacją gradientów (`octseg/optim.py`).
* Harmonogram: **cosinusowy z rozgrzewką** (`get_cosine_schedule_with_warmup`, 15 epok rozgrzewki, krok po epoce),
  80 epok.
* Funkcja straty: `0,5 · Focal (γ = 3, wagi klas dynamiczne) + 0,5 · Tversky (α = 0,1, β = 0,9)`
  (`octseg/losses.py`). Wagi dynamiczne: odwrotność częstości pikseli klasy (wygładzanie Laplace'a),
  tło ograniczone do 0,2. **Boundary Loss jest wyłączony** (`USE_BOUNDARY_LOSS: false`) — w testach 13/15
  pogarszał HD95 i destabilizował trening.
* Augmentacje: CLAHE, RandomResizedCrop (skala 0,8–1,0), flip poziomy, obrót ±10°, elastic/grid distortion,
  jasność/kontrast, szum gaussowski.
* **Walidacja i post-processing**: `argmax` + progi wielkości regionów (`MIN_REGION_SIZE: 80` w `configs/base.yaml`; per-klasowe `CLASS_MIN_REGION_SIZES: {1: 20, 2: 80, 3: 80}` i `IRF_OPEN: false` tylko w `configs/test25.yaml` / `configs/mit_b3_sam.yaml`), zapobiegające usuwaniu mikrotorbieli IRF ($20\text{--}80\text{ px}$ w tych konfiguracjach) przy odrzucaniu artefaktów tła; wyłączenie destrukcyjnego otwarcia morfologicznego dla IRF (`IRF_OPEN: false`) — w `configs/base.yaml` otwarcie włączone. Zapisywany jest checkpoint z najlepszym mIoU. mHD95 w walidacji liczy **karę 100** za klasę pominiętą lub fałszywie wykrytą (polityka `penalty100`).
* Powtarzalność: `seed_everything(SEED)` (python/numpy/torch), generator i `worker_init_fn` w `DataLoader`;
  `cudnn.deterministic` celowo **nie** jest wymuszane (AMP, 12 GB VRAM).

## 3. Ewaluacja (`octseg/evaluate.py`, `postprocess.py`, `metrics.py`)

Potok wnioskowania dla jednego przekroju:

1. **TTA**: skale 0,8 / 1,0 / 1,2 × (oryginał + odbicie poziome), uśrednienie logitów (`predict_logits`).
   Wieloskalowość ma zrównoważyć różną skalę mikrometr/piksel urządzeń (Cirrus, Spectralis, Topcon).
2. softmax → **wyostrzenie PED** (filtr 3×3 `[[0,-1,0],[-1,5,-1],[0,-1,0]]` na mapie prawdopodobieństwa klasy 3).
3. **Progi kliniczne zamiast argmax** (odwrotny priorytet — IRF zapisywany jako ostatni):
   IRF 0,30, SRF 0,80, PED 0,80 (`apply_thresholds`).
4. **Czyszczenie regionów** (`clean_regions`): dla IRF otwarcie morfologiczne 3×3 (rozdziela cienkie mostki
   między cystami), następnie usunięcie składowych spójnych (8-sąsiedztwo) mniejszych niż 80 px.

Metryki (`SegmentationMetrics`): IoU i Dice z macierzy pomyłek (średnia po 4 klasach, z tłem), HD95 i ASD
(medpy) dla klas obecnych jednocześnie w predykcji i w GT, średnia liczba regionów GT/predykcja, kontrast
granicy (boundary precision), średnia powierzchnia GT.

**Polityka HD95 w raportowanych wynikach: `skip`** — przekroje, w których klasa występuje tylko w GT albo
tylko w predykcji, są pomijane (tak powstały liczby w pracy). Walidacja podczas treningu używa `penalty100`
(kara 100), więc `mHD95` z logu treningu i z końcowej ewaluacji **nie są porównywalne**. Każdy katalog ewaluacji
zawiera `metrics.yaml` z pełnymi wynikami i użytą polityką.

Uwaga: migawki raportowanych przebiegów test18 i test19 (`experiments/test19/config.py`,
`git show 4657305:experiments/test18/config.py`) mają `CLASS_THRESHOLDS = {1: 0.30, 2: 0.40, 3: 0.40}`
i `MIN_REGION_SIZE = 50`, a nie SRF/PED 0,80 i 80 px jak bieżący `configs/base.yaml`.

## 4. Wnioskowanie hybrydowe (`octseg/hybrid_inference.py`, `evaluate_hybrid.py`)

Model bazowy (B2, 4 klasy) + binarny ekspert IRF (B0, 2 klasy, 2.5D, `configs/irf_expert.yaml`:
Tversky α = 0,3 / β = 0,7, wagi klas [1; 8]). Oba modele dostają ten sam obraz 2.5D.

* tryb **soft** (domyślny): mapa IRF jest mieszana z mapą eksperta (`linear`, `geometric`, `harmonic`, `max`,
  `min`, `confidence`; waga eksperta 0,4), potem wyostrzenie PED, progi (IRF 0,25) i czyszczenie
  (minimalny region IRF 12 px, SRF/PED 80 px). Domyślnie IRF nie nadpisuje SRF/PED (`irf_override: false`);
* tryb **hard**: maska bazowa + dodanie IRF tam, gdzie ekspert przekracza próg, wyłącznie nad tłem/IRF;
* tryb **replace** (pierwotny plan eksperta IRF): z maski bazowej (progi bez nadpisywania przez IRF) zostają SRF
  i PED, IRF bazy jest usuwany, a IRF eksperta (prawdopodobieństwo > progu eksperta, 0,25 w
  `configs/irf_expert.yaml`) jest wpisywany tylko na tło. Planowany krok "OR przy pewności eksperta > 0,7" nie
  wymaga osobnego kodu — próg 0,25 obejmuje już każdy piksel powyżej 0,7.

Wartości domyślne: `configs/hybrid.yaml` (`HYBRID_*`). `HybridInference.segment` = `probabilities` (oba modele,
raz na przekrój) + `postprocess` (scalenie i czyszczenie; nie modyfikuje wejść), dzięki czemu wiele wariantów
scalania można ocenić na tych samych prawdopodobieństwach.

**Wybór wariantu na zbiorze walidacyjnym** (`python -m octseg.sweep_hybrid`, domyślnie `--split val`): dla każdego
przekroju liczony jest wiersz bazowy (łańcuch identyczny z `evaluate_model`) i 14 wariantów: soft `linear` z wagą
eksperta 0,3 / 0,4 / 0,5 / 0,6 × próg IRF 0,25 / 0,35; soft `confidence` i `max` (waga 0,5) × oba progi; `hard`;
`replace`. Metryki z polityką HD95 `skip`. Wybierany jest wariant o najwyższym Dice IRF spośród tych, które
przewyższają Dice IRF modelu bazowego i utrzymują Dice SRF oraz PED nie niżej niż 0,01 poniżej bazy
(`SRF_PED_TOLERANCE`); przy remisie — pierwszy w kolejności siatki. Wynik: `sweep.yaml` oraz gotowe polecenie
`evaluate_hybrid` do **jednorazowej** oceny na zbiorze testowym. Jeśli żaden wariant nie spełnia reguły,
hybryda nie jest przyjmowana i raportowany jest model bazowy.

**Decyzja dla bazy test19 i eksperta `test19-expert` (test29, 2026-12-16):** na zbiorze walidacyjnym (659 przekrojów)
wybrany został wariant `replace` (Dice IRF 0,6424 wobec 0,6099 dla bazy; Dice SRF 0,8235 i PED 0,8788 bez zmian);
najlepszy wariant `soft` to `linear` z wagą eksperta 0,6 i progiem IRF 0,35 (Dice IRF 0,6340). Jednorazowa ocena na
zbiorze testowym (674 przekroje, polityka HD95 `skip`): mIoU 0,7142, mDice 0,8238, mHD95 74,55, mASD 24,22; IRF: IoU
0,5655, Dice 0,7224, regiony przewidziane / GT 5,6 / 8,9. Model bazowy (ponowna ocena bieżącym pakietem): mIoU 0,7058,
mDice 0,8169, mHD95 72,517, mASD 24,826. Hybryda jest przyjęta (poprawa mIoU i mDice oraz Dice IRF o 0,027 względem
raportowanego test19), ale nie osiąga celów z `docs/ROADMAP.md` (IRF IoU > 0,65, IRF Dice > 0,73, mHD95 < 68) i pogarsza
mHD95 względem bazy; wartości domyślne w `configs/hybrid.yaml` (`HYBRID_ENSEMBLE_MODE: replace`) są zgodne z tą decyzją.

### Trzej eksperci bez modelu bazowego (`octseg/expert_fusion.py`, `evaluate_experts.py`)

Osobny układ (test34, `configs/three_experts.yaml`): po jednym binarnym SegFormerze MiT-B0 dla IRF, SRF i PED, wszystkie z tym
samym wejściem 2.5D. Ekspert IRF pochodzi z test26; eksperci SRF i PED (`configs/srf_expert.yaml`, `configs/ped_expert.yaml`)
mają stratę `0,5 · Dice + 0,5 · entropia krzyżowa`, zapisaną jako Tversky 0,5/0,5 i Focal z γ = 0, bez wag klas.

1. **Pewność surowa** eksperta: `p` = prawdopodobieństwo softmax klasy 1 po uśrednieniu logitów TTA.
2. **Kalibracja Platta**: `q = sigmoid(a · logit(p) + b)`, jedna para `(a, b)` na eksperta. `calibrate` minimalizuje ujemną
   log-wiarygodność po pikselach pacjentów walidacyjnych i odrzuca pacjentów spoza walidacji; wynik (`calibration.yaml`) jest
   zamrożony przed testem.
3. **Scalanie**: ekspert zgłasza piksel, gdy `q ≥ 0,5`; wygrywa najwyższe `q`, a piksel bez zgłoszeń jest tłem.
4. **Czyszczenie** jak w skalibrowanym test26: otwarcie IRF 3×3, minimalny region 12 px (IRF) i 80 px (SRF, PED), filtr 3D
   (składowe obejmujące mniej niż 2 przekroje), bez wyostrzania PED.

Tryby `evaluate --mode`: `calibrated` (główny), `raw` (ablacja: `p` zamiast `q`), `base_average` (średnia 50/50 z softmax bazy
test24 i `q`). Próg `q = 0,5` odpowiada surowej pewności `sigmoid(-b/a)`, czyli ok. 0,94 dla IRF, 0,68 dla SRF i 0,95 dla PED;
dobra kalibracja nie oznacza progu najlepszego dla Dice. `overlap.yaml` podaje liczbę pikseli zgłoszonych przez co najmniej
dwóch ekspertów (przed czyszczeniem). Słowo „skalibrowany” ma tu inne znaczenie niż w test26-calibrated, gdzie dotyczy doboru
post-processingu. Wynik: nierozstrzygnięty (`docs/EXPERIMENTS.md` „test34”).

## 5. Interpretowalność (`octseg/attention_visualizer.py`)

Mapy uwagi to uśrednione po głowach i zapytaniach macierze samouwagi **kolejnych bloków enkodera** (plik
`..._block{i}.png`, `i` = numer bloku w całym enkoderze, nie etap SegFormera). Siatka predykcji
(`predictions.png`) pokazuje blok 5. Starsze rysunki w pracy (`docs/thesis/test*/attention_maps/…_stage*.png`)
używają starej nazwy "stage", która oznacza ten sam indeks bloku.

## 6. Różnice względem starych opisów

| Stare twierdzenie | Stan faktyczny |
|---|---|
| Soft-CRF, rafinacja dwustronna | brak kodu CRF (`USE_SOFT_CRF` usunięte) |
| Maskowanie strefy siatkówki | usunięte z kodu |
| LR 6e-5, rozgrzewka + zanik wielomianowy | `5e-5`, zanik cosinusowy z rozgrzewką |
| TTA ze skalą 1,5 | skale `[0,8; 1,0; 1,2]` |
| Boundary Loss używany | wyłączony |
| Mapy uwagi z "Stage 2 (64×64)" | indeks bloku enkodera (rozmiar siatki zależy od bloku) |
| Ekspert IRF: α = 0,05 / β = 0,95 | α = 0,3 / β = 0,7 (`configs/irf_expert.yaml`) |
| Wyodrębnianie przypadków porażek | jest: `save_failure_cases` zapisuje k najgorszych przekrojów (IoU) do `failures/` (2D i 3D) |

## 7. Model czysto transformerowy RETFound-OCT + LoRA (`ARCH: retfound`, `octseg/model.py`)

Pytanie badawcze: samonadzorowane wstępne uczenie transformera na obrazach OCT (domena docelowa) kontra MiT
uczony na ImageNet, przy identycznym potoku (podział, straty, progi, TTA, czyszczenie, metryki).

* **Enkoder**: ViT-L/16 (timm `VisionTransformer`: łata 16 px, wymiar 1024, 24 bloki, 16 głów, MLP ×4,
  LayerNorm ε = 1e-6) z wagami RETFound-MAE-OCT (Zhou i in., Nature 2023), repozytorium Hugging Face
  `YukunZhou/RETFound_mae_natureOCT` (dostęp bramkowany: akceptacja licencji + `HF_TOKEN` w `.env`). Przy
  wczytywaniu usuwane są prefiksy `backbone.` / `encoder.` i klucze dekodera MAE (`decoder*`, `mask_token`, `head`,
  `fc_norm`); zanurzenia pozycyjne są interpolowane do siatki wejścia 512×512; brak dowolnego klucza enkodera
  (poza `norm.*`) przerywa działanie (`RuntimeError`). Wejście jest dopełniane (interpolacją) do wielokrotności
  16 px, `dynamic_img_size` obsługuje skale TTA 0,8 / 1,2.
* **Adaptacja LoRA** (peft): wagi enkodera są zamrożone; adaptery rangi r = 16 (α = 32, dropout 0,1) w projekcjach
  `attn.qkv` i `attn.proj` każdego bloku. W enkoderze trenowane są wyłącznie parametry `lora_*`; enkoder używa
  gradient checkpointing. AdamW ma dwie grupy: LoRA (lr 2e-4, weight decay 0) oraz gałąź detali + dekoder
  (lr 1e-4, weight decay 0,05).
* **Gałąź detali**: dwa pierwsze etapy enkodera MiT-B0 (`nvidia/mit-b0`, wagi ImageNet; krok 4 i 8, 32 i 64
  kanały, efektywna samouwaga). Odzyskuje drobne cysty IRF, które giną w łatach 16 px ViT; trenowana w całości.
* **Dekoder All-MLP** (jak w SegFormerze): wyjścia bloków 5, 11, 17, 23 ViT (indeksy od 0,
  `RETFOUND_TAP_LAYERS`) i dwie mapy gałęzi detali → liniowa projekcja każdego tokenu do 256 kanałów →
  interpolacja biliniowa do 1/4 rozdzielczości wejścia → konkatenacja → Linear → LayerNorm → GELU → dropout 0,2
  → Linear do 4 klas. Logity mają krok 4, jak w SegFormerze. Jedyne sploty to osadzenia łat ViT i MiT.
* Normalizacja wejścia: domyślny `SegformerImageProcessor()` (512×512, średnia/odchylenie ImageNet — te same,
  których używa RETFound). Pozostałe ustawienia z `configs/base.yaml`; `configs/retfound_lora.yaml`: batch 8 × 4
  akumulacje, 25 epok, 3 epoki rozgrzewki (test21 używał 80 epok / 10 epok rozgrzewki). Mapy uwagi SegFormera nie są generowane (siatka predykcji ma
  3 kolumny).
* Ewaluacja nie wymaga tokenu HF: `load_2d_model` buduje model bez pobierania wag RETFound i ściśle wczytuje
  wytrenowany checkpoint.
* **Ablacja** (`docs/EXPERIMENTS.md`): pełny model (`retfound_lora.yaml`, wykonany jako test21 — 80 epok, RTX 3060:
  mIoU 0,6744 — oraz jako test27 — 25 epok, P100: mIoU 0,6868; z ekspertem IRF jako test28: mIoU 0,7096), bez gałęzi
  detali (`retfound_lora_nodetail.yaml`; pierwsza próba test22 przerwana awarią zapisu checkpointu, powtórzenie jako test30 — 25 epok, RTX 3060: mIoU 0,6057),
  zamrożony enkoder bez LoRA (`retfound_frozen.yaml`, r = 0; pierwsza próba test23 przerwana tak samo, powtórzenie jako test31 — 25 epok, RTX 3060: mIoU 0,5801).

## 8. Natywny model 3D SwinUNETR (`ARCH: swin_unetr_3d`, `volume_data.py`, `train3d.py`, `evaluate3d.py`)

* Model: MONAI 1.6.1 `SwinUNETR` (3D, 1 kanał wejściowy, 4 klasy, `feature_size` 48, drop path 0,1, gradient
  checkpointing). Opcjonalnie samonadzorowane wagi `model_swinvit.pt` (`SWIN_PRETRAINED`, w
  `configs/swin_unetr_3d.yaml`: `outputs/pretrained/model_swinvit.pt`; wymagają `feature_size` 48).
* **Wolumin** = wszystkie B-skany pacjenta uporządkowane numerycznie po indeksie przekroju. Każdy przekrój jest
  normalizowany percentylowo (1–99) w natywnej rozdzielczości, skalowany do 256×256 (`SWIN_VOLUME_SIZE`; maska
  metodą najbliższego sąsiada) i zapisywany jako uint8. Wejście jest jednokanałowe — kontekst w osi Z zapewnia
  splot 3D zamiast stosu 2.5D.
* **Trening na łatach** 32×160×160 (Z×H×W, `SWIN_ROI`; wymiary podzielne przez 32), 2 łaty na wolumin losowane
  z równymi proporcjami klas (`RandCropByLabelClassesd`). Augmentacje: odbicie w osi bocznej (W), skalowanie
  i przesunięcie intensywności (±0,1), szum gaussowski (σ = 0,02). Strata jak w 2D: Focal + Tversky
  (Tversky działa dla tensorów N-wymiarowych). AdamW (lr 1e-4, weight decay 1e-5), harmonogram cosinusowy
  z 20 epokami rozgrzewki, 300 epok, batch 1 wolumin, AMP. Walidacja co 10 epok: `argmax`, usuwanie regionów
  < 80 px bez otwarcia morfologicznego, HD95 `penalty100` (jak w 2D).
* **Wnioskowanie**: okno przesuwne z wagami gaussowskimi (nakładanie 0,5, 4 okna na partię); TTA 3D to tylko
  odbicie boczne (`TTA_SCALES` są ignorowane). Logity są interpolowane biliniowo do 512×512 (`AUG_SIZE`) przekrój
  po przekroju, potem softmax i **ten sam łańcuch co w 2D** (wyostrzenie PED, progi, otwarcie IRF, usuwanie
  regionów) oraz te same metryki (`skip`) na GT 512×512 — wyniki są porównywalne z modelami 2D.
* Brak eksperta 3D i Boundary Loss (konfiguracja zgłasza błąd).
* Wynik (`docs/EXPERIMENTS.md`, test32: 300 epok, wagi `model_swinvit.pt`, RTX 3060): mIoU 0,5695, mDice 0,7009,
  mHD95 97,09 px, mASD 32,49 px.

## 9. Czas wnioskowania i zużycie VRAM (`octseg/benchmark.py`)

Dane testowe są wczytywane do pamięci przed pomiarem (bez odczytu z dysku); po `--warmup` wywołaniach mierzone jest
jedno wywołanie na wejście (batch 1, `torch.cuda.synchronize()` wokół pomiaru na GPU): średnia, mediana i p95 w ms
oraz szczytowa zaalokowana VRAM (`torch.cuda.max_memory_allocated`, brak na CPU). Tryby 2D: `forward` (sam model,
bez TTA), `pipeline` (TTA + softmax + wyostrzenie PED + progi + czyszczenie), `hybrid` (baza + ekspert). Tryby 3D:
`volume_forward`, `volume_pipeline`, dodatkowo `ms_per_bscan` = średni czas woluminu / średnia liczba przekrojów.
Wynik: `outputs/benchmark/<run>/benchmark.yaml`. Szczytowa VRAM treningu jest logowana na końcu każdego treningu
(`Peak training VRAM: … MB`).
