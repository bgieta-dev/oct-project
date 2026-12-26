# Arkusz roboczy pracy inżynierskiej

Status: active
Updated: 2026-12-26

Numery linii: `docs/thesis/Maksymilian.tex`, commit `be242d8`. Po pierwszej wklejce się przesuną, więc szukaj po cytacie.
`I-xx` = pozycja z [GAP_ANALYSIS](../GAP_ANALYSIS.md) §5.1, `NOWE` = błąd, którego tam nie ma. CSV = `docs/results/all_experiments.csv`,
BENCH = `docs/results/benchmarks.csv`, CNN = `docs/results/cnn_eryk_experiments.csv`.

---

## 1. Poprawki w tekście

### Rozdziały 1–3

- [ ] **K-01** · I-30 · L131: `rekonstrukcji trójwymiarowe` → wstaw:

  ```latex
  rekonstrukcji trójwymiarowych
  ```

- [ ] **K-02** · NOWE · L104: `Pigment Epithelium Detachment` i L139: `Pigment Epithelium Detachment` → wstaw w obu miejscach:

  ```latex
  Pigment Epithelial Detachment
  ```

- [ ] **K-03** · NOWE · L154: `ścieżki kontrastującej (enkoder)` → wstaw (*contracting path*):

  ```latex
  ścieżki zwężającej (enkoder)
  ```

- [ ] **K-04** · NOWE · L160: `przy jednoczesnym wyeliminowaniu potrzeby stosowania pozycjonowania absolutnego` → usuń ten fragment (to cecha enkodera, nie dekodera) i po zdaniu dodaj:

  ```latex
  Enkoder MiT nie używa absolutnego kodowania pozycyjnego: informację o~położeniu wprowadza sieć Mix-FFN~\cite{xie2021segformer}.
  ```

  Źródło: Xie i in. 2021 (`xie2021segformer`).

- [ ] **K-05** · NOWE · L173: `Retinal Macular Lesion Segmentation Challenge` → wstaw:

  ```latex
  Retinal OCT Fluid Challenge (RETOUCH)
  ```

  Źródło: <https://retouch.grand-challenge.org/>, tytuł wpisu `retouch2019`.

- [ ] **K-06** · NOWE · L173: `zakrzepem żyły środkowej siatkówki (RVO)` → wstaw (RVO = *retinal vein occlusion*; żyła środkowa to CRVO):

  ```latex
  niedrożnością naczyń żylnych siatkówki (ang.~\textit{Retinal Vein Occlusion}, RVO)
  ```

- [ ] **K-07** · NOWE · zamienione osie względem podpisu „szerokość × liczba przekrojów × wysokość”. L184: `$496 \times 49 \times 512$` i L185: `$885 \times 128 \times 512$` → wstaw odpowiednio:

  ```latex
  $512 \times 49 \times 496$
  $512 \times 128 \times 885$
  ```

  Źródło: Tab. 1 w <https://doi.org/10.1364/boe.599076> (Spectralis 512×496×49, Topcon 512×885×128).

- [ ] **K-08** · NOWE · L209: `(biblioteka \texttt{PIL}, metoda \texttt{Image.BILINEAR})` → wstaw:

  ```latex
  (obrazy; biblioteka \texttt{Albumentations}), a~maski metodą najbliższego sąsiada
  ```

  Źródło: `octseg/evaluate.py` (`A.Resize`), `octseg/dataset.py` (PIL tylko przy niezgodnym rozmiarze sąsiada).

- [ ] **K-09** · NOWE · L211: `sąsiednie slajdy` → wstaw:

  ```latex
  sąsiednie przekroje
  ```

- [ ] **K-10** · I-10 · L212: `W~ramach eksperymentów z~modelami transformerowymi wykorzystano rozszerzony zestaw cech wejściowych.` → zamień całą treść punktu po nagłówku:

  ```latex
  W~Teście~14, w~którym wyłączono kontekst 2.5D, trzy kanały wejściowe tworzyły: oryginalny B-skan, obraz odszumiony i~mapa krawędzi. Pozostałe modele transformerowe z~tabeli~\ref{tab:results_all} korzystały z~wejścia 2.5D, z~wyjątkiem Testu~33 (ten sam przekrój we wszystkich trzech kanałach) i~modelu SwinUNETR (wolumen jednokanałowy).
  ```

  Źródło: `octseg/dataset.py` (`if USE_25D … elif USE_MULTIMODAL`), CSV kolumna `use_25d`. Brakuje: potwierdzenia, że w Teście 14 na zueps istniały `denoised_images` i `edge_map_images` (bez nich kod powiela oryginał).

### Rozdział 4

- [ ] **K-11** · NOWE, część Eryka · L243: `Drugim zaimplementowanym wariantem był Attention U-Net, czyli rozszerzenie klasycznej architektury U-Net o mechanizmy bramek uwagi~\cite{oktay2018attention}.` W paczce to `smp.Unet` z blokami scSE, nie bramki Oktaya. Po potwierdzeniu przez Eryka wstaw i popraw też punkty w L247–248:

  ```latex
  Drugim zaimplementowanym wariantem był U-Net z~enkoderem ResNet34 i~blokami uwagi przestrzenno-kanałowej scSE w~dekoderze (parametr \texttt{decoder\_attention\_type='scse'} biblioteki \texttt{segmentation\_models\_pytorch}), nazywany dalej Attention U-Net. Różni się on od architektury z~bramkami uwagi~\cite{oktay2018attention}.
  ```

  Źródło: `docs/results/cnn_vs_transformer.md` §3. Brakuje: wpisu bibliograficznego dla scSE.

- [ ] **K-12** · I-13, NOWE (rozwinięcie nazwy) · L267: `Pełna walidacja i optymalizacja modelu SwinUNETR ze względu na wysokie wymagania obliczeniowe` → zamień cały akapit (także błędną nazwę w nawiasie):

  ```latex
  SwinUNETR (\textit{Swin UNEt TRansformers}) łączy hierarchiczny enkoder Swin Transformer z~dekoderem w~układzie U-Net~\cite{hatamizadeh2022swinunetr}. W~pracy wytrenowano natywny wariant 3D z~biblioteki MONAI (62,19~mln parametrów, \texttt{feature\_size}~=~48), z~enkoderem zainicjowanym wagami wstępnie uczonymi metodą samonadzorowaną~\cite{tang2022swin}. Wejściem jest jednokanałowy wolumen przeskalowany do $256 \times 256$ pikseli w~płaszczyźnie przekroju, a~trening przebiega na łatach $32 \times 160 \times 160$ (przekroje $\times$ wysokość $\times$ szerokość). Predykcje są interpolowane do $512 \times 512$ i~przechodzą ten sam post-processing oraz te same metryki co modele 2D.
  ```

  Źródło: `experiments/test32/config.yaml`, `experiments/test32/metrics.yaml`, `docs/METHODS.md` §8. Wymaga K-54.

- [ ] **K-13** · NOWE, część Eryka · L272: `rotacje ($\pm 15^\circ$)` i L272: `dodanie szumu gaussowskiego ($\sigma_{max}=0.05$)`. Kod z paczki: obrót ±10°, `std_range=(0.02, 0.1)`. Po potwierdzeniu wstaw:

  ```latex
  rotacje ($\pm 10^\circ$)
  dodanie szumu gaussowskiego (odchylenie standardowe z~zakresu 0,02--0,1 pełnej skali)
  ```

  Źródło: `docs/source/eryk_experiments/unet_resnet34_run_2026-11-05_20-43-54/train.py`.

- [ ] **K-14** · I-11, I-12, NOWE (SwinUNETR) · L275: `po których następowało wielomianowe zanikanie szybkości uczenia` → zamień cały akapit:

  ```latex
  W~bieżącym potoku modele SegFormer uczono optymalizatorem AdamW z~szybkością uczenia $5 \times 10^{-5}$ i~zanikaniem wag $5 \times 10^{-2}$, z~automatyczną mieszaną precyzją (ang.~\textit{Automatic Mixed Precision}, AMP) i~przycinaniem normy gradientu do 1,0. Akumulacja gradientu dawała efektywny rozmiar paczki 32 na karcie RTX~3060 (12~GB) i~30 na Tesla~P100 (Testy~24 i~25). Harmonogram obejmował 15~epok rozgrzewki (\textit{warmup}), a~następnie zanikanie cosinusowe, łącznie 80~epok (60 dla ekspertów binarnych) bez wczesnego zatrzymania. Wcześniejsze przebiegi (Testy 3--15) kończono wcześniej, gdy metryka walidacyjna przestawała rosnąć; liczbę wykonanych epok podano w~tabeli~\ref{tab:run_settings}. Model SwinUNETR uczono przez 300~epok (20~epok rozgrzewki) z~szybkością uczenia $1 \times 10^{-4}$, zanikaniem wag $1 \times 10^{-5}$ i~paczką obejmującą jeden wolumen.
  ```

  Źródło: `configs/base.yaml`, `octseg/train.py`, CSV (`epochs_logged`, `batch_size`, `accum_steps`), `experiments/test32/config.yaml`.

- [ ] **K-15** · NOWE · L280: `(tło stanowi $>98\%$ pikseli)` → wstaw:

  ```latex
  (tło stanowi ok.~97,9\% pikseli zbioru treningowego)
  ```

  Źródło: obliczenie z wag dynamicznych `[0,00921245; 1,03819163; 1,54269683; 1,40989909]` (CNN, kolumna `class_weights`; ten sam zbiór treningowy): udział tła = (1/w₀)/Σ(1/wᵢ).

- [ ] **K-16** · NOWE · wzór podaje indeks Tversky'ego, a nie stratę. L290: `TL(p, \hat{y}) = \frac{\sum p_i \hat{y}_i}` → zamień całą linię i dopisz pod równaniem znaczenie symboli:

  ```latex
      TL(p, g) = 1 - \frac{\sum p_i g_i}{\sum p_i g_i + \alpha \sum p_i (1-g_i) + \beta \sum (1-p_i) g_i}
  ```

  ```latex
  gdzie $p_i$ to przewidziane prawdopodobieństwo klasy, a~$g_i$ maska referencyjna; stratę uśrednia się po trzech klasach płynu, z~pominięciem tła.
  ```

  Źródło: `octseg/losses.py` (`TverskyLoss`).

- [ ] **K-17** · I-27 · po L292: `co oznacza dziewięciokrotnie silniejsze karanie pominięcia patologii` dopisz akapit:

  ```latex
  Obie składowe łączono z~wagami 0,5. Wagi klas $\alpha_t$ wyznaczano jako odwrotność liczby pikseli danej klasy z~wygładzaniem Laplace'a, z~ograniczeniem wagi tła do 0,2 (dla zbioru RETOUCH waga tła wynosi ok.~0,009, więc ograniczenie nie jest aktywne). Wyjątkiem jest Test~25, w~którym użyto stałych wag 0,2, 5,0, 2,0 i~2,0, $\gamma = 2$ oraz $\alpha = 0{,}2$ i~$\beta = 0{,}8$. Osobne ustawienia mają też eksperci binarni: ekspert IRF używa stałych wag 1 i~8, $\gamma = 2$, $\alpha = 0{,}3$ i~$\beta = 0{,}7$, a~eksperci SRF i~PED z~Testu~34 straty Dice i~entropii krzyżowej bez wag klas. Funkcja \textit{Boundary Loss} nie wchodzi w~skład końcowej konfiguracji ze względu na niestabilność treningu zaobserwowaną w~Teście~13.
  ```

  Źródło: `octseg/train.py` (`calculate_dynamic_weights`), `configs/base.yaml`, `experiments/test25/config.yaml`, CSV (`use_boundary_loss`: true w test13).

- [ ] **K-18** · I-09 · L297: `Dla klasy IRF przyjęto próg 0.30, natomiast dla klas SRF oraz PED wartość 0.40.`, L298: `zastosowanie operacji otwarcia` i L299: `o~polu mniejszym niż 50~px` → zamień te trzy punkty listy:

  ```latex
   \item \textbf{Progi decyzyjne:} w~bieżącym potoku próg dla klasy IRF wynosi 0,30, a~dla SRF i~PED 0,80; klasa IRF zapisywana jest jako ostatnia. Progi pozostałych przebiegów podano w~tabeli~\ref{tab:run_settings}.
   \item \textbf{Separacja morfologiczna:} otwarcie (\textit{opening}) elementem $3 \times 3$, stosowane wyłącznie do klasy IRF.
   \item \textbf{Filtracja powierzchniowa:} usuwanie spójnych składowych mniejszych niż 80~px (12~px dla masek eksperta IRF).
  ```

  Źródło: `configs/base.yaml`, `octseg/postprocess.py`.

- [ ] **K-19** · I-05, I-09, I-12 · po L301: `\end{itemize}` wstaw tabelę ustawień (proweniencja wszystkich wierszy transformerowych):

  ```latex
  \begin{table}[htbp]
      \centering
      \footnotesize
      \caption{Ustawienia przebiegów transformerowych. Progi i~minimalny rozmiar regionu w~kolejności IRF/SRF/PED; jedna wartość oznacza wspólne ustawienie. W~Testach 28 i~34 oraz w~wariancie Testu~26 z~filtrem 3D dodatkowo usuwano komponenty obejmujące mniej niż 2~przekroje i~wyłączono wyostrzanie PED. Próg w~Teście~34 dotyczy pewności po kalibracji. $^*$~Ekspert IRF: Tesla~P100.}
      \label{tab:run_settings}
      \begin{tabular}{lllll}
          \toprule
          Test & GPU & Epoki & Progi & Min. region [px] \\
          \midrule
          9 & RTX 3060 & 36 & argmax & 100 \\
          10 (B3) & RTX 3060 & 34 & argmax & 50 \\
          11-gold & RTX 3060 & 40 & argmax & 50 \\
          13 & RTX 3060 & 58 & 0,35/0,50/0,50 & 50 \\
          14 & RTX 3060 & 66 & 0,50/0,50/0,50 & 75 \\
          18, 19 & RTX 3060 & 80 & 0,30/0,40/0,40 & 50 \\
          20 & RTX 3060 & 80 & 0,30/0,80/0,80 & 80 \\
          21 (RETFound) & RTX 3060 & 80 & 0,30/0,80/0,80 & 80 \\
          24 (SAM) & P100 & 80 & 0,30/0,80/0,80 & 80 \\
          25 (ASAM) & P100 & 80 & 0,25/0,80/0,80 & 20/80/80 \\
          26 (baza: 24) & P100 & 60 (ekspert) & 0,25/0,80/0,80 & 12/80/80 \\
          27 (RETFound) & P100 & 25 & 0,30/0,80/0,80 & 80 \\
          28 (baza: 27) & P100 & ekspert z~Testu 26 & 0,25/0,80/0,80 & 12/80/80 \\
          29 (baza: 19) & RTX 3060 & 60 (ekspert) & 0,25/0,80/0,80 & 12/80/80 \\
          30, 31 (RETFound) & RTX 3060 & 25 & 0,30/0,80/0,80 & 80 \\
          32 (SwinUNETR 3D) & RTX 3060 & 300 & 0,30/0,80/0,80 & 80 \\
          33 (2D) & RTX 3060 & 80 & 0,30/0,80/0,80 & 80 \\
          34 (3 eksperci) & RTX 3060$^*$ & 60 & 0,50 & 12/80/80 \\
          \bottomrule
      \end{tabular}
  \end{table}
  ```

  Źródło: CSV (`gpu`, `epochs_logged`, `expert_epochs_logged`, `thr_*`, `min_region_size`), `docs/EXPERIMENTS.md` (test19, test26, test29), `git show 4657305:experiments/test{9,10,11-gold,13,14,18}/{config,eval}.py`, `experiments/test32/{config.yaml,experiment.log}`, `experiments/test33/{config.yaml,experiment.log}`, `experiments/test34/test/config.yaml`, `experiments/test34/experts/*/experiment.log`.

- [ ] **K-20** · NOWE, I-21 · L309: `pochodzą z~późniejszych warstw enkodera (\textbf{indeksy 6 lub 7})` → wstaw (MiT-B2 ma etapy po 3, 4, 6 i 3 bloki, więc 6 i 7 to środek enkodera):

  ```latex
  pochodzą ze środkowej części enkodera (\textbf{bloki 6 i~7} z~16 bloków numerowanych od 0; blok~6 kończy drugi etap MiT-B2, a~blok~7 rozpoczyna trzeci)
  ```

  Źródło: konfiguracja `nvidia/mit-b2` (`depths: [3, 4, 6, 3]`), `docs/METHODS.md` §5.

- [ ] **K-21** · NOWE · L311: `zastosowanie korekcji Gamma ($\gamma=0.5$), co znacząco zwiększyło kontrast wizualny najbardziej istotnych obszarów` → wstaw:

  ```latex
  normalizacja min--max każdej mapy przed nałożeniem na przekrój. Korekcję potęgową (wykładnik 0,6) stosowano wyłącznie w~zbiorczych siatkach predykcji
  ```

  Popraw też nagłówek punktu: L311: `\textbf{Interpolacja i~korekcja Gamma:}` → `\textbf{Interpolacja i~normalizacja:}`. Źródło: `git show 4657305:experiments/test18/attention_visualizer.py` l. 114–123, `eval.py` l. 264; `octseg/viz.py` (`ATTENTION_CONTRAST: 0.6`).

- [ ] **K-22** · NOWE · L312: `automatyczny wybór najbardziej reprezentatywnych przypadków klinicznych o~wysokim współczynniku IoU` → wstaw:

  ```latex
  automatyczny wybór dla każdej klasy przekroju testowego o~największej powierzchni danej patologii w~masce referencyjnej
  ```

  Źródło: `octseg/viz.py` (`select_vis_indices`).

### Rozdział 5 — metryki, opis przebiegów, Tab. 5.1

- [ ] **K-23** · I-08 · L326: `dla wszystkich klas patologicznych` → wstaw `dla wszystkich klas, łącznie z~tłem`; L330: `gdzie $C=3$ to liczba analizowanych klas płynów (IRF, SRF, PED).` → wstaw:

  ```latex
  gdzie $C=4$ to liczba klas łącznie z~tłem; tak samo uśredniany jest mDice. Wartości IoU i~DSC każdej klasy wyznaczono z~globalnej macierzy pomyłek całego zbioru testowego. Ponieważ tło zawyża średnią, w~tabeli~\ref{tab:results_all} podano także średnie $\text{mIoU}_3$ i~$\text{mDSC}_3$ liczone tylko po klasach IRF, SRF i~PED.
  ```

  Źródło: `octseg/metrics.py` (`compute`), `docs/results/cnn_vs_transformer.md` §2.

- [ ] **K-24** · I-07, I-27 · po L332: `które mogłyby nienaturalnie zawyżyć wynik.` dopisz:

  ```latex
  Uzupełnia ją średnia odległość powierzchni (ang.~\textit{Average Surface Distance}, ASD). Obie metryki liczono w~pikselach na przekrojach przeskalowanych do $512 \times 512$, bez przeliczania na jednostki fizyczne, ponieważ po przeskalowaniu piksel odpowiada innej odległości dla każdego urządzenia. W~raportowanych wynikach pominięto przekroje, w~których dana klasa występuje tylko w~masce referencyjnej albo tylko w~predykcji (polityka \texttt{skip}). Walidacja podczas treningu przypisuje takim przypadkom karę 100~px (\texttt{penalty100}), dlatego jej wartości HD95 nie są porównywalne z~wynikami testowymi.
  ```

  Źródło: `octseg/metrics.py`, `docs/METHODS.md` §3.

- [ ] **K-25** · NOWE · opis Testu 2 jest sprzeczny z rysunkiem 5.1a. L337: `co skutkowało brakiem poprawy metryk w~fazie początkowej` → zamień cały akapit:

  ```latex
  W~Teście~2, prowadzonym bez rozgrzewki i~z~szybkością uczenia $1 \times 10^{-4}$, walidacyjne mIoU rosło od pierwszych epok (maksimum 0,7862 w~epoce~7), po czym w~epokach 24--25 załamało się do ok.~0,24 i~pozostało na tym poziomie do ok.~63.~epoki, mimo że funkcja kosztu nadal malała (Rysunek~\ref{fig:training_dynamics}a). W~kolejnych przebiegach wprowadzono rozgrzewkę (docelowo 15~epok) i~niższą szybkość uczenia, a~podobnego załamania nie zaobserwowano w~Teście~18 (Rysunek~\ref{fig:training_dynamics}b). Przebiegi różniły się także innymi ustawieniami, więc wpływu samej rozgrzewki nie wyizolowano.
  ```

  L344: `Niestabilność gradientu (Test 2) -- widoczny brak postępu w~fazie początkowej oraz oscylacje metryk.` → wstaw:

  ```latex
  Test 2 -- załamanie walidacyjnego mIoU w~epokach 24--25 i~powrót po ok.~65.~epoce.
  ```

  L354: `(a) przypadek z~niestabilnym gradientem` → wstaw `(a) przebieg z~załamaniem metryki walidacyjnej`. Źródło: `git show 4657305:experiments/test2/experiment.log` i `config.py`/`train.py`, `docs/thesis/test2/metrics.png`.

- [ ] **K-26** · I-15 · L359: `Skutkowało to spadkiem metryk na zbiorze walidacyjnym o~ponad 5\% względem modelu lżejszego.` → zamień cały akapit:

  ```latex
  W~Teście~10 enkoder MiT-B3 (44~mln parametrów) uzyskał na zbiorze testowym mIoU 0,6844 wobec 0,7529 dla MiT-B2 (Test~11-gold), choć najlepsze wyniki walidacyjne były zbliżone (0,7453 i~0,7430). W~najlepszym przebiegu B3 (Test~17, 80~epok) mIoU wyniosło 0,7109, a~mDice 0,8224, czyli praktycznie tyle samo co dla MiT-B2 w~bieżącym potoku (Test~20: 0,7125 i~0,8220). Większy enkoder nie przyniósł więc mierzalnej korzyści, dlatego w~dalszych badaniach użyto lżejszego wariantu \textbf{SegFormer-B2}.
  ```

  Źródło: CSV (test10, test11-gold, test17-standalone, test20).

- [ ] **K-27** · I-14 · L362: `Model optymalny wykorzystuje kontekst 2.5D oraz funkcję kosztu Tversky Loss.` → wstaw:

  ```latex
  Najwyższe wartości mIoU i~mDice wśród modeli transformerowych uzyskał Test~11-gold (0,7529 i~0,8521), pochodzący z~wcześniejszej wersji potoku i~nieodtworzony w~bieżącej. W~bieżącym potoku łączne mIoU i~mDice hybrydy z~Testu~26 z~filtrem 3D wyniosły 0,7239 i~0,8310, a~trzech ekspertów binarnych z~Testu~34 w~ustalonym z~góry wariancie głównym 0,7282 i~0,8324. W~ocenie per pacjent żaden z~tych układów nie ma jednak rozstrzygniętej przewagi nad pojedynczym modelem wieloklasowym z~Testu~20 (podrozdział~\ref{sec:experts}), dlatego nie wskazano najlepszego modelu bieżącego potoku. Ustawienia przebiegów zebrano w~tabeli~\ref{tab:run_settings}.
  ```

  Źródło: CSV, `experiments/reproduction_rtx3060/test26-calibrated/metrics.yaml`, `docs/results/three_experts_test.md`.

- [ ] **K-28** · I-05, I-08, I-12, I-14, I-16, I-28 · Tab. 5.1. L373: `\textbf{U-Net ResNet34} & \textbf{Wagi dynamiczne, CLAHE, TTA}`, L385: `Baseline referencyjny (Test 19)`, L394: `Single-slice Baseline (Test 9)` (Test 9 miał `USE_25D = True`), L389: `\textbf{0,7331} & \textbf{0,8385} & \textbf{0,7634}` (DSC skalibrowanego Testu 26 bez pokrycia w plikach) → zamień L368–L397 na:

  ```latex
      \scriptsize
      \setlength{\tabcolsep}{2.5pt}
      \begin{tabularx}{\textwidth}{lXccccccc}
          \toprule
          Metoda & Opis & mIoU & mDice & $\text{mIoU}_3$ & $\text{mDSC}_3$ & $\text{DSC}_{\text{IRF}}$ & $\text{DSC}_{\text{SRF}}$ & $\text{DSC}_{\text{PED}}$ \\
          \midrule
          \multicolumn{9}{l}{\textbf{Modele konwolucyjne (bez post-processingu)}} \\
          U-Net ResNet34 & 2D, Dice+BCE & 0,7556 & 0,8536 & 0,6808 & 0,8082 & 0,7520 & 0,8681 & 0,8044 \\
          U-Net ResNet34 & 2D, Dice+BCE (powtórzenie) & 0,7350 & 0,8389 & 0,6540 & 0,7889 & 0,7511 & 0,8555 & 0,7601 \\
          U-Net EfficientNet-B2 & 2D, Dice+BCE & 0,7267 & 0,8326 & 0,6429 & 0,7805 & 0,7140 & 0,8395 & 0,7879 \\
          U-Net scSE ResNet34 & 2.5D, Dice+BCE & 0,7204 & 0,8285 & 0,6346 & 0,7751 & 0,7332 & 0,8294 & 0,7628 \\
          U-Net++ ResNet34 & 2D, Tversky & 0,7170 & 0,8252 & 0,6300 & 0,7707 & 0,6991 & 0,8290 & 0,7839 \\
          \midrule
          \multicolumn{9}{l}{\textbf{Modele transformerowe -- wcześniejsza wersja potoku}} \\
          SegFormer-B2 & 2.5D (Test 11-gold) & 0,7529 & 0,8521 & 0,6777 & 0,8064 & 0,7483 & 0,8489 & 0,8220 \\
          SegFormer-B2 & 2.5D (Test 9) & 0,7409 & 0,8434 & 0,6620 & 0,7950 & 0,7384 & 0,8482 & 0,7983 \\
          SegFormer-B2 & bez 2.5D, wejście wielomodalne (Test 14) & 0,7405 & 0,8431 & 0,6610 & 0,7943 & 0,7501 & 0,8535 & 0,7793 \\
          SegFormer-B2 & 2.5D + Boundary Loss (Test 13) & 0,7186 & 0,8273 & 0,6332 & 0,7739 & 0,7269 & 0,8298 & 0,7650 \\
          SegFormer-B3 & 80 epok (Test 17) & 0,7109 & 0,8224 & 0,6227 & 0,7673 & 0,7461 & 0,7788 & 0,7770 \\
          SegFormer-B2 & Tversky 0,1/0,9 (Test 19) & 0,7029 & 0,8150 & 0,6133 & 0,7581 & 0,6958 & 0,8222 & 0,7564 \\
          SegFormer-B2 & High-Recall (Test 18) & 0,6990 & 0,8118 & 0,6085 & 0,7540 & 0,6800 & 0,8187 & 0,7634 \\
          SegFormer-B3 & 34 epoki (Test 10) & 0,6844 & 0,8014 & 0,5883 & 0,7398 & 0,7524 & 0,7750 & 0,6921 \\
          \midrule
          \multicolumn{9}{l}{\textbf{Modele transformerowe -- bieżący potok}} \\
          SegFormer-B2 & 2.5D, punkt odniesienia (Test 20) & 0,7125 & 0,8220 & 0,6258 & 0,7673 & 0,6914 & 0,8280 & 0,7824 \\
          SegFormer-B2 & 2D, ablacja Testu 20 (Test 33) & 0,7203 & 0,8277 & 0,6360 & 0,7747 & 0,6957 & 0,8370 & 0,7914 \\
          SegFormer-B2 & SAM-AdamW, $\rho=0{,}05$ (Test 24) & 0,7035 & 0,8142 & 0,6142 & 0,7572 & 0,6698 & 0,8383 & 0,7634 \\
          SegFormer-B2 & ASAM (Test 25) & 0,7005 & 0,8127 & 0,6094 & 0,7547 & 0,7056 & 0,8338 & 0,7246 \\
          Hybryda B2 + B0 & Test 24 + ekspert IRF (Test 26) & 0,7233 & 0,8306 & 0,6392 & 0,7783 & 0,7331 & 0,8383 & 0,7634 \\
          Hybryda B2 + B0 & Test 26 + filtr 3D & 0,7239 & 0,8310 & 0,6399 & 0,7787 & 0,7319 & 0,8387 & 0,7656 \\
          Hybryda B2 + B0 & Test 19 + ekspert IRF (Test 29) & 0,7142 & 0,8238 & 0,6274 & 0,7693 & 0,7224 & 0,8318 & 0,7537 \\
          3 $\times$ SegFormer-B0 & eksperci IRF, SRF, PED po kalibracji (Test 34) & 0,7282 & 0,8324 & 0,6447 & 0,7801 & 0,7041 & 0,8697 & 0,7664 \\
          B2 + 3 $\times$ B0 & Test 34, średnia z~Testem 24 & 0,7363 & 0,8394 & 0,6560 & 0,7897 & 0,7161 & 0,8535 & 0,7994 \\
          3 $\times$ SegFormer-B0 & Test 34 bez kalibracji (ablacja) & 0,7396 & 0,8417 & 0,6603 & 0,7927 & 0,7398 & 0,8701 & 0,7682 \\
          RETFound ViT-L/16 & LoRA + gałąź detali, 25 epok (Test 27) & 0,6868 & 0,8023 & 0,5931 & 0,7418 & 0,6623 & 0,8049 & 0,7583 \\
          RETFound ViT-L/16 & LoRA + gałąź detali, 80 epok (Test 21) & 0,6744 & 0,7936 & 0,5764 & 0,7302 & 0,6767 & 0,7595 & 0,7544 \\
          RETFound ViT-L/16 & LoRA bez gałęzi detali (Test 30) & 0,6057 & 0,7333 & 0,4889 & 0,6519 & 0,5480 & 0,7446 & 0,6632 \\
          RETFound ViT-L/16 & zamrożony enkoder (Test 31) & 0,5801 & 0,7125 & 0,4547 & 0,6241 & 0,6106 & 0,5876 & 0,6742 \\
          Hybryda RETFound + B0 & Test 27 + ekspert IRF, filtr 3D (Test 28) & 0,7096 & 0,8211 & 0,6217 & 0,7660 & 0,7324 & 0,8058 & 0,7597 \\
          SwinUNETR 3D & 300 epok (Test 32) & 0,5695 & 0,7009 & 0,4401 & 0,6085 & 0,6474 & 0,6583 & 0,5198 \\
          \bottomrule
      \end{tabularx}
  ```

  Nie pogrubiaj wierszy Testu 34 i nie nazywaj ich najlepszym modelem: wynik per pacjent jest nierozstrzygnięty, a wariant bez kalibracji to ablacja.
  Źródło: CSV, `experiments/test32/metrics.yaml`, `experiments/test33/metrics.yaml`, `experiments/test34/test/*/metrics.yaml`, `experiments/reproduction_rtx3060/test26-calibrated/metrics.yaml` (wiersz „Test 26 + filtr 3D”), CNN (A01, A02, A12, A06, A15; `docs/results/cnn_vs_transformer.md` §3). Średnie 3-klasowe modeli transformerowych obliczone z kolumn per klasa.
  - [ ] Przed wklejeniem: zgoda Eryka na zamianę dotychczasowych ośmiu wierszy CNN (B-01).

- [ ] **K-29** · I-13 · nowa podsekcja po tekście Testu 28, czyli po L403: `ponieważ wizualizator obsługuje wyłącznie enkoder SegFormer.`:

  ```latex
  \subsection{Natywny model 3D SwinUNETR (Test 32)}
  Model SwinUNETR 3D trenowano przez 300~epok na karcie RTX~3060 (szczytowe zużycie pamięci w~treningu 6717~MB). Do oceny wybrano punkt kontrolny o~najwyższym mIoU walidacyjnym (0,5817, epoka~230). Na zbiorze testowym uzyskał on mIoU 0,5695, mDice 0,7009, mHD95 97,09~px i~mASD 32,49~px, a~DSC dla klas IRF, SRF i~PED wyniósł odpowiednio 0,6474, 0,6583 i~0,5198. Jest to wynik wyraźnie gorszy niż SegFormer-B2 przy tych samych progach i~minimalnym rozmiarze regionu (Test~20: mIoU 0,7125, mDice 0,8220, mHD95 72,63~px). Porównanie nie izoluje wpływu architektury, ponieważ model 3D przetwarzał przekroje o~rozdzielczości $256 \times 256$ i~uczył się na 56~wolumenach zamiast na pojedynczych przekrojach.
  ```

  Źródło: `experiments/test32/metrics.yaml`, `experiments/test32/experiment.log`, CSV (test20).

- [ ] **K-30** · I-17, NOWE (post-processing) · L401: `w~identycznym potoku danych, funkcji kosztu i~post-processingu co modele SegFormer` → wstaw `z~tym samym podziałem danych, funkcją kosztu i~progami co Test~20 (bez wyostrzania PED)`; na końcu akapitu, po L401: `są zbliżone do modeli SegFormer-B2.`, dopisz:

  ```latex
  Pełny trening tej samej konfiguracji przez 80~epok (Test~21, RTX~3060) dał niższy wynik: mIoU 0,6744 i~mDice 0,7936. W~ablacjach trenowanych przez 25~epok usunięcie gałęzi detali obniżyło mIoU do 0,6057 (Test~30), a~zamrożenie enkodera do 0,5801 (Test~31). Testy 30 i~31 wykonano na innej karcie i~z~innym harmonogramem szybkości uczenia niż Test~27, więc różnice mają charakter orientacyjny.
  ```

  Źródło: CSV (test21, test27, test30, test31), `experiments/test27/config.yaml` (`PED_SHARPEN_FACTOR: 0.0`), `docs/EXPERIMENTS.md` „test30 / test31”.

- [ ] **K-31** · I-06, I-07 · L403: `(0,8058 wobec 0,8385)` → wstaw `(0,8058 wobec 0,8387)`; L403: `(78,63 wobec 93,25~mm) i~mASD (23,39 wobec 24,24~mm)` → wstaw:

  ```latex
  (78,63 wobec 93,25~px) i~mASD (23,39 wobec 24,24~px)
  ```

  Źródło: CSV (test26, test28), `experiments/reproduction_rtx3060/test26-calibrated/metrics.yaml` (SRF 0,8387); jednostka: `octseg/metrics.py`.

- [ ] **K-32** · I-14, NOWE (czułości nie zmierzono) · L406: `Porównanie modelu optymalnego z~modelem wysokiej czułości (Test 18)` → zamień cały akapit:

  ```latex
  W~tabeli~\ref{tab:test11_vs_test18} porównano Test~11-gold z~wariantem High-Recall (Test~18). W~Teście~18 zmieniono jednocześnie parametry funkcji Tversky (z~$\alpha=0{,}3$, $\beta=0{,}7$ na $\alpha=0{,}1$, $\beta=0{,}9$), sposób progowania i~długość treningu. Wszystkie metryki pokrycia i~mHD95 uległy pogorszeniu. Czułości (\textit{recall}) nie mierzono bezpośrednio, dlatego zakładany wzrost wykrywalności małych cyst pozostaje hipotezą.
  ```

  L414: `Metryka & Model optymalny & Model High-Recall & Różnica \\` → wstaw `Metryka & Test 11-gold & Test 18 (High-Recall) & Różnica \\`.
  Źródło: `git show 4657305:experiments/test11-gold/train.py` l. 155, CSV, `octseg/metrics.py` (brak metryki recall).

### Rozdział 5 — czasy i pamięć (RTX 3060 jako główna)

- [ ] **K-33** · I-19, I-20, NOWE (precyzja) · L431: `Pomiary zrealizowano w~jednolitym środowisku sprzętowym opartym na akceleratorze \textbf{NVIDIA Tesla P100} (16~GB VRAM, architektura Pascal, obliczenia w~precyzji FP16)` → zamień to zdanie i następne (o i5-8600):

  ```latex
  Główne pomiary wykonano na karcie \textbf{NVIDIA GeForce RTX 3060} (12~GB VRAM) bez innych obciążeń, z~synchronizacją zegarów CUDA (\texttt{torch.cuda.synchronize()}) i~po pięciu wywołaniach rozgrzewających. Modele 2D mierzono bez automatycznej mieszanej precyzji, a~SwinUNETR z~AMP, czyli tak jak podczas ewaluacji. Uzupełniająco zmierzono czas na procesorze tej samej stacji, Intel Core i5-11400 (6~wątków PyTorch). Pomiary na karcie Tesla~P100 zestawiono w~załączniku.
  ```

  Źródło: BENCH (`role = primary`), `octseg/benchmark.py` i `octseg/postprocess.py` (brak `autocast`), `octseg/evaluate3d.py` (`autocast`).

- [ ] **K-34** · I-18, I-19, I-20, I-22, I-28, NOWE (FP16) · Tab. 5.3. L436: `pomiary na akceleratorze NVIDIA Tesla P100 16~GB, precyzja FP16`, L444: `51,16$^*$ & 336,13 & 19,6 & 931,3`, L454: `$^\ddagger$ Pomiary z~3 listopada 2026` → zamień L433–L457 na:

  ```latex
  \begin{table}[htbp]
      \centering
      \small
      \caption{Liczba parametrów, średni czas wnioskowania na przekrój i~szczytowe zużycie VRAM na karcie NVIDIA GeForce RTX 3060 12~GB.}
      \label{tab:performance_stats}
      \begin{tabularx}{\textwidth}{>{\raggedright\arraybackslash}Xcccc}
          \toprule
          Architektura & Parametry [mln] & Forward [ms] & Potok [ms] & VRAM [MB] \\
          \midrule
          SegFormer MiT-B0 (ekspert IRF) & 3,71 & 11,44 & 70,73 & 408,3 \\
          SegFormer MiT-B2 & 27,35 & 29,52 & 201,71 & 932,1 \\
          SegFormer Hybryda (B2 + B0) & 31,06 & -- & 277,53 & 1057,3 \\
          RETFound-OCT ViT-L/16 & 308,40 (4,25)$^\dagger$ & 150,55 & 956,34 & 1730,2 \\
          SwinUNETR 3D$^\ddagger$ & 62,19 & 63,98 & 131,13 & 6334,9 \\
          \bottomrule
      \end{tabularx}
      \vspace{0.2cm}
      \footnotesize
      \raggedright
      Modele 2D: 50~przekrojów, wejście $512 \times 512$. Potok obejmuje TTA i~post-processing; czas hybrydy zmierzono bezpośrednio dla obu sieci.\\
      $^\dagger$ W~nawiasie liczba parametrów uczonych (adaptery LoRA $r=16$, gałąź detali i~dekoder).\\
      $^\ddagger$ Średnia z~3~wolumenów po 128~przekrojów, podzielona przez liczbę przekrojów; cały wolumen: 8189~ms (forward) i~16\,785~ms (potok). Wolumeny przetwarzano w~rozdzielczości $256 \times 256$, z~TTA ograniczonym do odbicia poziomego i~z~AMP, dlatego czasów na przekrój nie można wprost porównywać z~modelami 2D.\\
      Procesor (6~wątków, 20~przekrojów): SegFormer MiT-B2 -- forward 675,63~ms, potok 4559,50~ms; hybryda -- potok 5630,87~ms.
  \end{table}
  ```

  Źródło: BENCH (wiersze 2026-12-17), `experiments/benchmarks/2026-12-25_15-45-00_bench-swin3d-gpu/benchmark.yaml`, `docs/EXPERIMENTS.md` „Benchmarki RTX 3060”; 4,25 mln = LoRA + gałąź detali + dekoder (`docs/EXPERIMENTS.md`, test30: 3,67 mln bez gałęzi). Usunięte wiersze: U-Net ResNet34 (brak pomiaru porównywalną metodą), nnU-Net (B-02).

- [ ] **K-35** · I-20 · L462: `(320,3~MB VRAM dla czystej inferencji, 407,4~MB dla pełnego potoku). Czas przejścia w~przód wynosi zaledwie 11,27~ms, co odpowiada przepustowości 88,8 klatki na sekundę (FPS).` → wstaw:

  ```latex
  (321,2~MB VRAM dla samego przejścia w~przód, 408,3~MB dla pełnego potoku). Czas przejścia w~przód wynosi 11,44~ms, a~pełnego potoku 70,73~ms.
  ```

- [ ] **K-36** · I-20, I-28, NOWE (złożoność) · L463: `Posiadając liczbę parametrów porównywalną z~klasycznym modelem U-Net ResNet34 (24,44~mln) oraz nnU-Net (31,17~mln), model B2 realizuje forward pass w~czasie 39,89~ms (25,1 FPS) przy alokacji poniżej 1~GB VRAM (931,3~MB).` → wstaw:

  ```latex
  Przy liczbie parametrów zbliżonej do modelu U-Net ResNet34 (24,43~mln dla wejścia jednokanałowego, 24,44~mln dla trzech kanałów) model B2 wykonuje przejście w~przód w~29,52~ms, a~pełny potok w~201,71~ms, przy szczytowym zużyciu 932,1~MB VRAM.
  ```

  L463: `SegFormer unika problemu kwadratowego wzrostu złożoności obliczeniowej względem rozdzielczości obrazu` → wstaw (złożoność to O(N²/R), nadal kwadratowa):

  ```latex
  SegFormer zmniejsza koszt samouwagi z~$O(N^2)$ do $O(N^2/R)$, gdzie $R$ to współczynnik redukcji sekwencji~\cite{xie2021segformer}
  ```

  Źródło: BENCH, CNN (`params_m`), Xie i in. 2021.

- [ ] **K-37** · I-19 · L464: `Narzut pamięciowy wzrasta minimalnie do 931,3~MB VRAM` i L464: `Czas pełnego potoku (336,13~ms) pozwala na przetwarzanie przekroju z~prędkością 2,98 FPS` → wstaw odpowiednio:

  ```latex
  Szczytowe zużycie pamięci wynosi 1057,3~MB VRAM
  Zmierzony czas pełnego potoku (277,53~ms) odpowiada ok.~3,6 przekroju na sekundę
  ```

- [ ] **K-38** · I-20 · L465: `Skutkuje to czasem forward pass wynoszącym 175,84~ms (5,69~FPS) oraz czasem potoku rzędu 1157,77~ms (0,86~FPS) przy zajętości 1,73~GB VRAM.` → wstaw:

  ```latex
  Przejście w~przód trwa 150,55~ms, a~pełny potok 956,34~ms na przekrój, przy szczytowym zużyciu 1730,2~MB VRAM.
  ```

  L465: `redukuje liczbę wag podlegających douczaniu do 4,25~mln parametrów (zaledwie 1,38\% wagi modelu)` jest poprawne liczbowo, zostaje. Źródło K-35, K-37, K-38: BENCH (wiersze `rtx3060`).

- [ ] **K-39** · I-20 · L469: `Dla modelu SegFormer-B2 czas potoku (262,00~ms) jest ponad sześciokrotnie dłuższy niż czas forward pass (39,89~ms).` → wstaw:

  ```latex
  Dla modelu SegFormer-B2 czas potoku (201,71~ms) jest ponad sześciokrotnie dłuższy niż czas forward pass (29,52~ms).
  ```

- [ ] **K-40** · NOWE · L471: `trzykrotnego przejścia w~przód przez sieć neuronową` → wstaw (3 skale × oryginał i odbicie):

  ```latex
  sześciu przejść w~przód przez sieć neuronową (każda skala dla obrazu oryginalnego i~odbitego poziomo)
  ```

  Źródło: `octseg/postprocess.py` (`predict_logits`).

- [ ] **K-41** · I-09 · L474: `(20--80 pikseli)` → wstaw:

  ```latex
  (80~pikseli, a~dla masek eksperta IRF 12~pikseli)
  ```

  Źródło: `configs/base.yaml` (`MIN_REGION_SIZE`, `HYBRID_IRF_MIN_REGION_SIZE`).

- [ ] **K-42** · I-18 · L478: `Przeprowadzony test na 6-rdzeniowym procesorze Intel Core i5-8600 wykazał, że pojedynczy forward pass modelu SegFormer-B2 trwa 8,11~s, a~pełny potok kliniczny osiąga 29,96~s (38,09~s dla potoku hybrydowego).` → wstaw:

  ```latex
  Test na 6-rdzeniowym procesorze Intel Core i5-11400 (6~wątków) wykazał, że pojedynczy forward pass modelu SegFormer-B2 trwa 0,68~s, a~pełny potok 4,56~s (5,63~s dla potoku hybrydowego).
  ```

  Źródło: BENCH (2026-12-17, `cpu_host`); procesor odczytany na zueps (`Win32_Processor`, 2026-12-17).

- [ ] **K-43** · I-18, I-20 · L480: `zajmuje od 25 do 80 minut` → wstaw `zajmuje od ok.~4~minut (SegFormer-B2, 49~przekrojów) do ok.~12~minut (hybryda, 128~przekrojów)`; L480: `(nawet klasy podstawowej, np. z~serii NVIDIA RTX 3060/4060 o~pamięci $\ge 6$~GB), na których analiza całego wolumenu skraca się do poniżej 45 sekund` → wstaw:

  ```latex
  (w~pracy zmierzono kartę NVIDIA RTX 3060), na których analiza wolumenu 128~przekrojów trwa ok.~26~s dla SegFormer-B2, ok.~36~s dla hybrydy i~ok.~122~s dla RETFound-OCT
  ```

  Źródło: obliczenie z BENCH: 49 × 4,5595 s = 3,7 min; 128 × 5,6309 s = 12,0 min; 128 × 201,71 / 277,53 / 956,34 ms = 25,8 / 35,5 / 122,4 s.

### Rozdziały 6–7

- [ ] **K-44** · I-14 · L484: `Uzyskana wartość współczynnika mDice dla modelu optymalnego (0,8521) świadczy o~wysokiej wiarygodności automatycznej segmentacji, co w~warunkach klinicznych może znacząco skrócić czas analizy wolumenów OCT przez lekarzy okulistów.` → wstaw:

  ```latex
  Najwyższy mDice wśród modeli transformerowych wyniósł 0,8521 (Test~11-gold), jednak wartość ta obejmuje klasę tła; średnia z~trzech klas płynu to 0,8064. Najlepszy model konwolucyjny osiągnął odpowiednio 0,8536 i~0,8082, a~dwa przebiegi tej samej konfiguracji U-Net różniły się o~0,0147 mDice. Przy siedmiu pacjentach testowych wyniki nie wskazują na przewagę żadnej z~rodzin architektur. Użyteczności klinicznej, w~tym oszczędności czasu lekarza, w~pracy nie badano.
  ```

  Źródło: CSV, CNN (A01, A02).

- [ ] **K-45** · NOWE · L490: `Analiza logów wykazała fundamentalny konflikt:` → wstaw `Możliwym wyjaśnieniem jest konflikt mechanizmów:`; L490: `co potwierdził wzrost metryki HD95` → wstaw:

  ```latex
  z~czym zgodny jest wzrost mHD95 (70,23~px wobec 67,31~px w~Teście~11-gold). Test~13 różnił się jednak także szybkością uczenia, progami i~skalami TTA, więc przyczyny nie wyizolowano
  ```

  Źródło: CSV (test11-gold, test13).

- [ ] **K-46** · I-16 · L493: `Wprowadzenie logiki 2.5D (agregacji przekrojów $t-1, t, t+1$) w~Teście 12 odegrało zasadniczą rolę w~redukcji fałszywych detekcji na granicy z~ciałem szklistym.` → wstaw:

  ```latex
  Kontekst 2.5D (przekroje $t-1, t, t+1$) stosowano od Testu~7, z~wyjątkiem Testów~14 i~33. Jego wpływ zmierzono w~ablacji (Test~33 wobec Testu~20), ale różnica nie została rozstrzygnięta (podrozdział~\ref{sec:ablation2d}). Kontekst 2.5D traktuje się więc jako element konfiguracji, a~nie potwierdzone źródło poprawy.
  ```

  Źródło: CSV (`use_25d`: true w test7), `docs/results/ablation_2d_test.md`. Następne zdanie tej linii zmienia K-67.

- [ ] **K-47** · I-06, I-07 · L497: `przyniosła radykalną redukcję błędów brzegowych` → zamień cały akapit:

  ```latex
  Do predykcji modelu hybrydowego (Test~26) zastosowano filtr wolumetryczny i~jednocześnie wyłączono wyostrzanie PED. Wskaźniki pokrycia praktycznie się nie zmieniły (mIoU 0,7239 wobec 0,7233, mDice 0,8310 wobec 0,8306), natomiast HD95 klasy SRF spadło z~93,25~px do 85,21~px. Średnie mHD95 zmalało nieznacznie, z~73,82~px do 72,71~px, ponieważ HD95 klasy IRF wzrosło z~52,60~px do 58,13~px; dla PED wyniosło 74,81~px wobec 75,63~px, a~mASD 23,14~px wobec 24,24~px. DSC klasy IRF wyniósł 0,7319 wobec 0,7331. Filtr ogranicza więc przede wszystkim odległe fałszywe detekcje SRF, kosztem błędu brzegowego klasy IRF.
  ```

  Źródło: `experiments/test26/metrics.yaml`, `experiments/reproduction_rtx3060/test26-calibrated/metrics.yaml` (RTX 3060). Wcześniejszy zapis z P100 jest zgodny (mHD95 72,69; `docs/EXPERIMENTS.md` „test26-calibrated”). Wartości 71,21 / 52,60 / 75,63 z opisu wariantu skalibrowanego nie mają pokrycia w plikach.

- [ ] **K-48** · NOWE · L499: `Zaobserwowany spadek metryk Dice i~IoU nie jest wynikiem degradacji jakości modelu, lecz świadomego przesunięcia punktu pracy w~stronę wyższej czułości (\textit{Recall}).` → wstaw:

  ```latex
  Konfigurację dobrano z~zamiarem przesunięcia punktu pracy w~stronę wyższej czułości (\textit{Recall}), ale czułości nie zmierzono, a~Dice spadł we wszystkich klasach.
  ```

  L499: `minimalizuje ryzyko utraty informacji o~początkowych stadiach obrzęku` → wstaw `silniej karze pominięcia; wpływ na wykrywanie wczesnych zmian wymaga osobnej oceny`. Źródło: CSV (test11-gold, test18), `octseg/metrics.py`.

- [ ] **K-49** · I-21 · L505: `na etapach 6 i~7` → wstaw `w~blokach 6 i~7`; L502: `z~poszczególnych etapów enkodera MiT` → wstaw:

  ```latex
  z~poszczególnych bloków enkodera MiT
  ```

- [ ] **K-50** · I-30, NOWE (rekord IRF) · L513: `wewnątrzsiatkowkowym` → `wewnątrzsiatkówkowym`; L513: `do rekordowej wartości \textbf{0,7331} (+6,33\% bezwzględnego zysku), ustanawiając nowy punkt odniesienia dla całego projektu` → wstaw (wyższy DSC IRF mają m.in. test2 0,7566, test11-gold 0,7483, U-Net A01 0,7520):

  ```latex
  do 0,7331 (wzrost o~6,33~punktu procentowego), czyli najwyższej wartości wśród hybryd z~jednym ekspertem IRF. Nie przekracza ona wyniku Testu~11-gold (0,7483). Wynik zależy też od progu i~czyszczenia masek: ten sam ekspert uzyskał w~Teście~34 0,7041 po kalibracji i~0,7398 bez niej. W~ocenie per pacjent (wariant z~filtrem 3D) zysk nie jest rozstrzygnięty: średnia różnica Dice płynu wynosi $+0{,}0175$, a~jej 95-procentowy przedział ufności od $-0{,}0323$ do $+0{,}0689$ (podrozdział~\ref{sec:scanners})
  ```

  Źródło: CSV, CNN, `experiments/test34/test/{calibrated,raw}/metrics.yaml`.

- [ ] **K-51** · I-13 · L594: `oraz wstępną walidację architektury SwinUNETR na standaryzowanym zbiorze danych RETOUCH.\@` → wstaw:

  ```latex
  i~RETFound-OCT oraz pełny trening i~ocenę modelu SwinUNETR 3D na zbiorze RETOUCH.\@
  ```

  L594: `Przeprowadzone badania wykazały, że modele oparte na mechanizmie uwagi stanowią wydajną alternatywę dla klasycznych sieci konwolucyjnych (CNN), oferując nie tylko wysoką precyzję ilościową, ale również nową jakość w~postaci interpretowalnych map atencji.` → wstaw:

  ```latex
  Najlepszy SegFormer-B2 (mIoU 0,7529) osiągnął wynik zbliżony do najlepszego modelu konwolucyjnego (U-Net ResNet34, 0,7556). Modele RETFound-OCT (najwyżej 0,6868 bez eksperta IRF) i~SwinUNETR 3D (0,5695) były od nich słabsze. Mapy uwagi SegFormera stanowią dodatkowe narzędzie jakościowej analizy predykcji.
  ```

  Źródło: CSV, CNN (A01), `experiments/test32/metrics.yaml`.

- [ ] **K-52** · I-14, I-15, I-16 · wnioski końcowe. L600: `Zastosowanie podejścia 2.5D znacząco poprawiło wyniki segmentacji`, L601: `Wykazano, że dalsze zwiększanie liczby parametrów (skalowanie do B3) prowadzi do szybkiego przeuczenia modelu`, L603: `pozwoliło na osiągnięcie najwyższej jakości segmentacji w~projekcie` → zamień te trzy punkty:

  ```latex
   \item \textbf{Kontekst przestrzenny:} Podejście 2.5D zastosowano w~większości modeli jako decyzję projektową, ale jego korzyści nie potwierdzono. W~ablacji (Test~33 wobec Testu~20) średnia różnica Dice płynu na pacjenta (2D minus 2.5D) wyniosła $-0{,}0304$, a~jej 95-procentowy przedział ufności od $-0{,}0970$ do $+0{,}0205$ zawiera zero (7~pacjentów, po jednym treningu na wariant), więc wynik jest nierozstrzygnięty. Nie potwierdzono też korzyści dla klasy SRF: jej łączne DSC było bez sąsiednich przekrojów wyższe (0,8370 wobec 0,8280). Natywny model 3D (SwinUNETR) nie poprawił wyników. Wpływ kontekstu wolumetrycznego pozostaje otwarty.
   \item \textbf{Skala architektury:} SegFormer-B3 nie przewyższył wariantu B2 (mIoU 0,7109 wobec 0,7125), dlatego przy 56~pacjentach treningowych wybrano mniejszy model B2.
   \item \textbf{Zespoły hybrydowe i~filtracja 3D:} Ekspert binarny IRF podniósł łączne DSC klasy IRF z~0,6698 do 0,7331, a~łączne mIoU z~0,7035 do 0,7233 (Test~26; 0,7239 z~filtrem 3D). Średni zysk na pacjenta względem modelu bazowego nie jest jednak rozstrzygnięty ($+0{,}0175$; 95-procentowy przedział ufności od $-0{,}0323$ do $+0{,}0689$; 7~pacjentów), więc przewagi hybrydy nie potwierdzono. Filtr obniżył HD95 klasy SRF o~8,04~px. Najwyższe mIoU spośród wszystkich transformerów (0,7529) ma Test~11-gold z~wcześniejszej wersji potoku.
   \item \textbf{Eksperci binarni zamiast modelu wieloklasowego:} Nie wykazano, że trzy osobne modele binarne (Test~34) są lepsze od jednego modelu wieloklasowego (Test~20). Średnia różnica Dice płynu na pacjenta wyniosła $-0{,}0126$, a~jej 95-procentowy przedział ufności od $-0{,}0844$ do $+0{,}0607$ zawiera zero, więc wynik jest nierozstrzygnięty i~nie dowodzi też, że eksperci są gorsi. Eksperci prawie nigdy nie zgłaszali tego samego piksela (0,0054\% pikseli zgłoszonych jako płyn), dlatego o~wyniku decydują sami eksperci i~próg pewności, a~nie reguła łączenia.
  ```

  Źródło: CSV (test11-gold, test17-standalone, test20, test24, test26, test33), `experiments/reproduction_rtx3060/test26-calibrated/metrics.yaml`, `docs/results/ablation_2d_test.md`, `docs/results/three_experts_test.md`, `experiments/test34/test/calibrated/overlap.yaml`.

- [ ] **K-53** · I-17, I-13, I-20, NOWE (przedtrenowanie) · kierunki dalszych prac. L610: `\textbf{1,6 miliona nieetykietowanych tomogramów OCT siatkówki}`, L610: `Pełna ocena wymaga dłuższego treningu (próba trwała 25 z~planowanych 80 epok)`, L611: `Dalsza optymalizacja pamięciowa architektury SwinUNETR 3D`, L612: `jest około 4,4 razy wolniejszy w~przejściu w~przód (175,84 wobec 39,89~ms)` → zamień L610–L612:

  ```latex
   \item \textbf{Modele fundamentalne (RETFound-OCT):} Ograniczeniem badań była niewielka liczba pacjentów treningowych (56). Zbadano więc model RETFound-OCT~\cite{zhou2023retfound}, przedtrenowany metodą maskowanego autokodowania (MAE) na 736\,442 nieetykietowanych skanach OCT i~dostosowany adapterami LoRA~\cite{hu2021lora}. Nie potwierdzono oczekiwanej przewagi: po 25~epokach uzyskano mIoU 0,6868, po 80~epokach 0,6744, wobec 0,7125 dla SegFormer-B2 (Test~20). Dalsze badania mogłyby objąć inny harmonogram szybkości uczenia oraz zbieżne, 80-epokowe ablacje gałęzi detali i~zamrożonego enkodera.
   \item \textbf{Natywna segmentacja wolumetryczna 3D:} Wytrenowany SwinUNETR 3D (mIoU 0,5695) ustępuje modelom SegFormer-B2 z~wejściem 2.5D (Test~20: 0,7125) i~2D (Test~33: 0,7203). Kierunkiem dalszych prac jest trening w~wyższej rozdzielczości niż $256 \times 256$ i~na większej liczbie wolumenów.
   \item \textbf{Systemy hybrydowe:} Ekspert IRF podniósł łączne DSC klasy IRF zarówno dla bazy SegFormer-B2 (Test~26), jak i~RETFound-OCT (Test~28: mIoU 0,7096). Dla bazy SegFormer-B2 zysk per pacjent nie jest rozstrzygnięty, a~Testu~28 nie oceniono w~ten sposób. Zastąpienie modelu wieloklasowego trzema ekspertami binarnymi (Test~34) i~uśrednienie ich z~modelem bazowym także nie dało rozstrzygniętej poprawy. Dalsze prace powinny objąć ocenę na większej liczbie pacjentów, powtórzenia z~różnymi ziarnami losowymi, porównanie modeli o~zbliżonej liczbie parametrów oraz dobór progu pod kątem Dice na danych niezależnych od zbioru testowego. Baza RETFound jest jednak ok.~5,1 razy wolniejsza w~przejściu w~przód (150,55 wobec 29,52~ms na RTX~3060). Otwarte pozostaje połączenie modelu konwolucyjnego z~transformerowym.
  ```

  Źródło: CSV, BENCH, `experiments/test32/metrics.yaml`; 736 442 OCT (1,6 mln to łącznie zdjęcia dna oka i OCT): <https://pmc.ncbi.nlm.nih.gov/articles/PMC10550819/>.

### Hybryda, ekspert IRF i aparaty (po porównaniu per pacjent, 2026-12-25)

Zmienione po tym porównaniu: K-27 (L362), K-50 (L513), K-52 (L603), K-53 (L612). Bez zmian wystarczają: K-26 (L359), K-28 (L389), K-32 (L406, L414), K-44 (L484), K-47 (L497), K-51 (L594).
Wspólne źródło: `docs/results/scanner_comparison_test.md`, `docs/EXPERIMENTS.md` „Scanner comparison”. Odwołanie `sec:scanners` wymaga wklejenia podrozdziału z części 2, rozdz. 5.

- [ ] **K-57** · NOWE (uogólnianie) · L201: `Aby umożliwić skuteczną generalizację modeli głębokiego uczenia, konieczne było wdrożenie ustandaryzowanego potoku przetwarzania danych.` → wstaw:

  ```latex
  Aby zmniejszyć te różnice, wdrożono ustandaryzowany potok przetwarzania danych. Nie dowodzi to uogólniania modeli między aparatami: modele uczono na danych ze wszystkich trzech aparatów, a~wyniki per aparat (podrozdział~\ref{sec:scanners}) opierają się na dwóch lub trzech pacjentach testowych.
  ```

- [ ] **K-58** · NOWE (uogólnianie) · L358: `Skalowanie architektury a~generalizacja` → wstaw:

  ```latex
  Skalowanie architektury
  ```

- [ ] **K-59** · NOWE (najlepszy model, ekspert) · L403: `ustępuje najlepszemu zespołowi opartemu na SegFormer-B2` → wstaw `ustępuje zespołowi opartemu na SegFormer-B2`; L403: `Jakość segmentacji IRF wynika zatem z~wyspecjalizowanego eksperta, a~nie z~modelu bazowego.` → wstaw:

  ```latex
  Obie hybrydy korzystają z~tego samego eksperta i~tego samego progu 0,25, co tłumaczy zbliżone łączne wartości $\text{DSC}_{\text{IRF}}$. Są to wartości liczone po wszystkich pikselach zbioru testowego; Testu~28 nie oceniono per pacjent.
  ```

- [ ] **K-60** · NOWE (najlepszy model) · L463: `Stanowi optymalny kompromis pomiędzy głębokością reprezentacji semantycznej a~szybkością obliczeń.` → wstaw:

  ```latex
  Wariant pośredni pod względem liczby parametrów i~czasu obliczeń.
  ```

- [ ] **K-61** · NOWE (ogólna skuteczność) · L484: `Osiągnięte wyniki potwierdzają, że nowoczesne architektury transformerowe wykazują wysoką zdolność do modelowania złożonej morfologii patologii siatkówki.` → wstaw:

  ```latex
  Jakość segmentacji silnie zależy od pacjenta: dla hybrydy z~Testu~26 z~filtrem 3D Dice płynu na pacjenta testowego wynosi od 0 do 0,8492 (tabela~\ref{tab:per_patient}).
  ```

  Następne zdanie tej linii zmienia K-44.

- [ ] **K-62** · NOWE (najlepszy model) · L498: `Model optymalny vs High-Recall` → wstaw:

  ```latex
  Test 11-gold a~wariant High-Recall
  ```

- [ ] **K-63** · NOWE (ekspert) · L510: `Przełamanie bariery rozproszenia atencji: dedykowany ekspert binarny IRF` → wstaw `Dedykowany ekspert binarny IRF`; L511: `prowadziło do niekorzystnego kompromisu wagowego` → wstaw:

  ```latex
  mogło prowadzić do niekorzystnego kompromisu wagowego
  ```

- [ ] **K-64** · NOWE (ekspert) · L513, trzy fragmenty; koniec tej linii zmienia K-50.

  `Problem ten rozwiązano poprzez wdrożenie dedykowanego, dwustopniowego zespołu hybrydowego` → wstaw:

  ```latex
  Aby sprawdzić, czy ten kompromis można ograniczyć, zbudowano dwustopniowy zespół hybrydowy
  ```

  `Dzięki skupieniu całej pojemności modelu wyłącznie na płynie wewnątrzsiatkowkowym, ekspert zniwelował efekt uśredniania sygnału uwagi.` → wstaw (usuwa też literówkę z K-50):

  ```latex
  Ekspert uczy się wyłącznie płynu wewnątrzsiatkówkowego; wpływu tego zabiegu na mapy uwagi nie zbadano.
  ```

  `zaowocowało skokowym wzrostem współczynnika Dice dla klasy IRF z~poziomu 0,6698 (Test 24)` → wstaw:

  ```latex
  zwiększyło współczynnik Dice klasy IRF, liczony łącznie po wszystkich pikselach testowych, z~0,6698 (Test 24)
  ```

### Kontekst 2.5D (po ablacji 2D, 2026-12-26)

Zmienione po tej ablacji: K-10 (L212), K-19 (tabela ustawień), K-28 (Tab. 5.1), K-46 (L493), K-52 (L600), K-53 (L611). Bez zmian wystarczają: K-27 (L362: usuwa 2.5D z opisu „modelu optymalnego”) i K-28 (L394: Test 9 nie jest wariantem 2D, bo miał `USE_25D = True`; w tabeli nie wolno go nazywać „Single-slice Baseline”).
Test 14 też nie jest ablacją 2.5D: oprócz sąsiednich przekrojów zmienia cechy wejściowe, stratę i progi. Jedyną ablacją jest Test 33.
Wspólne źródło: `docs/results/ablation_2d_test.md`, `docs/EXPERIMENTS.md` „test33”. Odwołanie `sec:ablation2d` wymaga wklejenia podrozdziału z części 2, rozdz. 5.

- [ ] **K-65** · I-16 · L211: `dostarcza modelowi lokalnego kontekstu wolumetrycznego, co ułatwia odróżnienie szumu od rzeczywistych, ciągłych struktur płynowych (Rysunek~\ref{fig:logic_25d}).` → wstaw:

  ```latex
  dostarcza modelowi lokalnego kontekstu wolumetrycznego (Rysunek~\ref{fig:logic_25d}). Założono, że ułatwi to odróżnienie szumu od rzeczywistych, ciągłych struktur płynowych. Ablacja tego założenia nie potwierdziła ani nie wykluczyła (podrozdział~\ref{sec:ablation2d}), dlatego wejście 2.5D jest decyzją projektową, a~nie wykazaną zaletą metody.
  ```

- [ ] **K-66** · NOWE (niezmierzony efekt) · L490: `wprowadza naturalne wygładzenie sygnału przestrzennego` → wstaw (resztę linii zmienia K-45):

  ```latex
  może wprowadzać wygładzenie sygnału przestrzennego, czego jednak nie zmierzono
  ```

- [ ] **K-67** · NOWE („nawet” zakłada przewagę 2.5D) · L493: `Jednak weryfikacja operacyjna wykazała, że nawet modele 2.5D generują sporadyczne, izolowane artefakty segmentacji` → wstaw:

  ```latex
  Modele 2.5D generują sporadyczne, izolowane artefakty segmentacji
  ```

### Trzej eksperci binarni (Test 34, 2026-12-26)

Zmienione po tym teście: K-14 (L275), K-17 (L292), K-19 (tabela ustawień), K-27 (L362), K-28 (Tab. 5.1), K-50 (L513), K-52 (L603, nowy punkt), K-53 (L612), K-59 (L403). Poprzednie wersje K-27, K-50 i K-52 podawały hybrydę z Testu 26 jako najwyższy wynik bieżącego potoku; to już nieprawda.
Bez zmian wystarczają: K-26, K-44 i K-51 (dotyczą Testu 11-gold), K-61 (zakres dla hybrydy), K-63 i K-64 (L510, L511, L513).
Wspólne źródło: `docs/results/three_experts_test.md`, `docs/EXPERIMENTS.md` „test34”. Odwołanie `sec:experts` wymaga wklejenia podrozdziału z części 2, rozdz. 5.

- [ ] **K-68** · NOWE (odejście od modelu wieloklasowego) · L511: `stało się bezpośrednią motywacją do odejścia od paradygmatu monolitycznego modelu wieloklasowego.` → wstaw (dalszy ciąg linii zmienia K-63):

  ```latex
  było motywacją do sprawdzenia osobnych modeli binarnych. Wyniki nie rozstrzygają, czy takie modele mogą zastąpić model wieloklasowy (podrozdział~\ref{sec:experts}).
  ```

- [ ] **K-69** · NOWE (rola MiT-B0) · L462: `Taka charakterystyka predestynuje ten wariant do roli wyspecjalizowanego, pomocniczego modelu eksperckiego.` → wstaw:

  ```latex
  W~pracy użyto tego wariantu jako eksperta binarnego. Przewagi układów z~ekspertami nad pojedynczym modelem wieloklasowym nie potwierdzono (podrozdział~\ref{sec:experts}).
  ```

### Bibliografia (`docs/thesis/bibliografia.bib`)

- [ ] **K-70** · NOWE · kalibracja Platta (podrozdział `sec:experts`): dodaj dwa wpisy:

  ```bibtex
  @incollection{platt2000probabilities,
    title={Probabilities for {SV} Machines},
    author={Platt, John C.},
    booktitle={Advances in Large-Margin Classifiers},
    publisher={The MIT Press},
    pages={61--74},
    year={2000},
    doi={10.7551/mitpress/1113.003.0008}
  }

  @article{mehrtash2020calibration,
    title={Confidence Calibration and Predictive Uncertainty Estimation for Deep Medical Image Segmentation},
    author={Mehrtash, Alireza and Wells, William M. and Tempany, Clare M. and Abolmaesumi, Purang and Kapur, Tina},
    journal={IEEE Transactions on Medical Imaging},
    volume={39},
    number={12},
    pages={3868--3878},
    year={2020},
    doi={10.1109/TMI.2020.3006437}
  }
  ```

  Źródło: rekordy Crossref obu DOI.

- [ ] **K-54** · I-23 · wpis `hatamizadeh2022swinunetr` ma złe miejsce i strony (l. 50–56: „WACV”, „574–584”). Zamień go i dodaj wpis `tang2022swin`:

  ```bibtex
  @inproceedings{hatamizadeh2022swinunetr,
    title={Swin {UNETR}: Swin Transformers for Semantic Segmentation of Brain Tumors in {MRI} Images},
    author={Hatamizadeh, Ali and Nath, Vishwesh and Tang, Yucheng and Yang, Dong and Roth, Holger R and Xu, Daguang},
    booktitle={Brainlesion: Glioma, Multiple Sclerosis, Stroke and Traumatic Brain Injuries},
    series={Lecture Notes in Computer Science},
    pages={272--284},
    year={2022},
    doi={10.1007/978-3-031-08999-2_22}
  }

  @inproceedings{tang2022swin,
    title={Self-Supervised Pre-Training of Swin Transformers for {3D} Medical Image Analysis},
    author={Tang, Yucheng and Yang, Dong and Li, Wenqi and Roth, Holger R and Landman, Bennett and Xu, Daguang and Nath, Vishwesh and Hatamizadeh, Ali},
    booktitle={IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    pages={20698--20708},
    year={2022},
    doi={10.1109/CVPR52688.2022.02007}
  }
  ```

  Źródło: rekordy Crossref obu DOI.

- [ ] **K-55** · I-23 · wpis `ronneberger2015unet`, l. 25: „Fischer, Philipp arms” → `Fischer, Philipp`.

- [ ] **K-56** · I-23 · L386: `SAM-AdamW ($\rho=0,05$, Test 24)`: metody SAM i ASAM nie są cytowane. Wpisy `foret2021sam` i `kwon2021asam` już są w `.bib`; zacytuj je w nowej sekcji o SAM/ASAM (część 2, rozdz. 4). Brakuje wpisu Vaswani i in. 2017, wymaganego w planie; pobrać ze strony NeurIPS.

### Zablokowane: brak wartości w źródłach

- [ ] **B-01** · I-28 · L373–L380, np. L374: `U-Net ResNet34 & CLAHE, TTA & 0,7375 & 0,8406`. Brakuje logów i konfiguracji ośmiu wierszy CNN (CLAHE, TTA, 1024 px, MRS). Bez odpowiedzi Eryka zostaje zamiana z K-28.
- [ ] **B-02** · I-28 · nnU-Net: L117: `Implementację i~wyuczenie modelu bazowego nnU-Net`, L226: `W~eksperymentach wykorzystano konfigurację 2D`, L380: `0,7141 & 0,8332`, L447: `31,17`. Brakuje wersji, konfiguracji, foldu, logu i wyniku. Jeśli Eryk ich nie poda: usunąć wynik i opisać brak nnU-Netu jako odstępstwo od planu.
- [x] **B-03** · I-18 · nazwa procesora: zueps ma Intel Core i5-11400; wpisane w K-33 i K-42. Stare `i5-8600` (L431, L456, L478) usunąć.
- [x] **B-04** · NOWE · L185: `2674` jest poprawne, zostawić (policzone na zueps 2026-12-25). Cztery z 22 wolumenów Topcon mają mniej niż 128 przekrojów: TRAIN056 i TRAIN062 po 64, TRAIN060 123, TRAIN064 119; stąd 2816 − 142. Dopisać to jednym zdaniem w rozdz. 3; powód braku przekrojów nieznany.
- [ ] **B-05** · RETFound na CPU: brak pomiaru na stacji z RTX 3060. Liczby z L456: `17638,38~ms` pochodzą z serii 2026-11-13; podać je tylko w załączniku z P100.

---

## 2. Brakujący tekst (37 → co najmniej 50 stron)

Po każdym rozdziale skompiluj pracę i zapisz liczbę stron: rozdz. 2 ___ · 3 ___ · 4 ___ · 5 ___ · 6 ___ · 7 ___ · całość ___

### Początek pracy

- [ ] **Streszczenie i abstract**
  - cel, dane (RETOUCH, podział 56/7/7), porównywane rodziny modeli
  - główny wynik: SegFormer-B2 i U-Net ResNet34 bez rozstrzygniętej przewagi, SwinUNETR 3D wyraźnie słabszy
  - trzej eksperci binarni zamiast modelu wieloklasowego: wynik nierozstrzygnięty
  - słowa kluczowe po polsku i angielsku
  - źródło: K-28, K-51
- [ ] **Wykaz skrótów**
  - OCT, IRF, SRF, PED, RPE, DSC, IoU, HD95, ASD, TTA, AMP, LoRA, MAE, SAM/ASAM
  - źródło: `docs/METHODS.md`

### Rozdział 1

- [ ] **Hipotezy badawcze**
  - kontekst globalny pomaga w SRF i PED, cechy lokalne w IRF
  - większy model i przedtrenowanie na OCT poprawiają wynik przy małym zbiorze
  - model 3D korzysta z ciągłości między przekrojami
  - trzy osobne modele binarne mogą zastąpić jeden model wieloklasowy (Test 34: nierozstrzygnięte)
  - źródło: `docs/source/plan_pracy_OCT_segmentacja.docx` §6, `docs/results/cnn_vs_transformer.md` §1
- [ ] **Podział pracy między autorów**
  - które rozdziały i eksperymenty są czyje; po odpowiedzi promotora
  - źródło: `docs/source/plan_pracy_OCT_segmentacja.docx` §3

### Rozdział 2

- [ ] **Przegląd literatury o segmentacji płynów**
  - konkurs RETOUCH: zadania, urządzenia, najlepsze metody
  - prace na RETOUCH po 2019 r.; dlaczego ich wyników nie można wprost porównać (niejawny zbiór testowy)
  - źródło: `bibliografia.bib` (`retouch2019`, `isensee2021nnu`); nowe pozycje do wyszukania
- [ ] **Mechanizm samouwagi**
  - wzór na uwagę skalowaną, głowice, koszt O(N²)
  - ViT: łaty, kodowanie pozycyjne
  - źródło: `dosovitskiy2020vit`, Vaswani 2017 (do dodania)
- [ ] **SegFormer od środka**
  - nakładające się łaty, efektywna samouwaga O(N²/R), Mix-FFN, dekoder All-MLP
  - etapy MiT-B2: 3, 4, 6 i 3 bloki; różnice B0, B2, B3
  - źródło: `xie2021segformer`, `octseg/model.py`
- [ ] **Swin Transformer i SwinUNETR**
  - okna i okna przesunięte, dekoder w układzie U-Net
  - przedtrenowanie samonadzorowane enkodera
  - źródło: `hatamizadeh2022swinunetr`, `tang2022swin` (K-54), `docs/METHODS.md` §8
- [ ] **Modele fundamentalne i LoRA**
  - MAE i RETFound (736 442 skany OCT)
  - LoRA: macierze niskiego rzędu, co jest uczone
  - źródło: `zhou2023retfound`, `hu2021lora`, `docs/METHODS.md` §7

### Rozdział 3

- [ ] **Podział danych**
  - 70 jawnych wolumenów, podział po pacjentach, stratyfikacja po urządzeniu, ziarno 42
  - trening Cirrus/Spectralis/Topcon 19/19/18, walidacja 2/3/2, test 3/2/2
  - ryzyko małego zbioru testowego
  - źródło: `splits/*.txt`, `octseg/splits.py`
- [ ] **Pochodzenie obrazów PNG**
  - wykadrowane przekroje `cropped_images`; brak skryptu konwersji z `.mhd` w repo
  - liczba przekrojów na urządzenie, po rozstrzygnięciu B-04
  - źródło: `docs/METHODS.md` §1, `docs/GAP_ANALYSIS.md` P2-04
- [ ] **Niezrównoważenie klas**
  - udział tła ok. 97,9% i wagi klas
  - średnie pole i liczba regionów IRF/SRF/PED na przekrój
  - źródło: K-15, `experiments/test32/metrics.yaml` (`class_avg_pixel_area`, `class_avg_regions_gt`)
- [ ] **Augmentacje**
  - CLAHE, losowe kadrowanie 0,8–1,0, odbicie, obrót ±10°, deformacje, jasność/kontrast, szum, z prawdopodobieństwami
  - osobny zestaw dla 3D
  - źródło: `octseg/train.py` l. 121–129, `octseg/volume_data.py`

### Rozdział 4

- [ ] **Implementacja i środowisko**
  - RTX 3060 12 GB (główna), Tesla P100 16 GB (uzupełniająca); wersje bibliotek
  - struktura pakietu `octseg`, konfiguracje YAML, zapis przebiegów, ziarno i ograniczenia powtarzalności
  - zgodność ewaluacji między kartami
  - źródło: `docs/INFRASTRUCTURE.md`, `experiments/test20/requirements.txt`, `docs/EXPERIMENTS.md` „Reprodukcja na RTX 3060”
- [ ] **SAM i ASAM**
  - minimalizacja ostrości straty, dwa przejścia na krok, parametr ρ
  - konfiguracje Testów 24 i 25
  - źródło: `docs/METHODS.md` §2, `octseg/optim.py`, `foret2021sam`, `kwon2021asam`
- [ ] **RETFound-OCT z LoRA**
  - enkoder ViT-L/16, adaptery, gałąź detali MiT-B0, dekoder
  - warianty ablacji: pełny, bez gałęzi, zamrożony
  - źródło: `docs/METHODS.md` §7, `configs/retfound_*.yaml`
- [ ] **Ekspert IRF i łączenie masek**
  - model binarny MiT-B0, wagi 1:8, Tversky 0,3/0,7
  - 14 wariantów łączenia, reguła wyboru na walidacji, jednorazowa ocena testowa
  - filtr spójności 3D (przenieść opis algorytmu z §6.3)
  - eksperci SRF i PED oraz kalibracja Platta: opis metody jest w gotowym podrozdziale „Trzej eksperci binarni” (rozdz. 5)
  - źródło: `docs/METHODS.md` §4, `configs/irf_expert.yaml`, `experiments/test26/sweep.yaml`, `experiments/test29/sweep.yaml`

### Rozdział 5

- [ ] **Porównanie CNN i transformerów**
  - jedna tabela: DSC per klasa, HD95, ASD, parametry (część 3, T-01)
  - porównanie bez post-processingu po obu stronach: A01/A02 i test2/test5
  - rozrzut A01–A02 (0,0206 mIoU) jako skala niepewności
  - wybór najlepszego modelu na teście jako źródło optymizmu
  - źródło: `docs/results/cnn_vs_transformer.md` §4–5
- [ ] **Wyniki per klasa**
  - IRF: za mało regionów (np. test20 3,9 wobec 8,9 w masce)
  - SRF: wysoki DSC przy największym HD95; PED: największy rozrzut między przebiegami
  - źródło: CSV, `experiments/test*/metrics.yaml`
- [ ] **Wpływ SAM i ASAM**
  - Test 20 (0,7125) wyżej niż Test 24 (0,7035) i Test 25 (0,7005): zysku nie potwierdzono
  - różnice karty, wielkości paczki, a w Teście 25 także straty i progów
  - źródło: CSV, `docs/GAP_ANALYSIS.md` §5.2
- [ ] **Wyniki per pacjent i per aparat** (gotowe do wklejenia, np. po podsekcji o Testach 27 i 28)

  ```latex
  \subsection{Wyniki per pacjent i~per aparat}
  \label{sec:scanners}
  Skalibrowaną hybrydę (Test~26 z~filtrem 3D) porównano z~jej modelem bazowym (Test~24) osobno dla każdego z~siedmiu pacjentów testowych. W~obu modelach zastosowano to samo czyszczenie masek, w~tym filtr 3D i~minimalny region IRF 12~px, więc ich maski SRF i~PED są identyczne, a~różnice wynikają wyłącznie z~klasy IRF (próg 0,30 dla modelu bazowego i~0,25 dla eksperta). Miarą główną jest Dice płynu na pacjenta, liczony łącznie dla IRF, SRF i~PED przy wymaganej zgodności klasy. Przed obliczeniem wyników przyjęto, że poprawa jest potwierdzona, gdy średni zysk wynosi co najmniej 0,01, a~95-procentowy przedział ufności (sparowany bootstrap po pacjentach, 10\,000~losowań) nie zawiera zera.

  \begin{table}[htbp]
      \centering
      \footnotesize
      \setlength{\tabcolsep}{3pt}
      \caption{Dice per pacjent na zbiorze testowym: model bazowy (T24) i~skalibrowana hybryda (T26). Wartości SRF i~PED są wspólne dla obu modeli. Różnice obliczono z~wartości niezaokrąglonych.}
      \label{tab:per_patient}
      \begin{tabular}{llccccccc}
          \toprule
          & & \multicolumn{2}{c}{IRF} & SRF & PED & \multicolumn{3}{c}{Płyn łącznie} \\
          \cmidrule(lr){3-4} \cmidrule(lr){5-5} \cmidrule(lr){6-6} \cmidrule(lr){7-9}
          Aparat & Pacjent & T24 & T26 & T24 i T26 & T24 i T26 & T24 & T26 & Różnica \\
          \midrule
          Cirrus & 007 & 0,5524 & 0,6947 & brak w danych & brak w danych & 0,5524 & 0,6947 & $+0{,}1423$ \\
          Cirrus & 008 & 0,8230 & 0,8493 & 0,8479 & brak w danych & 0,8241 & 0,8492 & $+0{,}0251$ \\
          Cirrus & 020 & 0,6808 & 0,6368 & 0,8492 & 0,3890 & 0,7601 & 0,7542 & $-0{,}0059$ \\
          Spectralis & 034 & 0,6251 & 0,6577 & brak w danych & brak w danych & 0,6251 & 0,6577 & $+0{,}0326$ \\
          Spectralis & 041 & 0,1014 & 0,0000 & brak w danych & brak w danych & 0,1014 & 0,0000 & $-0{,}1014$ \\
          Topcon & 057 & \multicolumn{2}{c}{brak w danych} & 0,8017 & 0,8288 & 0,8230 & 0,8232 & $+0{,}0002$ \\
          Topcon & 062 & 0,4768 & 0,5064 & brak w danych & brak w danych & 0,4768 & 0,5064 & $+0{,}0296$ \\
          \midrule
          \multicolumn{2}{l}{Średnia ($n=7$)} & & & & & 0,5947 & 0,6122 & $+0{,}0175$ \\
          \bottomrule
      \end{tabular}
  \end{table}

  \begin{table}[htbp]
      \centering
      \footnotesize
      \caption{Średni Dice po pacjentach testowych każdego aparatu. W~nawiasie liczba pacjentów, u~których dany płyn występuje. Zestawienie ma charakter opisowy.}
      \label{tab:per_scanner}
      \begin{tabular}{llcccc}
          \toprule
          Aparat & Model & IRF & SRF & PED & Płyn łącznie \\
          \midrule
          Cirrus & Test 24 & 0,6854 (3) & 0,8486 (2) & 0,3890 (1) & 0,7122 (3) \\
          Cirrus & Test 26 & 0,7269 (3) & 0,8486 (2) & 0,3890 (1) & 0,7660 (3) \\
          \midrule
          Spectralis & Test 24 & 0,3633 (2) & brak w danych & brak w danych & 0,3633 (2) \\
          Spectralis & Test 26 & 0,3288 (2) & brak w danych & brak w danych & 0,3288 (2) \\
          \midrule
          Topcon & Test 24 & 0,4768 (1) & 0,8017 (1) & 0,8288 (1) & 0,6499 (2) \\
          Topcon & Test 26 & 0,5064 (1) & 0,8017 (1) & 0,8288 (1) & 0,6648 (2) \\
          \bottomrule
      \end{tabular}
  \end{table}

  Wynik jest nierozstrzygnięty. Średni Dice płynu na pacjenta wzrósł o~0,0175, ale 95-procentowy przedział ufności (od $-0{,}0323$ do $+0{,}0689$) zawiera zero, mimo że DSC klasy IRF liczone łącznie po wszystkich pikselach wzrosło z~0,670 do 0,732. Hybryda poprawiła wynik wyraźnie u~czterech pacjentów (tabela~\ref{tab:per_patient}), a~u~piątego różnica jest pomijalna ($+0{,}0002$). Pogorszyła go u~dwóch: nieznacznie u~pacjenta 020 z~aparatu Cirrus i~o~0,1014 u~pacjenta 041 z~aparatu Spectralis. Ten ostatni ma w~oryginalnych maskach tylko 384~piksele IRF i~hybryda nie wykryła żadnego z~nich, a~jego wynik stanowi jedną siódmą średniej.

  Danych jest za mało, aby porównywać trudność aparatów (tabela~\ref{tab:per_scanner}). Spectralis ma w~teście najniższy DSC klasy IRF (0,329 dla hybrydy, 2~pacjentów), ale na walidacji takiej różnicy nie widać (0,626, 3~pacjentów). Porównanie Cirrus i~Topcon opiera się na 1--3~pacjentach w~każdej komórce. DSC klasy PED u~pacjenta 020 wynosi tylko 0,389, czego nie pokazuje wynik łączny 0,766, zdominowany przez pacjenta 057 z~aparatu Topcon. Na zbiorze walidacyjnym zysk hybrydy był większy ($+0{,}0420$; przedział od $+0{,}0107$ do $+0{,}0757$), lecz na tych samych pacjentach wybierano punkt kontrolny eksperta i~ustawienia hybrydy. Jest to więc oszacowanie optymistyczne, a~nie dowód uogólniania.
  ```

  - bez pacjenta 041 średnia różnica wynosi +0,0373, a bez pacjenta 007 −0,0033; to obliczenia post hoc, nie używać ich jako dowodu poprawy
  - źródło: `docs/results/scanner_comparison_test.md`, `docs/results/scanner_comparison_val.md`, `docs/results/scanner_*.csv`, `docs/results/patient_counts_*.csv`, ADR 0014 i 0016
- [ ] **Ablacja 2D kontra 2.5D** (gotowe do wklejenia, po podrozdziale „Wyniki per pacjent i per aparat”)

  ```latex
  \subsection{Ablacja: wejście 2.5D a~pojedynczy przekrój (Test 33)}
  \label{sec:ablation2d}
  Aby zmierzyć wpływ sąsiednich przekrojów, w~Teście~33 powtórzono trening Testu~20, ale we wszystkich trzech kanałach wejściowych umieszczono ten sam przekrój $t$ zamiast przekrojów $t-1$, $t$ i~$t+1$. Architektura, liczba parametrów, podział danych, ziarno losowe, harmonogram i~post-processing pozostały bez zmian. Zastosowano tę samą miarę i~to samo, ustalone przed poznaniem wyników kryterium co w~podrozdziale~\ref{sec:scanners}: średnią różnicę Dice płynu na pacjenta z~95-procentowym przedziałem ufności.

  \begin{table}[htbp]
      \centering
      \footnotesize
      \caption{Dice płynu na pacjenta testowego dla wejścia 2.5D (Test~20) i~2D (Test~33). Udział oznacza część wszystkich referencyjnych pikseli płynu w~zbiorze testowym po przeskalowaniu do $512 \times 512$. Różnice (2D minus 2.5D) obliczono z~wartości niezaokrąglonych.}
      \label{tab:ablation2d}
      \begin{tabular}{llcccc}
          \toprule
          Aparat & Pacjent & Udział [\%] & 2.5D (Test 20) & 2D (Test 33) & Różnica \\
          \midrule
          Cirrus & 007 & 7,96 & 0,5925 & 0,5965 & $+0{,}0040$ \\
          Cirrus & 008 & 10,51 & 0,8365 & 0,8374 & $+0{,}0009$ \\
          Cirrus & 020 & 38,42 & 0,7466 & 0,7667 & $+0{,}0201$ \\
          Spectralis & 034 & 0,48 & 0,6330 & 0,5430 & $-0{,}0900$ \\
          Spectralis & 041 & 0,01 & 0,3650 & 0,1607 & $-0{,}2043$ \\
          Topcon & 057 & 41,97 & 0,8392 & 0,8388 & $-0{,}0004$ \\
          Topcon & 062 & 0,65 & 0,5055 & 0,5623 & $+0{,}0568$ \\
          \midrule
          \multicolumn{2}{l}{Średnia ($n=7$)} & & 0,6455 & 0,6151 & $-0{,}0304$ \\
          \bottomrule
      \end{tabular}
  \end{table}

  Wynik jest nierozstrzygnięty. Średni Dice płynu na pacjenta był w~wariancie 2D o~0,0304 niższy, co przemawia za wejściem 2.5D, ale 95-procentowy przedział ufności różnicy (od $-0{,}0970$ do $+0{,}0205$) zawiera zero. Wyniki łączne, liczone po wszystkich pikselach zbioru testowego, wskazują w~przeciwną stronę: wariant 2D uzyskał mIoU 0,7203 wobec 0,7125 i~mDice 0,8277 wobec 0,8220, a~DSC było nieznacznie wyższe w~każdej klasie płynu (tabela~\ref{tab:results_all}). Rozbieżność wynika ze sposobu ważenia. O~wyniku łącznym decydują pacjenci z~dużą ilością płynu: na pacjentów 020 i~057 przypada ok.~80\% referencyjnych pikseli płynu, a~na obu pacjentów z~aparatu Spectralis łącznie ok.~0,5\%. W~średniej po pacjentach każdy ma tę samą wagę, więc ci dwaj ostatni stanowią dwie siódme wyniku.

  Wariant 2D był lepszy u~czterech pacjentów, u~pacjenta 057 praktycznie równy, a~gorszy u~obu pacjentów z~aparatu Spectralis (tabela~\ref{tab:ablation2d}). U~tych dwóch oznaczył więcej fałszywych pikseli IRF (62\,800 wobec 35\,670 oraz 10\,309 wobec 3561). Średnia silnie zależy przy tym od pacjenta 041, który ma w~oryginalnych maskach tylko 384~piksele IRF. Przyczyny tych różnic nie badano, a~dwóch pacjentów nie wystarcza do wniosków o~aparacie.

  Każdy wariant wytrenowano jeden raz, więc rozrzut wynikający z~losowości treningu pozostaje nieznany. Brak rozstrzygnięcia nie oznacza też, że oba warianty są równoważne. Wejście 2.5D pozostaje w~pracy decyzją projektową, której korzyści nie potwierdzono.
  ```

  - bez pacjenta 041 średnia różnica wynosi −0,0014; to obliczenie post hoc, nie używać go jako dowodu równoważności
  - nie tłumaczyć wyniku odstępem między przekrojami (Spectralis: 49 przekrojów na wolumen): tego nie sprawdzano
  - źródło: `docs/results/ablation_2d_test.md`, `docs/results/ablation_2d_*_test.csv`, `docs/results/patient_counts_{test20,test33}_std_test.csv`, `experiments/test{20,33}/metrics.yaml`, ADR 0014 i 0015
- [ ] **Trzej eksperci binarni bez modelu bazowego** (gotowe do wklejenia, po podrozdziale „Ablacja 2D kontra 2.5D”)

  ```latex
  \subsection{Trzej eksperci binarni bez modelu bazowego (Test 34)}
  \label{sec:experts}
  W~Teście~34 sprawdzono, czy trzy osobne modele binarne mogą zastąpić jeden model wieloklasowy. Każdy ekspert to SegFormer MiT-B0 z~wejściem 2.5D, który rozróżnia tło i~jeden rodzaj płynu. Eksperta IRF przejęto bez zmian z~Testu~26 (strata Focal i~Tversky, karta Tesla~P100). Ekspertów SRF i~PED wytrenowano na karcie RTX~3060 przez 60~epok, z~sumą straty Dice i~entropii krzyżowej o~wagach po 0,5. Najlepsze walidacyjne mIoU, liczone dla tła i~danego płynu, wyniosło 0,8736 (SRF, epoka~42) i~0,8862 (PED, epoka~35).

  Ekspertów uczono osobno i~z~różnymi funkcjami straty, a~sieci segmentacyjne uczone stratą Dice bywają źle skalibrowane~\cite{mehrtash2020calibration}. Pewność każdego eksperta przekształcono więc metodą Platta~\cite{platt2000probabilities}:
  \begin{equation}
      q_c = \sigma\left(a_c \ln\frac{p_c}{1-p_c} + b_c\right), \qquad \sigma(z) = \frac{1}{1+e^{-z}},
      \label{eq:platt}
  \end{equation}
  gdzie $p_c$ to prawdopodobieństwo płynu $c$ po uśrednieniu logitów TTA, a~$q_c$ pewność skalibrowana. Parametry dopasowano na siedmiu pacjentach walidacyjnych przez minimalizację ujemnej log-wiarygodności i~zamrożono przed oceną testową: $a = 0{,}5075$ i~$b = -1{,}3913$ dla IRF, $a = 0{,}5188$ i~$b = -0{,}3935$ dla SRF oraz $a = 0{,}4482$ i~$b = -1{,}3294$ dla PED. Klasę piksela wyznacza reguła najwyższej pewności:
  \begin{equation}
      \hat{y} =
      \begin{cases}
          \arg\max_{c} q_c, & \text{gdy } \max_{c} q_c \geq 0{,}5, \\
          0 \text{ (tło)}, & \text{w~przeciwnym razie,}
      \end{cases}
      \qquad c \in \{\text{IRF}, \text{SRF}, \text{PED}\}.
      \label{eq:fusion}
  \end{equation}
  Czyszczenie masek jest takie samo jak w~Teście~26 z~filtrem 3D. Tamten wariant bywa nazywany skalibrowanym, ale dotyczy to doboru post-processingu, a~nie kalibracji prawdopodobieństw.

  Wariant główny (kalibracja i~reguła~\eqref{eq:fusion}) uzupełniają dwa inne: wariant drugorzędny, w~którym $q_c$ zastąpiono średnią z~$q_c$ i~prawdopodobieństwa modelu bazowego z~Testu~24, oraz ablacja z~surową pewnością $p_c$ zamiast $q_c$. Warianty, miarę i~kryterium sukcesu z~podrozdziału~\ref{sec:scanners} ustalono przed poznaniem wyników, a~punktem odniesienia był Test~20 z~tym samym czyszczeniem masek. Ocenę testową wykonano raz.

  \begin{table}[htbp]
      \centering
      \footnotesize
      \setlength{\tabcolsep}{2pt}
      \caption{Trzej eksperci binarni na zbiorze testowym. Wszystkie wiersze mają to samo czyszczenie masek, dlatego wynik Testu~20 różni się od podanego w~tabeli~\ref{tab:results_all}. mIoU i~mDice policzono łącznie po wszystkich pikselach dla czterech klas, z~tłem. Dice płynu to średnia po siedmiu pacjentach. Wariant główny to eksperci z~kalibracją, a~wariant bez kalibracji to ablacja. Dwie ostatnie kolumny to różnice Dice płynu z~95-procentowymi przedziałami ufności; T26 oznacza Test~26 z~filtrem 3D. Dla ablacji nie podano różnicy względem T26.}
      \label{tab:experts_modes}
      \begin{tabular}{lccccc}
          \toprule
          Układ & mIoU & mDice & Dice płynu & Wobec T20 & Wobec T26 \\
          \midrule
          Test 20 & 0,7132 & 0,8225 & 0,6176 & -- & -- \\
          Test 26 z~filtrem 3D & 0,7239 & 0,8310 & 0,6122 & \shortstack{$-0{,}0054$ \\ $[-0{,}0687;\ +0{,}0461]$} & -- \\
          \midrule
          Eksperci, kalibracja & 0,7282 & 0,8324 & 0,6050 & \shortstack{$-0{,}0126$ \\ $[-0{,}0844;\ +0{,}0607]$} & \shortstack{$-0{,}0072$ \\ $[-0{,}0477;\ +0{,}0294]$} \\
          Eksperci i~Test 24, średnia & 0,7363 & 0,8394 & 0,6174 & \shortstack{$-0{,}0002$ \\ $[-0{,}0616;\ +0{,}0418]$} & \shortstack{$+0{,}0052$ \\ $[-0{,}0159;\ +0{,}0229]$} \\
          Eksperci bez kalibracji & 0,7396 & 0,8417 & 0,6226 & \shortstack{$+0{,}0050$ \\ $[-0{,}0646;\ +0{,}0665]$} & -- \\
          \bottomrule
      \end{tabular}
  \end{table}

  \begin{table}[htbp]
      \centering
      \footnotesize
      \setlength{\tabcolsep}{4pt}
      \caption{Dice płynu na pacjenta testowego. T26 oznacza Test~26 z~filtrem 3D. Różnica to wariant główny (kalibracja) minus Test~20, obliczona z~wartości niezaokrąglonych.}
      \label{tab:experts_patients}
      \begin{tabular}{llcccccc}
          \toprule
          & & & & \multicolumn{3}{c}{Eksperci (Test 34)} & \\
          \cmidrule(lr){5-7}
          Aparat & Pacjent & T20 & T26 & kalibracja & średnia z~T24 & bez kalibracji & Różnica \\
          \midrule
          Cirrus & 007 & 0,5900 & 0,6947 & 0,7492 & 0,6453 & 0,7279 & $+0{,}1592$ \\
          Cirrus & 008 & 0,8364 & 0,8492 & 0,8000 & 0,8472 & 0,8437 & $-0{,}0364$ \\
          Cirrus & 020 & 0,7481 & 0,7542 & 0,8045 & 0,7931 & 0,8146 & $+0{,}0564$ \\
          Spectralis & 034 & 0,6328 & 0,6577 & 0,5612 & 0,6899 & 0,6575 & $-0{,}0716$ \\
          Spectralis & 041 & 0,1692 & 0,0000 & 0,0000 & 0,0000 & 0,0000 & $-0{,}1692$ \\
          Topcon & 057 & 0,8404 & 0,8232 & 0,7882 & 0,8300 & 0,7902 & $-0{,}0522$ \\
          Topcon & 062 & 0,5059 & 0,5064 & 0,5316 & 0,5164 & 0,5241 & $+0{,}0257$ \\
          \midrule
          \multicolumn{2}{l}{Średnia ($n=7$)} & 0,6176 & 0,6122 & 0,6050 & 0,6174 & 0,6226 & $-0{,}0126$ \\
          \bottomrule
      \end{tabular}
  \end{table}

  Kryterium sukcesu nie zostało spełnione, a~wynik jest nierozstrzygnięty. Średni Dice płynu na pacjenta był dla ekspertów o~0,0126 niższy niż dla Testu~20, ale 95-procentowy przedział ufności (od $-0{,}0844$ do $+0{,}0607$) zawiera zero (tabela~\ref{tab:experts_modes}). Nie wykazano więc przewagi ekspertów, ale nie dowiedziono też, że są gorsi. Przedziały dla pozostałych wariantów również zawierają zero. Łączne mIoU i~mDice są we wszystkich trzech wariantach wyższe niż w~Teście~20, jednak decydują o~nich pacjenci z~dużą ilością płynu i~nie były one kryterium. Z~tego powodu nie wskazano średniej z~Testem~24 ani wariantu bez kalibracji jako najlepszego modelu: byłby to wybór na zbiorze testowym.

  Reguła najwyższej pewności prawie nigdy nie jest potrzebna, bo eksperci rzadko zgłaszają ten sam piksel. Przed czyszczeniem masek co najmniej dwóch skalibrowanych ekspertów wskazało 418 z~7\,763\,703 pikseli zgłoszonych jako płyn (0,0054\%), a~bez kalibracji 1919 z~9\,327\,893 (0,0206\%). W~żadnym z~tych pikseli nie wygrał ekspert IRF. O~wyniku decydują zatem sami eksperci i~próg pewności, a~nie sposób rozstrzygania sporów.

  Kalibracja zmniejszyła oczekiwany błąd kalibracji (ang.~\textit{Expected Calibration Error}, ECE) 5,3~raza dla IRF, 3,7~raza dla SRF i~2,9~raza dla PED, lecz zmierzono to na tych samych pacjentach walidacyjnych, na których dopasowano parametry. Próg $q_c \geq 0{,}5$ odpowiada surowej pewności $\sigma(-b_c/a_c)$, czyli ok.~0,94 dla IRF, 0,68 dla SRF i~0,95 dla PED. Skalibrowani eksperci oznaczyli po czyszczeniu obszar równy 81\% powierzchni płynu w~maskach referencyjnych, a~bez kalibracji 97\%. Wariant bez kalibracji ma na zbiorze testowym wyższe wyniki łączne i~wyższą średnią na pacjenta, co jest zgodne z~działaniem ostrzejszego progu. Jest to jednak interpretacja, a~nie sprawdzona przyczyna. Dobrze skalibrowane prawdopodobieństwa nie oznaczają, że próg 0,5 jest najlepszy dla współczynnika Dice.

  Wariant główny był lepszy od Testu~20 u~trzech pacjentów (007, 020 i~062), a~gorszy u~czterech (tabela~\ref{tab:experts_patients}). U~pacjenta 008 Dice klasy SRF spadł z~0,8522 do 0,5880. U~pacjenta 020 wzrósł dla PED (z~0,3719 do 0,4885) i~SRF (z~0,8398 do 0,8971), a~spadł dla IRF (z~0,6682 do 0,5180). Są to obserwacje pojedynczych pacjentów. U~pacjenta 041 ekspert IRF nie oznaczył żadnego piksela, a~wynik 0 jest taki sam jak w~Teście~26, w~którym użyto tego samego eksperta.

  Na zbiorze walidacyjnym średnia ekspertów i~Testu~24 była lepsza od Testu~20 o~0,0312 (przedział od $+0{,}0185$ do $+0{,}0459$), ale na tych samych pacjentach wybierano punkty kontrolne i~dopasowano kalibrację. Oszacowanie to jest optymistyczne i~nie potwierdziło się na zbiorze testowym.

  Wnioski ogranicza mała liczba pacjentów testowych: siedmiu, w~tym trzech z~SRF i~dwóch z~PED. Każdego eksperta wytrenowano jeden raz. Ekspert IRF powstał z~inną funkcją straty i~na innej karcie, a~jego wynik testowy był znany z~Testu~26. Trzy sieci MiT-B0 (ok.~3,7~mln parametrów każda) porównano z~jedną siecią MiT-B2 (27,35~mln) bez modelu kontrolnego o~zbliżonej liczbie parametrów. Różnica dotyczy więc dwóch gotowych układów, a~nie samego podziału zadania na klasy. Czasu wnioskowania trzech ekspertów nie zmierzono.
  ```

  - nie pisać „eksperci są gorsi” ani „eksperci poprawiają wynik łączny”, bez podania wyniku per pacjent
  - na walidacji wariant z kalibracją ma wyższą średnią na pacjenta niż bez niej (+0,0379 wobec +0,0311), a niższe wyniki łączne (mIoU 0,7246 wobec 0,7283); przewagi braku kalibracji nie uogólniać
  - mHD95 61,40 px (Test 26 z filtrem 3D: 72,71 px) nie jest dowodem lepszych granic: polityka `skip` pomija przekroje, w których klasa została całkiem przeoczona
  - źródło: `docs/results/three_experts_test.md`, `docs/results/three_experts_val.md`, `docs/results/three_experts_*.csv`, `docs/results/patient_counts_{test20,test26}_cal_test.csv`, `experiments/test34/calibration_val/calibration.yaml`, `experiments/test34/test/*/{metrics.yaml,overlap.yaml,patient_counts.csv}`, ADR 0011–0014 i 0017
- [ ] **Hybrydy na dwóch bazach**
  - Test 26 (baza 24) i Test 29 (baza 19), wybór `replace` na walidacji
  - zysk Testu 26 per pacjent nierozstrzygnięty (podrozdział „Wyniki per pacjent i per aparat”); Testu 29 tak nie oceniono
  - Test 29 poprawia mIoU, ale pogarsza mHD95 względem ponownie ocenionej bazy (74,55 wobec 72,52 px)
  - źródło: `docs/EXPERIMENTS.md` test26, test29

### Rozdział 6

- [ ] **Przykłady predykcji**
  - po jednym przekroju IRF, SRF i PED dla kilku modeli
  - IRF: w hybrydzie dolne cysty nadal oznaczane jako SRF lub PED
  - źródło: część 3, F-01 i F-02
- [ ] **Analiza błędów**
  - fałszywe małe plamy na przekrojach bez płynu
  - mylenie klas i łączenie sąsiednich cyst
  - poszarpane maski SwinUNETR
  - źródło: `experiments/test20/failures/`, `experiments/test32/failures/`, siatki `predictions.png`
- [ ] **Kiedy wygrywa transformer, a kiedy CNN**
  - SRF: U-Net A01 0,8681 wobec 0,8489 (Test 11-gold); PED: 0,8044 wobec 0,8220; IRF prawie równo
  - SRF: trzej eksperci (Test 34) mają łączne DSC 0,8697, ale ok. 87% pikseli SRF pochodzi od jednego pacjenta; nie traktować tego jako przewagi nad CNN
  - różnice mieszczą się w skali losowości; brak testu per pacjent
  - źródło: `docs/results/cnn_vs_transformer.md` §1, §4
- [ ] **Dlaczego SwinUNETR 3D wypadł słabiej**
  - 56 wolumenów, rozdzielczość 256×256, łaty 32×160×160; wszystko jako hipotezy
  - walidacja bez wzrostu po epoce 230
  - najmniejszy spadek na IRF, największy na PED względem Testu 20
  - źródło: `experiments/test32/{metrics.yaml,experiment.log,config.yaml}`
- [ ] **Ograniczenia map uwagi**
  - trzy przekroje, wybrane według największego pola patologii; ocena tylko wzrokowa
  - brak map dla RETFound i SwinUNETR, brak porównania z mapami cech CNN
  - źródło: `octseg/attention_visualizer.py`, `docs/GAP_ANALYSIS.md` R-12

### Rozdział 7

- [ ] **Ograniczenia badań**
  - 7 pacjentów testowych, jedno ziarno; przedziały ufności na teście tylko dla Testu 26 (z filtrem 3D) wobec Testów 24 i 20, Testu 33 (2D) wobec Testu 20 i wariantów Testu 34 wobec Testów 20 i 26, wszystkie zawierają zero; wyniki per aparat opisowe (1–3 pacjentów w komórce)
  - korzyść z wejścia 2.5D niepotwierdzona: ablacja nierozstrzygnięta, po jednym treningu na wariant
  - trzej eksperci binarni: wynik nierozstrzygnięty, bez kontroli liczby parametrów (3 × MiT-B0 wobec MiT-B2), jeden trening na eksperta
  - brak testu Spectralis → Cirrus; Test 11-gold nieodtworzony
  - HD95/ASD w pikselach; ablacje RETFound tylko 25 epok
  - nnU-Net, jeśli B-02 pozostanie otwarte
  - źródło: `docs/GAP_ANALYSIS.md` §4 i §6 (P2)
- [ ] **Ograniczenie: SRF i PED w teście zależą od pojedynczych pacjentów** (gotowe do wklejenia)

  ```latex
  Zbiór testowy obejmuje siedmiu pacjentów, ale SRF występuje tylko u~trzech z~nich, a~PED u~dwóch. Jeden pacjent (Cirrus) dostarcza ok.~87\% wszystkich pikseli SRF, a~inny (Topcon) ok.~87\% pikseli PED. Wyniki dla tych klas zależą więc głównie od pojedynczych przypadków i~mają charakter opisowy. U~żadnego z~dwóch pacjentów testowych z~aparatu Spectralis nie ma SRF ani PED, dlatego dla tego urządzenia nie można ocenić segmentacji tych klas.
  ```

  - źródło: `docs/knowledge/dataset-limits.md`

### Załączniki

- [ ] **A. Konfiguracje i polecenia**
  - `configs/base.yaml`, polecenia treningu, ewaluacji i benchmarku
  - źródło: `README.md`, `configs/`, `docs/EXPERIMENTS.md`
- [ ] **B. Lista wszystkich przebiegów**
  - numer, data, karta, wynik; przebiegi nieudane 22 i 23
  - źródło: `docs/results/test_numbering.csv`, CSV
- [ ] **C. Pomiary na Tesla P100**
  - tylko seria 2026-11-13; bez hybrydy, bo tam była sumą
  - źródło: BENCH (`role = supplementary`)

---

## 3. Brakujące rysunki i tabele

Wszystkie pliki poniżej istnieją w repo. Skopiuj je do podkatalogów `testN/` w `docs/thesis`, bo praca wczytuje obrazy względem swojego katalogu.
Kolory w `predictions.png` i `failures/`: IRF błękitny, SRF żółty, PED ciemnoczerwony. Rys. 3.1 ma inne (czerwony, zielony, niebieski), więc podaj legendę w każdym podpisie.

### Rysunki

- [ ] **F-01** Predykcje SegFormer-B2 (Test 20): `experiments/test20/predictions.png`
- [ ] **F-02** Porównanie modeli na tych samych przekrojach 331/283/556: `experiments/test26/predictions.png`, `experiments/test27/predictions.png`, `experiments/test32/predictions.png`
- [ ] **F-03** Krzywe uczenia SwinUNETR 3D: `experiments/test32/metrics.png`
- [ ] **F-04** RETFound 80 i 25 epok: `experiments/test21/metrics.png`, `experiments/test27/metrics.png`
- [ ] **F-05** Ablacje RETFound: `experiments/test30/predictions.png`, `experiments/test31/predictions.png`
- [ ] **F-06** Uczenie eksperta IRF: `experiments/test29/expert/metrics.png`
- [ ] **F-07** Fałszywe detekcje na przekrojach bez płynu: `experiments/test20/failures/failure_1_idx_43.png`, `experiments/test20/failures/failure_3_idx_132.png`, `experiments/test32/failures/failure_5_idx_128.png`. Pokazują tylko jeden typ błędu; pominięcia i mylenie klas pokaż na wierszu IRF z F-01.
- [ ] **F-08** Mapy uwagi z bieżącego potoku, bloki 0, 6, 7 i 11: `experiments/test20/attention_maps/att_idx{331_IRF,283_SRF,556_PED}_block{0,6,7,11}.png`
- [ ] **F-09** Krzywe uczenia najlepszego CNN: `docs/source/eryk_experiments/unet_resnet34_run_2026-11-05_20-43-54/metrics.png`
- [ ] **F-10** L164: `segformer-schema.png` powtarza się jako Rys. 4.1 (L260: `segformer-schema.png`). Usuń drugi albo zastąp go własnym schematem hybrydy. Brak gotowego pliku ze schematem hybrydy.

### Tabele

- [ ] **T-01** CNN i transformery: DSC per klasa, HD95, ASD, parametry → CSV, CNN, `experiments/test32/metrics.yaml`; gotowe zestawienie w `docs/results/cnn_vs_transformer.md` §4 (dopisać SwinUNETR)
- [ ] **T-02** Ustawienia przebiegów → gotowa w K-19
- [ ] **T-03** Ablacja RETFound: Testy 27, 21, 30, 31 → `experiments/test{21,27,30,31}/metrics.yaml`
- [ ] **T-04** Warianty łączenia eksperta IRF na walidacji → `experiments/test26/sweep.yaml`, `experiments/test29/sweep.yaml`
- [ ] **T-05** Regiony, HD95 i ASD per klasa → `experiments/test{20,24,26,27,28,29,32}/metrics.yaml`, `experiments/reproduction_rtx3060/test26-calibrated/metrics.yaml`
- [ ] **T-06** Zgodność ewaluacji P100 i RTX 3060 → `experiments/reproduction_rtx3060/{test26,test28,test29}/metrics.yaml`
- [ ] **T-07** Skład podziału na urządzenia → `splits/{train,val,test}_patients.txt`
- [ ] **T-08** Czasy i VRAM na RTX 3060 → gotowa w K-34
- [ ] **T-09** Dice per pacjent i per aparat → gotowe w części 2, rozdz. 5 „Wyniki per pacjent i per aparat”
- [ ] **T-10** Ablacja 2D kontra 2.5D → gotowa w części 2, rozdz. 5 „Ablacja 2D kontra 2.5D”
- [ ] **T-11** Trzej eksperci binarni: warianty i Dice per pacjent → gotowe w części 2, rozdz. 5 „Trzej eksperci binarni bez modelu bazowego”

---

## 4. Wiadomości do wysłania

- [ ] Do promotora

> **Temat:** Praca inżynierska, segmentacja OCT: pytania przed złożeniem
>
> Szanowna Pani Doktor,
>
> kończę część pracy dotyczącą modeli transformerowych. SegFormer, RETFound-OCT i SwinUNETR 3D są wytrenowane i ocenione. Przed złożeniem pracy proszę o odpowiedź na kilka pytań:
>
> 1. Jaki jest dokładny termin złożenia pracy i obrony? Czy raport częściowy z 15 czerwca został przyjęty?
> 2. Czy składamy z Erykiem jedną wspólną pracę, czy dwie osobne? Jeśli wspólną, kto odpowiada za rozdziały 1, 2, 3 i 6?
> 3. Czy do minimum 50 stron wliczają się spisy, bibliografia i załączniki?
> 4. Czy natywny model SwinUNETR 3D spełnia wymóg planu i czy RETFound-OCT może zastąpić opcjonalny MedSAM2?
> 5. Czy zbiór AROI i test między urządzeniami są obowiązkowe? Czy wystarczy test Spectralis → Cirrus na RETOUCH, a jeśli nie zostanie wykonany, czy można opisać to jako ograniczenie?
> 6. Czy wymagany jest wspólny projekt W&B lub TensorBoard oraz struktura repozytorium z planu? Wyniki zapisujemy w logach i plikach YAML.
> 7. Czy mogę prosić o wspomniany w planie kod do statystyki zmian IRF/SRF?
> 8. Jakie są wymogi formalne wydziału: szablon, streszczenie w języku angielskim, oświadczenia?
>
> Z wyrazami szacunku
> Maksymilian Naskręt

- [ ] Do Eryka

> **Temat:** OCT: brakujące dane do porównania CNN
>
> Cześć Eryk,
>
> dzięki za paczkę z wynikami, mam z niej 16 przebiegów. Do porównania w pracy brakuje mi jeszcze kilku rzeczy:
>
> 1. Czy możesz przesłać `tabela_wyniki.xlsx`? Jaka funkcja straty jest tam wpisana dla trzech ostatnich przebiegów (12–13 listopada)? W logach wygląda na Tversky.
> 2. Z których przebiegów pochodzą wiersze CNN w tabeli 5.1 (CLAHE, TTA, MRS 0/20, 1024 px)? Nie ma ich w paczce. Jeśli ich nie masz, czy mogę wstawić zamiast nich wyniki z paczki?
> 3. Czy masz konfigurację, logi i wynik nnU-Net (wersja, fold, zbiór testowy)?
> 4. Czy możesz wygenerować maski predykcji najlepszego modelu dla 674 przekrojów testowych?
> 5. Jakich wersji `segmentation_models_pytorch`, `torch` i `timm` używałeś?
> 6. Czy masz czasy wnioskowania w PyTorch na GPU i zużycie VRAM? Na jakim CPU i GPU mierzyłeś ONNX?
> 7. Czy możesz dosłać kod i konfiguracje przebiegów U-Net++ EfficientNet-B2 (wszystkie cztery) oraz U-Net z EfficientNet-B0, EfficientNet-B2 i MobileNetV3?
> 8. Czy ustawiałeś ziarno losowe i czy masz więcej powtórzeń? Czy Twój katalog `cropped_images` jest identyczny z moim (liczba plików, suma kontrolna)?
> 9. Który model CNN uznajemy za finalny i czy to Ty poprawiasz rozdziały o CNN?
> 10. W kodzie Attention U-Net to U-Net z blokami scSE, obrót wynosi ±10°, a szum 0,02–0,1. W pracy są bramki uwagi, ±15° i 0,05. Czy mogę to poprawić według kodu?
>
> Dzięki,
> Maks
