# ADR 0014: Kryterium sukcesu — jeden Dice płynu na pacjenta

Data: 2026-12-25 (przed jakimkolwiek wynikiem testowym). Zastępuje kryterium per klasa z [ADR 0007](0007-statystyka-kryterium-sukcesu.md).

## Kontekst

ADR 0007 wymagał osobnego sukcesu dla każdej klasy. Na teście SRF ma tylko 3 pacjentów, a PED 2 ([liczby per pacjent](../knowledge/dataset-limits.md)), więc przedział ufności dla tych klas nie miałby sensu.

## Decyzja

- Miara: jeden Dice płynu na pacjenta, liczony łącznie dla IRF, SRF i PED: `2 * suma(TP_c) / (suma(gt_c) + suma(pred_c))`. Klasa musi się zgadzać; SRF oznaczone jako PED jest błędem.
- Test: średnia różnica po 7 pacjentach testowych, sparowany bootstrap po pacjentach (10 000 losowań, ziarno 42, 95% przedział percentylowy).
- Sukces tylko wtedy, gdy zysk wynosi co najmniej 0.01 i przedział nie zawiera 0.
- Główne porównanie: trzej eksperci kontra test20. Podajemy też różnicę względem skalibrowanego test26.
- Wyniki per klasa są opisowe.

## Konsekwencje

- Każdy pacjent testowy ma jakiś płyn, więc miara jest określona dla wszystkich 7.
- Każdy pacjent waży tyle samo. Spectralis_TRAIN041 ma tylko 384 piksele płynu, więc mała plamka może mocno zmienić średnią.
- Przedziały będą szerokie; brak rozstrzygnięcia jest prawdopodobny i zostanie zaraportowany.
- Ograniczenie: percentylowy bootstrap po 7 pacjentach daje zwykle zbyt wąskie przedziały. Sukces na granicy kryterium (zysk bliski 0.01 lub dolny koniec przedziału tuż powyżej 0) opisujemy ostrożnie, jako wskazówkę, a nie dowód.
- Wynik eksperymentu głównego nie dowodzi poprawy pojedynczej klasy.

## Alternatywy odrzucone

- Kryterium per klasa (ADR 0007): 2–3 pacjentów na klasę.
- Dice łączny po wszystkich pikselach: wynik zdominowaliby pacjenci z największą ilością płynu [W].
