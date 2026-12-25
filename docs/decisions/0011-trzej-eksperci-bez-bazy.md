# ADR 0011: Eksperyment główny — trzej osobni eksperci bez bazy

Data: 2026-12-25 (przed jakimkolwiek wynikiem testowym). Zastępuje część projektową [ADR 0004](0004-baza-test24.md).

## Kontekst

ADR 0004 zakładał dokładanie ekspertów SRF i PED do bazy test24. Taki układ mierzy zysk z dodania modelu do bazy, a nie to, czy osobne modele binarne mogą zastąpić model wieloklasowy [W]. Uzasadnienie bazy było też błędne: test20 jest lepszy od test24 (sprostowanie w ADR 0004).

W literaturze występują oba podejścia. Wiele zespołów konkursu RETOUCH trenowało osobne sieci dla każdego rodzaju płynu ([10.3390/bioengineering11101032](https://doi.org/10.3390/bioengineering11101032)). Lu i in. użyli jednej sieci z wyjściem softmax i podają średni Dice 0.7317 w walidacji leave-one-out ([arXiv 1710.04778](https://arxiv.org/abs/1710.04778)). Tej liczby nie można wprost porównać z naszym zbiorem testowym.

## Decyzja

- Eksperyment główny: trzy osobne modele binarne (IRF, SRF, PED), bez modelu bazowego.
- Eksperyment drugorzędny: baza test24 + ci sami trzej eksperci.

## Konsekwencje

- Pytanie badawcze jest proste: trzy modele binarne kontra jeden model wieloklasowy.
- Piksel, którego nie przejmie żaden ekspert, zostaje tłem; nie ma bazy, która uzupełni pominięcia.
- Wariant z bazą test24 nie zmienia oceny eksperymentu głównego.

## Alternatywy odrzucone

- Tylko baza + eksperci (ADR 0004): nie odpowiada na pytanie o zastąpienie modelu wieloklasowego [W].
