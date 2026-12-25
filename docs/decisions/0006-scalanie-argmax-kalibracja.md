# ADR 0006: Scalanie — argmax z jedną parą kalibracyjną na eksperta

Data: 2026-12-17

Doprecyzowane przez [ADR 0012](0012-scalanie-kalibracja-platta.md) (2026-12-25).

## Kontekst

Dotychczasowy przepływ IRF przeszukuje 14 wariantów scalania na walidacji (`octseg.sweep_hybrid`). Duża liczba stopni swobody przy 7 pacjentach testowych grozi dopasowaniem do walidacji.

## Decyzja

Dla nowych ekspertów: argmax po wyjściach bazy i eksperta, z JEDNĄ parą kalibracyjną (skala/przesunięcie) na eksperta, dopasowaną na walidacji i zamrożoną w konfiguracji przed ewaluacją na teście. Bez przeszukiwania wariantów scalania.

## Konsekwencje

- Mniej stopni swobody, uczciwsza ewaluacja testowa.
- Możliwy nieco słabszy wynik niż po pełnym przeszukaniu wariantów.

## Alternatywy odrzucone

- Przeszukiwanie 14 wariantów jak dla IRF: zbyt wiele stopni swobody.
- Brak kalibracji: skale prawdopodobieństw bazy i eksperta nie muszą być porównywalne.
