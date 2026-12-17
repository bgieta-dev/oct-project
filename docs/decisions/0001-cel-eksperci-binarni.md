# ADR 0001: Cel — wkład badawczy: ekspert binarny kontra model wieloklasowy

Data: 2026-12-17

## Kontekst

Ekspert IRF już istnieje (test29: IRF Dice na teście 0.7224; na walidacji 0.6099 -> 0.6424 przy scaleniu `replace`). Dla SRF i PED walidacyjny Dice bazy to 0.8235 i 0.8788, więc zapas poprawy jest niewielki. Dice PED na teście (0.7537) jest wyraźnie niższy niż na walidacji (0.8788), co sugeruje zmienność międzypacjentową; zbiór testowy liczy tylko 7 pacjentów.

## Decyzja

Celem jest wkład badawczy: porównanie, osobno dla każdej klasy, eksperta binarnego z modelem wieloklasowym. Eksperci dla SRF i PED powstają, aby sprawdzić tę hipotezę, a nie aby podnieść wynik ogólny za wszelką cenę.

## Konsekwencje

- Wynik negatywny (ekspert nie pomaga) jest pełnoprawnym wynikiem i będzie raportowany.
- Ocena odbywa się per klasa, nie tylko przez mIoU/mDice.
- Mały zapas poprawy dla SRF/PED jest jawnym ryzykiem.

## Alternatywy odrzucone

- Cel czysto inżynierski (maksymalizacja mIoU): nie odpowiada na pytanie badawcze i zachęca do przeszukiwania wariantów.
