# ADR 0017: Bez przebiegu kontrolnego pojemności

Data: 2026-12-25 (przed jakimkolwiek wynikiem testowym). Zamyka warunkową gałąź z [ADR 0008](0008-grupa-kontrolna.md).

## Kontekst

Eksperci to trzy modele MiT-B0 (po ok. 3,7 mln parametrów), a test20 to jeden model wieloklasowy MiT-B2 (ok. 27,4 mln). ADR 0008 dopuszczał kontrolę, jeśli zostanie czas GPU. Czas do końca eksperymentów na to nie pozwala ([ADR 0018](0018-kolejnosc-i-koniec-eksperymentow.md)) [W].

## Decyzja

Nie trenujemy modelu kontrolnego o dopasowanej pojemności. Różnicę MiT-B0 kontra MiT-B2 zapisujemy w pracy jako ograniczenie.

## Konsekwencje

- Wniosek dotyczy dwóch gotowych układów, a nie samej specjalizacji: różnią się podziałem na klasy, rozmiarem sieci, stratą i liczbą epok.
- Jeśli eksperci przegrają, przyczyną może być mniejsza sieć.

## Alternatywy odrzucone

- Trzej eksperci MiT-B2 albo wieloklasowy MiT-B0: dodatkowe treningi bez miejsca w harmonogramie [W].
