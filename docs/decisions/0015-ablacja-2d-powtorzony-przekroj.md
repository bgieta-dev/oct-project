# ADR 0015: 2D kontra 2.5D — ten sam przekrój powtórzony trzy razy

Data: 2026-12-25 (przed jakimkolwiek wynikiem testowym)

## Kontekst

Praca przypisuje poprawę kontekstowi 2.5D, ale nie ma ablacji, która mierzy sam ten wpływ. Istniejący tryb bez 2.5D podaje modelowi obraz oryginalny, odszumiony i mapę krawędzi, czyli zmienia dwie rzeczy naraz: usuwa sąsiednie przekroje i dodaje nowe cechy.

## Decyzja

- Wariant 2D: kanały (t, t, t) zamiast (t-1, t, t+1), czyli `NEIGHBOR_OFFSET: 0`. Reszta przepisu jak w test20.
- Porównanie z test20 według kryterium z [ADR 0014](0014-jeden-dice-na-pacjenta.md).
- Jeśli przedział zawiera 0, praca pisze „nierozstrzygnięte”.

## Konsekwencje

- Zmienia się tylko informacja z sąsiednich przekrojów; architektura i liczba parametrów są te same.
- Potrzebny jest jeden pełny trening (test20: ok. 11,4 h na RTX 3060).
- Po jednym przebiegu na wariant: nie znamy rozrzutu między ziarnami.

## Alternatywy odrzucone

- Stary tryb 2D (oryginał + odszumiony + krawędzie): zmienia dwie rzeczy naraz.
- Wejście jednokanałowe: zmienia pierwszą warstwę sieci i użycie wag wstępnych [W].
