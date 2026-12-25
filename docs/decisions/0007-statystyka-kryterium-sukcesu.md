# ADR 0007: Statystyka — Dice per pacjent, bootstrap sparowany, kryterium z góry

Data: 2026-12-17

Kryterium per klasa zastąpione przez [ADR 0014](0014-jeden-dice-na-pacjenta.md) (2026-12-25).

## Kontekst

Zbiór testowy ma 7 pacjentów. Estymaty punktowe są zaszumione: u Eryka konfiguracje A01 i A02 (ta sama konfiguracja) różnią się mIoU o 0.021. Dodatkowe ziarna przekraczają budżet GPU.

## Decyzja

Dice liczony per pacjent na 7 pacjentach testowych oraz sparowany bootstrap przedziału ufności różnicy (ekspert vs baza). Bez dodatkowych ziaren. Kryterium sukcesu ustalone z góry: ekspert wygrywa dla swojej klasy wtedy i tylko wtedy, gdy zysk Dice >= 0.01 i przedział ufności wyklucza 0; w przeciwnym razie raportujemy wynik negatywny.

## Konsekwencje

- Wnioski wynikają z przedziałów ufności, nie z różnic punktowych.
- Przy 7 pacjentach przedziały będą szerokie; wynik negatywny jest prawdopodobny i akceptowalny.

## Alternatywy odrzucone

- Dodatkowe ziarna: koszt GPU.
- Porównanie samych estymat punktowych: A01 vs A02 pokazuje, że szum jest porównywalny z efektami.
- Kryterium ustalane po obejrzeniu wyników.
