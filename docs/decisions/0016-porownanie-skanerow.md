# ADR 0016: Porównanie skanerów — skalibrowany test26 kontra test24

Data: 2026-12-25 (przed jakimkolwiek wynikiem per skaner)

## Kontekst

Dotychczasowe wyniki są łączne dla trzech aparatów. Test obejmuje 3 pacjentów Cirrus, 2 Spectralis i 2 Topcon, a u obu pacjentów Spectralis nie ma SRF ani PED ([liczby per pacjent](../knowledge/dataset-limits.md)).

## Decyzja

- Porównujemy skalibrowany test26 z jego bazą test24, osobno dla Cirrus, Spectralis i Topcon.
- Tabela główna: pacjenci testowi. Pacjenci walidacyjni: osobna, wyraźnie podpisana tabela.
- Płyn nieobecny w danych aparatu oznaczamy „brak w danych”, a nie zerem.
- Porównanie jest wyłącznie opisowe, bez wniosków o istotności.

## Konsekwencje

- Nie potrzeba nowego treningu, tylko ponownej ewaluacji istniejących modeli.
- Tabela walidacyjna jest optymistyczna: na walidacji wybierano checkpointy i sposób łączenia.
- Skalibrowany test26 różni się od test24 ekspertem IRF, filtrem 3D i wyłączonym wyostrzaniem PED, więc różnicy nie można przypisać samemu ekspertowi.

## Alternatywy odrzucone

- Łączenie testu i walidacji w jednej tabeli: miesza dane użyte do wyboru modelu z testem [W].
- Testy istotności per skaner: 2–3 pacjentów na aparat [W].
