# ADR 0008: Grupa kontrolna — domyślnie brak; warunkowo wieloklasowy mit-b2

Data: 2026-12-17

## Kontekst

Eksperci to mit-b0, baza wieloklasowa to mit-b2. Bez kontroli o dopasowanej pojemności nie da się odróżnić efektu specjalizacji od efektu dodatkowego modelu w zespole.

## Decyzja

Domyślnie bez kontroli wieloklasowej. Wnioski są osłabione do postaci: „dodanie eksperta binarnego do bazy poprawia / nie poprawia klasy X”, bez twierdzenia o specjalizacji. Jeśli zostanie budżet GPU, dodajemy kontrolę wieloklasową mit-b2 (dopasowaną pojemnościowo do bazy); dopiero wtedy wolno formułować twierdzenia o specjalizacji. Ta gałąź jest warunkowa. Jako ograniczenie pracy zapisujemy, że eksperci to mit-b0, a baza wieloklasowa to mit-b2.

## Konsekwencje

- Bez kontroli: wniosek dotyczy dodania eksperta, nie specjalizacji.
- Ograniczenie mit-b0 vs mit-b2 musi trafić do rozdziału o ograniczeniach.

## Alternatywy odrzucone

- Obowiązkowa kontrola wieloklasowa: budżet GPU.
- Twierdzenia o specjalizacji bez kontroli: nieuzasadnione.
