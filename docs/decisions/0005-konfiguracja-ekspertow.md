# ADR 0005: Konfiguracja ekspertów — mit-b0, 2.5D, Dice+BCE dla SRF/PED

Data: 2026-12-17

## Kontekst

Ekspert IRF używa straty Tversky 0.3/0.7, zaprojektowanej dla małych, rozproszonych cyst. SRF i PED to duże, zwarte klasy; strata promująca recall grozi nadsegmentacją.

## Decyzja

Eksperci SRF i PED: SegFormer mit-b0, wejście 2.5D (t-1, t, t+1), strata Dice + BCE (zbalansowana). Ekspert IRF pozostaje bez zmian (Tversky 0.3/0.7).

## Konsekwencje

- Trzy eksperci binarni z dwiema różnymi stratami; różnica jest uzasadniona cechami klas.
- Ekspert mit-b0 jest porównywany z bazą mit-b2 (ograniczenie, patrz ADR 0008).

## Alternatywy odrzucone

- Tversky 0.3/0.7 dla SRF/PED: ryzyko nadsegmentacji dużych klas.
- Zmiana eksperta IRF: istniejący ekspert jest już zmierzony (test29).
