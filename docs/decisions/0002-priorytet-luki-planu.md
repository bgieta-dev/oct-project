# ADR 0002: Priorytet — najpierw luki planu, potem eksperci SRF/PED

Data: 2026-12-17

## Kontekst

Plan promotora wymaga co najmniej 3 architektur transformerowych, a SwinUNETR nigdy nie został uruchomiony. Praca ma mieć co najmniej 50 stron, a obecnie ma ok. 37. Budżet GPU jest ograniczony.

## Decyzja

Kolejność: (1) SwinUNETR smoke + pełny przebieg, (2) powtórzenia ablacji RETFound (test30/test31), (3) benchmarki na RTX 3060, a dopiero potem (4) eksperci binarni SRF/PED.

## Konsekwencje

- Eksperci SRF/PED startują dopiero po domknięciu luk planu.
- Jeśli czas lub GPU się skończą, eksperci są opisani jako praca przyszła.

## Alternatywy odrzucone

- Eksperci przed lukami planu: ryzykuje niespełnienie wymagań promotora dla pracy.
- Równoległe prowadzenie obu ścieżek: konkurencja o jedno GPU.
