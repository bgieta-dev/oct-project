# ADR 0002: Priorytet — najpierw luki planu, potem eksperci SRF/PED

Data: 2026-12-17

## Kontekst

Plan promotora wymaga co najmniej 3 architektur transformerowych, a SwinUNETR nigdy nie został uruchomiony. Praca ma mieć co najmniej 50 stron, a obecnie ma ok. 37. Budżet GPU jest ograniczony.

## Decyzja

Kolejność: (1) SwinUNETR smoke + pełny przebieg, (2) powtórzenia ablacji RETFound (test30/test31), (3) benchmarki na RTX 3060, a dopiero potem (4) eksperci binarni SRF/PED.

Stan na 2026-12-19: (2) wykonane (test30/test31, 25 epok każdy; poniżej minimum 80 epok z planu promotora), (3) wykonane poza benchmarkiem CPU RETFound (niezmierzony); (1) otwarte (brak checkpointu SwinUNETR i wag `outputs/pretrained/model_swinvit.pt` na zueps).

## Konsekwencje

- Eksperci SRF/PED startują dopiero po domknięciu luk planu.
- Jeśli czas lub GPU się skończą, eksperci są opisani jako praca przyszła.

## Alternatywy odrzucone

- Eksperci przed lukami planu: ryzykuje niespełnienie wymagań promotora dla pracy.
- Równoległe prowadzenie obu ścieżek: konkurencja o jedno GPU.
