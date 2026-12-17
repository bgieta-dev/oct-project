# ADR 0003: Przebiegi referencyjne — ponowna ewaluacja test26/test28 na RTX 3060

Data: 2026-12-17

## Kontekst

test26 (baza test24 SAM-AdamW + ekspert IRF; mIoU 0.7233, mDice 0.8306) i test28 (baza test27 RETFound + ekspert IRF z test26; 0.7096 / 0.8211) powstały na Tesla P100. test29 (baza test19 + nowy ekspert IRF; 0.7142 / 0.8238) powstał na RTX 3060. Różnica test26 vs test29 wynika z bazy (SAM-AdamW test24 vs zwykły test19), a nie z eksperta: ten sam przepis eksperta, val IRF Dice 0.6424 vs 0.6439.

## Decyzja

test26 i test28 są ponownie ewaluowane na RTX 3060 z istniejących checkpointów (`outputs\p100_models` na zueps), bez ponownego treningu. test29 jest raportowany obok nich.

## Konsekwencje

- Wszystkie przebiegi referencyjne są mierzone na jednym sprzęcie.
- Zero kosztu treningowego GPU.
- Różnicę test26 vs test29 przypisujemy bazie, nie ekspertowi.

## Alternatywy odrzucone

- Ponowny trening test26/test28: koszt GPU bez korzyści naukowej.
- Cytowanie liczb z P100 bez ponownej ewaluacji: mieszanie sprzętu.
