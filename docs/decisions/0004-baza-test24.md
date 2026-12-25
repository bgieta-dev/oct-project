# ADR 0004: Baza dla nowych ekspertów — test24 (SAM-AdamW)

Data: 2026-12-17

Część projektowa zastąpiona przez [ADR 0011](0011-trzej-eksperci-bez-bazy.md) (2026-12-25).

Sprostowanie (2026-12-25): test24 nie jest najsilniejszą bazą. test20 jest lepszy na walidacji (najlepsze mIoU 0.7233 wobec 0.7123) i na teście (0.7125 wobec 0.7035).

## Kontekst

test24 (SAM-AdamW) jest najsilniejszą bazą w repozytorium; hybryda test26 oparta na niej daje najlepszy wynik nakładania (mIoU 0.7233, mDice 0.8306), powyżej test29 na bazie test19 (0.7142 / 0.8238).

## Decyzja

Nowi eksperci (SRF, PED) są mierzeni na najsilniejszej bazie, test24.

## Konsekwencje

- Wynik eksperta jest oceniany przy możliwie najtrudniejszym punkcie odniesienia.
- Mniejszy zapas poprawy niż na słabszej bazie (por. ADR 0001).

## Alternatywy odrzucone

- Baza test19: słabsza baza zawyżałaby zysk eksperta.
