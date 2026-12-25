# ADR 0013: Eksperci — IRF z test26 bez zmian, nowe SRF i PED

Data: 2026-12-25 (przed jakimkolwiek wynikiem testowym). Doprecyzowuje [ADR 0005](0005-konfiguracja-ekspertow.md).

## Kontekst

Ekspert IRF z test26 (MiT-B0, 2.5D, 60 epok, Focal + Tversky 0.3/0.7) już istnieje. Ekspertów SRF i PED jeszcze nie ma, a czas do końca eksperymentów jest krótki ([ADR 0018](0018-kolejnosc-i-koniec-eksperymentow.md)).

## Decyzja

- IRF: używamy eksperta z test26, bez ponownego treningu.
- SRF i PED: SegFormer MiT-B0, wejście 2.5D (t-1, t, t+1), 60 epok, strata Dice + entropia krzyżowa. Każdy model ma dwie klasy: tło i swój płyn.

## Konsekwencje

- Trenujemy dwa nowe modele zamiast trzech.
- Ekspert IRF powstał na P100 i z inną stratą niż SRF i PED; opisujemy to w pracy.
- Wynik eksperta IRF na teście jest już znany z test26, więc dla klasy IRF test nie jest w pełni ślepy.

## Alternatywy odrzucone

- Ponowny trening IRF ze stratą Dice + entropia krzyżowa: dodatkowy czas GPU i zmiana sprawdzonego modelu [W].
- Ekspert IRF z test29: na walidacji praktycznie równy (IRF Dice hybrydy 0.6424 wobec 0.6439), a test26 to najlepsza hybryda [W].
