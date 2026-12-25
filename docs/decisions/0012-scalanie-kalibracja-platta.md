# ADR 0012: Scalanie ekspertów — kalibracja Platta i najwyższa pewność

Data: 2026-12-25 (przed jakimkolwiek wynikiem testowym). Doprecyzowuje [ADR 0006](0006-scalanie-argmax-kalibracja.md).

## Kontekst

Eksperci są trenowani osobno, z różnymi stratami, więc ich surowe pewności nie muszą mieć wspólnej skali. Mehrtash i in. pokazują, że sieci FCN z normalizacją wsadową uczone stratą Dice są słabo skalibrowane i zbyt pewne swoich predykcji ([arXiv 1911.13273](https://arxiv.org/abs/1911.13273)). ADR 0006 przewidywał jedną parę kalibracyjną na eksperta, ale nie określał metody ani reguły dla piksela bez pewnego eksperta.

## Decyzja

- Pewność eksperta to prawdopodobieństwo softmax klasy 1 po uśrednieniu logitów TTA.
- Kalibracja Platta: jedna para (skala, przesunięcie) na eksperta, dopasowana na walidacji i zamrożona przed testem.
- Ekspert zgłasza piksel, gdy skalibrowana pewność wynosi co najmniej 0.5. Przy kilku zgłoszeniach wygrywa najwyższa skalibrowana pewność; bez zgłoszeń piksel jest tłem.
- Scalanie na surowych pewnościach raportujemy jako ablację.
- Wariant drugorzędny (baza test24): dla każdego płynu stała średnia 50/50 pewności bazy i skalibrowanej pewności eksperta. Reguła jest ta sama: płyn jest zgłaszany, gdy średnia wynosi co najmniej 0.5, wygrywa najwyższa średnia, a bez zgłoszeń piksel jest tłem.

## Konsekwencje

- Na walidacji dobieramy tylko 6 liczb (3 pary); progu 0.5 ani wagi 50/50 nie stroimy.
- Kalibracja SRF i PED opiera się na niewielu pacjentach walidacyjnych ([ograniczenia zbioru](../knowledge/dataset-limits.md)).
- Ablacja pokaże, ile zmienia sama kalibracja.

## Alternatywy odrzucone

- Tylko surowa pewność: skale ekspertów mogą być nieporównywalne [W].
- Strojenie progów i wag mieszania: zbyt wiele stopni swobody przy 7 pacjentach walidacyjnych [W].
