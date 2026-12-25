# Dataset limits: fluid per patient

Read before interpreting per-class or per-scanner scores. Counted from the reference masks on the lab PC, 2026-12-25; splits: `splits/`.

## Test (7 patients)

| patient | slices IRF | slices SRF | slices PED | pixels IRF | pixels SRF | pixels PED |
|---|---:|---:|---:|---:|---:|---:|
| Cirrus_TRAIN007 | 75 | 0 | 0 | 602765 | 0 | 0 |
| Cirrus_TRAIN008 | 72 | 14 | 0 | 811598 | 43583 | 0 |
| Cirrus_TRAIN020 | 49 | 116 | 57 | 983737 | 2257175 | 248509 |
| Spectralis_TRAIN034 | 31 | 0 | 0 | 10754 | 0 | 0 |
| Spectralis_TRAIN041 | 3 | 0 | 0 | 384 | 0 | 0 |
| Topcon_TRAIN057 | 0 | 79 | 94 | 0 | 302634 | 1683845 |
| Topcon_TRAIN062 | 26 | 0 | 0 | 33797 | 0 | 0 |
| **total** | 256 | 209 | 151 | 2443035 | 2603392 | 1932354 |

## Validation (7 patients)

| patient | slices IRF | slices SRF | slices PED |
|---|---:|---:|---:|
| Cirrus_TRAIN011 | 34 | 41 | 22 |
| Cirrus_TRAIN015 | 0 | 100 | 84 |
| Spectralis_TRAIN036 | 23 | 0 | 0 |
| Spectralis_TRAIN046 | 36 | 3 | 34 |
| Spectralis_TRAIN048 | 30 | 0 | 0 |
| Topcon_TRAIN050 | 37 | 0 | 44 |
| Topcon_TRAIN066 | 38 | 0 | 0 |
| **total** | 198 | 144 | 184 |

## Consequences

- **Test SRF and PED scores each depend mostly on one patient.** Cirrus_TRAIN020 holds 86.7% of the SRF pixels, Topcon_TRAIN057 holds 87.1% of the PED pixels. Treat per-class scores as descriptive ([ADR 0014](../decisions/0014-jeden-dice-na-pacjenta.md)).
- SRF occurs in 3 test patients and PED in 2. A confidence interval over patients makes no sense for these classes.
- Neither Spectralis test patient has SRF or PED: report "brak w danych", not 0 ([ADR 0016](../decisions/0016-porownanie-skanerow.md)).
- 98% of the test IRF pixels come from the three Cirrus patients, so the pooled IRF score mostly describes Cirrus.
- Spectralis_TRAIN041 has 384 fluid pixels in 3 slices. In a per-patient mean it weighs 1/7, so a small false region can shift the result.
- Calibration on validation sees SRF in 3 patients (one with only 3 slices) and PED in 4.
