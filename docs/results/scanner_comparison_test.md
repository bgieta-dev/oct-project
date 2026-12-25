# Per-patient evaluation: test split

## Patients (test)

| Model | Scanner | Patient | IRF | SRF | PED | Fluid | IRF px if absent | SRF px if absent | PED px if absent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test24 | Cirrus | Cirrus_TRAIN007 | 0.5524 | none in data | none in data | 0.5524 | - | 0 | 0 |
| test24 | Cirrus | Cirrus_TRAIN008 | 0.8230 | 0.8479 | none in data | 0.8241 | - | - | 0 |
| test24 | Cirrus | Cirrus_TRAIN020 | 0.6808 | 0.8492 | 0.3890 | 0.7601 | - | - | - |
| test24 | Spectralis | Spectralis_TRAIN034 | 0.6251 | none in data | none in data | 0.6251 | - | 0 | 0 |
| test24 | Spectralis | Spectralis_TRAIN041 | 0.1014 | none in data | none in data | 0.1014 | - | 0 | 0 |
| test24 | Topcon | Topcon_TRAIN057 | none in data | 0.8017 | 0.8288 | 0.8230 | 1837 | - | - |
| test24 | Topcon | Topcon_TRAIN062 | 0.4768 | none in data | none in data | 0.4768 | - | 0 | 0 |
| test26cal | Cirrus | Cirrus_TRAIN007 | 0.6947 | none in data | none in data | 0.6947 | - | 0 | 0 |
| test26cal | Cirrus | Cirrus_TRAIN008 | 0.8493 | 0.8479 | none in data | 0.8492 | - | - | 0 |
| test26cal | Cirrus | Cirrus_TRAIN020 | 0.6368 | 0.8492 | 0.3890 | 0.7542 | - | - | - |
| test26cal | Spectralis | Spectralis_TRAIN034 | 0.6577 | none in data | none in data | 0.6577 | - | 0 | 0 |
| test26cal | Spectralis | Spectralis_TRAIN041 | 0.0000 | none in data | none in data | 0.0000 | - | 0 | 0 |
| test26cal | Topcon | Topcon_TRAIN057 | none in data | 0.8017 | 0.8288 | 0.8232 | 0 | - | - |
| test26cal | Topcon | Topcon_TRAIN062 | 0.5064 | none in data | none in data | 0.5064 | - | 0 | 0 |

`px if absent`: predicted pixels of a fluid that the patient's ground truth does not contain.

## Cirrus (test): mean Dice over patients

| Model | IRF | SRF | PED | Fluid |
| --- | --- | --- | --- | --- |
| test24 | 0.6854 (n=3) | 0.8486 (n=2) | 0.3890 (n=1) | 0.7122 (n=3) |
| test26cal | 0.7269 (n=3) | 0.8486 (n=2) | 0.3890 (n=1) | 0.7660 (n=3) |

## Spectralis (test): mean Dice over patients

| Model | IRF | SRF | PED | Fluid |
| --- | --- | --- | --- | --- |
| test24 | 0.3633 (n=2) | none in data | none in data | 0.3633 (n=2) |
| test26cal | 0.3288 (n=2) | none in data | none in data | 0.3288 (n=2) |

## Topcon (test): mean Dice over patients

| Model | IRF | SRF | PED | Fluid |
| --- | --- | --- | --- | --- |
| test24 | 0.4768 (n=1) | 0.8017 (n=1) | 0.8288 (n=1) | 0.6499 (n=2) |
| test26cal | 0.5064 (n=1) | 0.8017 (n=1) | 0.8288 (n=1) | 0.6648 (n=2) |

## Fluid Dice against test24 (test): paired patient bootstrap

| Model | Mean difference | 95% CI | Patients |
| --- | --- | --- | --- |
| test26cal | +0.0175 | [-0.0323, +0.0689] | 7 |
