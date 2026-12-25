# Per-patient evaluation: val split

## Patients (val)

| Model | Scanner | Patient | IRF | SRF | PED | Fluid | IRF px if absent | SRF px if absent | PED px if absent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test24 | Cirrus | Cirrus_TRAIN011 | 0.6792 | 0.6919 | 0.1990 | 0.5472 | - | - | - |
| test24 | Cirrus | Cirrus_TRAIN015 | none in data | 0.8467 | 0.9154 | 0.9017 | 0 | - | - |
| test24 | Spectralis | Spectralis_TRAIN036 | 0.5896 | none in data | none in data | 0.5896 | - | 0 | 0 |
| test24 | Spectralis | Spectralis_TRAIN046 | 0.6260 | 0.0758 | 0.8900 | 0.8344 | - | - | - |
| test24 | Spectralis | Spectralis_TRAIN048 | 0.5198 | none in data | none in data | 0.5198 | - | 0 | 0 |
| test24 | Topcon | Topcon_TRAIN050 | 0.5179 | none in data | 0.7020 | 0.5991 | - | 5884 | - |
| test24 | Topcon | Topcon_TRAIN066 | 0.5985 | none in data | none in data | 0.5985 | - | 0 | 0 |
| test26cal | Cirrus | Cirrus_TRAIN011 | 0.7363 | 0.6919 | 0.1990 | 0.5618 | - | - | - |
| test26cal | Cirrus | Cirrus_TRAIN015 | none in data | 0.8467 | 0.9154 | 0.9017 | 0 | - | - |
| test26cal | Spectralis | Spectralis_TRAIN036 | 0.6925 | none in data | none in data | 0.6925 | - | 0 | 0 |
| test26cal | Spectralis | Spectralis_TRAIN046 | 0.5645 | 0.0758 | 0.8900 | 0.8292 | - | - | - |
| test26cal | Spectralis | Spectralis_TRAIN048 | 0.6212 | none in data | none in data | 0.6212 | - | 0 | 0 |
| test26cal | Topcon | Topcon_TRAIN050 | 0.5189 | none in data | 0.7020 | 0.6041 | - | 5884 | - |
| test26cal | Topcon | Topcon_TRAIN066 | 0.6739 | none in data | none in data | 0.6739 | - | 0 | 0 |

`px if absent`: predicted pixels of a fluid that the patient's ground truth does not contain.

## Cirrus (val): mean Dice over patients

| Model | IRF | SRF | PED | Fluid |
| --- | --- | --- | --- | --- |
| test24 | 0.6792 (n=1) | 0.7693 (n=2) | 0.5572 (n=2) | 0.7245 (n=2) |
| test26cal | 0.7363 (n=1) | 0.7693 (n=2) | 0.5572 (n=2) | 0.7317 (n=2) |

## Spectralis (val): mean Dice over patients

| Model | IRF | SRF | PED | Fluid |
| --- | --- | --- | --- | --- |
| test24 | 0.5785 (n=3) | 0.0758 (n=1) | 0.8900 (n=1) | 0.6479 (n=3) |
| test26cal | 0.6261 (n=3) | 0.0758 (n=1) | 0.8900 (n=1) | 0.7143 (n=3) |

## Topcon (val): mean Dice over patients

| Model | IRF | SRF | PED | Fluid |
| --- | --- | --- | --- | --- |
| test24 | 0.5582 (n=2) | none in data | 0.7020 (n=1) | 0.5988 (n=2) |
| test26cal | 0.5964 (n=2) | none in data | 0.7020 (n=1) | 0.6390 (n=2) |

## Fluid Dice against test24 (val): paired patient bootstrap

| Model | Mean difference | 95% CI | Patients |
| --- | --- | --- | --- |
| test26cal | +0.0420 | [+0.0107, +0.0757] | 7 |
