# Per-patient evaluation: val split

## Patients (val)

| Model | Scanner | Patient | IRF | SRF | PED | Fluid | IRF px if absent | SRF px if absent | PED px if absent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test26cal | Cirrus | Cirrus_TRAIN011 | 0.7363 | 0.6919 | 0.1990 | 0.5618 | - | - | - |
| test26cal | Cirrus | Cirrus_TRAIN015 | none in data | 0.8467 | 0.9154 | 0.9017 | 0 | - | - |
| test26cal | Spectralis | Spectralis_TRAIN036 | 0.6925 | none in data | none in data | 0.6925 | - | 0 | 0 |
| test26cal | Spectralis | Spectralis_TRAIN046 | 0.5645 | 0.0758 | 0.8900 | 0.8292 | - | - | - |
| test26cal | Spectralis | Spectralis_TRAIN048 | 0.6212 | none in data | none in data | 0.6212 | - | 0 | 0 |
| test26cal | Topcon | Topcon_TRAIN050 | 0.5189 | none in data | 0.7020 | 0.6041 | - | 5884 | - |
| test26cal | Topcon | Topcon_TRAIN066 | 0.6739 | none in data | none in data | 0.6739 | - | 0 | 0 |
| experts | Cirrus | Cirrus_TRAIN011 | 0.7475 | 0.7758 | 0.3809 | 0.7148 | - | - | - |
| experts | Cirrus | Cirrus_TRAIN015 | none in data | 0.8246 | 0.8840 | 0.8725 | 0 | - | - |
| experts | Spectralis | Spectralis_TRAIN036 | 0.7481 | none in data | none in data | 0.7481 | - | 0 | 0 |
| experts | Spectralis | Spectralis_TRAIN046 | 0.5428 | 0.0000 | 0.7393 | 0.7135 | - | - | - |
| experts | Spectralis | Spectralis_TRAIN048 | 0.6182 | none in data | none in data | 0.6182 | - | 0 | 0 |
| experts | Topcon | Topcon_TRAIN050 | 0.4596 | none in data | 0.6122 | 0.5443 | - | 0 | - |
| experts | Topcon | Topcon_TRAIN066 | 0.7543 | none in data | none in data | 0.7543 | - | 0 | 0 |
| experts_base | Cirrus | Cirrus_TRAIN011 | 0.7347 | 0.7409 | 0.2825 | 0.6386 | - | - | - |
| experts_base | Cirrus | Cirrus_TRAIN015 | none in data | 0.8464 | 0.9187 | 0.9045 | 0 | - | - |
| experts_base | Spectralis | Spectralis_TRAIN036 | 0.6662 | none in data | none in data | 0.6662 | - | 0 | 0 |
| experts_base | Spectralis | Spectralis_TRAIN046 | 0.6325 | 0.0811 | 0.8909 | 0.8438 | - | - | - |
| experts_base | Spectralis | Spectralis_TRAIN048 | 0.5948 | none in data | none in data | 0.5948 | - | 0 | 0 |
| experts_base | Topcon | Topcon_TRAIN050 | 0.5146 | none in data | 0.7159 | 0.6123 | - | 1529 | - |
| experts_base | Topcon | Topcon_TRAIN066 | 0.6591 | none in data | none in data | 0.6591 | - | 0 | 0 |

`px if absent`: predicted pixels of a fluid that the patient's ground truth does not contain.

## Cirrus (val): mean Dice over patients

| Model | IRF | SRF | PED | Fluid |
| --- | --- | --- | --- | --- |
| test26cal | 0.7363 (n=1) | 0.7693 (n=2) | 0.5572 (n=2) | 0.7317 (n=2) |
| experts | 0.7475 (n=1) | 0.8002 (n=2) | 0.6325 (n=2) | 0.7937 (n=2) |
| experts_base | 0.7347 (n=1) | 0.7937 (n=2) | 0.6006 (n=2) | 0.7715 (n=2) |

## Spectralis (val): mean Dice over patients

| Model | IRF | SRF | PED | Fluid |
| --- | --- | --- | --- | --- |
| test26cal | 0.6261 (n=3) | 0.0758 (n=1) | 0.8900 (n=1) | 0.7143 (n=3) |
| experts | 0.6364 (n=3) | 0.0000 (n=1) | 0.7393 (n=1) | 0.6933 (n=3) |
| experts_base | 0.6312 (n=3) | 0.0811 (n=1) | 0.8909 (n=1) | 0.7016 (n=3) |

## Topcon (val): mean Dice over patients

| Model | IRF | SRF | PED | Fluid |
| --- | --- | --- | --- | --- |
| test26cal | 0.5964 (n=2) | none in data | 0.7020 (n=1) | 0.6390 (n=2) |
| experts | 0.6069 (n=2) | none in data | 0.6122 (n=1) | 0.6493 (n=2) |
| experts_base | 0.5869 (n=2) | none in data | 0.7159 (n=1) | 0.6357 (n=2) |

## Fluid Dice against test26cal (val): paired patient bootstrap

| Model | Mean difference | 95% CI | Patients |
| --- | --- | --- | --- |
| experts | +0.0116 | [-0.0512, +0.0751] | 7 |
| experts_base | +0.0050 | [-0.0164, +0.0320] | 7 |
