# Per-patient evaluation: val split

## Patients (val)

| Model | Scanner | Patient | IRF | SRF | PED | Fluid | IRF px if absent | SRF px if absent | PED px if absent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test20 | Cirrus | Cirrus_TRAIN011 | 0.6844 | 0.7058 | 0.2042 | 0.5709 | - | - | - |
| test20 | Cirrus | Cirrus_TRAIN015 | none in data | 0.8462 | 0.9130 | 0.8997 | 0 | - | - |
| test20 | Spectralis | Spectralis_TRAIN036 | 0.6268 | none in data | none in data | 0.6268 | - | 0 | 0 |
| test20 | Spectralis | Spectralis_TRAIN046 | 0.6338 | 0.0726 | 0.8684 | 0.8219 | - | - | - |
| test20 | Spectralis | Spectralis_TRAIN048 | 0.5556 | none in data | none in data | 0.5556 | - | 0 | 0 |
| test20 | Topcon | Topcon_TRAIN050 | 0.5154 | none in data | 0.6876 | 0.5940 | - | 1750 | - |
| test20 | Topcon | Topcon_TRAIN066 | 0.6318 | none in data | none in data | 0.6318 | - | 0 | 0 |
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
| experts_raw | Cirrus | Cirrus_TRAIN011 | 0.7549 | 0.7783 | 0.3828 | 0.7075 | - | - | - |
| experts_raw | Cirrus | Cirrus_TRAIN015 | none in data | 0.8309 | 0.9008 | 0.8878 | 0 | - | - |
| experts_raw | Spectralis | Spectralis_TRAIN036 | 0.7236 | none in data | none in data | 0.7236 | - | 0 | 0 |
| experts_raw | Spectralis | Spectralis_TRAIN046 | 0.5684 | 0.0000 | 0.7208 | 0.6987 | - | - | - |
| experts_raw | Spectralis | Spectralis_TRAIN048 | 0.6418 | none in data | none in data | 0.6418 | - | 0 | 0 |
| experts_raw | Topcon | Topcon_TRAIN050 | 0.5127 | none in data | 0.5850 | 0.5527 | - | 0 | - |
| experts_raw | Topcon | Topcon_TRAIN066 | 0.7062 | none in data | none in data | 0.7062 | - | 0 | 0 |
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
| test20 | 0.6844 (n=1) | 0.7760 (n=2) | 0.5586 (n=2) | 0.7353 (n=2) |
| experts | 0.7475 (n=1) | 0.8002 (n=2) | 0.6325 (n=2) | 0.7937 (n=2) |
| experts_base | 0.7347 (n=1) | 0.7937 (n=2) | 0.6006 (n=2) | 0.7715 (n=2) |
| experts_raw | 0.7549 (n=1) | 0.8046 (n=2) | 0.6418 (n=2) | 0.7976 (n=2) |
| test26cal | 0.7363 (n=1) | 0.7693 (n=2) | 0.5572 (n=2) | 0.7317 (n=2) |

## Spectralis (val): mean Dice over patients

| Model | IRF | SRF | PED | Fluid |
| --- | --- | --- | --- | --- |
| test20 | 0.6054 (n=3) | 0.0726 (n=1) | 0.8684 (n=1) | 0.6681 (n=3) |
| experts | 0.6364 (n=3) | 0.0000 (n=1) | 0.7393 (n=1) | 0.6933 (n=3) |
| experts_base | 0.6312 (n=3) | 0.0811 (n=1) | 0.8909 (n=1) | 0.7016 (n=3) |
| experts_raw | 0.6446 (n=3) | 0.0000 (n=1) | 0.7208 (n=1) | 0.6881 (n=3) |
| test26cal | 0.6261 (n=3) | 0.0758 (n=1) | 0.8900 (n=1) | 0.7143 (n=3) |

## Topcon (val): mean Dice over patients

| Model | IRF | SRF | PED | Fluid |
| --- | --- | --- | --- | --- |
| test20 | 0.5736 (n=2) | none in data | 0.6876 (n=1) | 0.6129 (n=2) |
| experts | 0.6069 (n=2) | none in data | 0.6122 (n=1) | 0.6493 (n=2) |
| experts_base | 0.5869 (n=2) | none in data | 0.7159 (n=1) | 0.6357 (n=2) |
| experts_raw | 0.6095 (n=2) | none in data | 0.5850 (n=1) | 0.6295 (n=2) |
| test26cal | 0.5964 (n=2) | none in data | 0.7020 (n=1) | 0.6390 (n=2) |

## Fluid Dice against test20 (val): paired patient bootstrap

| Model | Mean difference | 95% CI | Patients |
| --- | --- | --- | --- |
| experts | +0.0379 | [-0.0342, +0.1028] | 7 |
| experts_base | +0.0312 | [+0.0185, +0.0459] | 7 |
| experts_raw | +0.0311 | [-0.0366, +0.0899] | 7 |
| test26cal | +0.0262 | [+0.0061, +0.0482] | 7 |
