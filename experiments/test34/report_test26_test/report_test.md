# Per-patient evaluation: test split

## Patients (test)

| Model | Scanner | Patient | IRF | SRF | PED | Fluid | IRF px if absent | SRF px if absent | PED px if absent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test26cal | Cirrus | Cirrus_TRAIN007 | 0.6947 | none in data | none in data | 0.6947 | - | 0 | 0 |
| test26cal | Cirrus | Cirrus_TRAIN008 | 0.8493 | 0.8479 | none in data | 0.8492 | - | - | 0 |
| test26cal | Cirrus | Cirrus_TRAIN020 | 0.6368 | 0.8492 | 0.3890 | 0.7542 | - | - | - |
| test26cal | Spectralis | Spectralis_TRAIN034 | 0.6577 | none in data | none in data | 0.6577 | - | 0 | 0 |
| test26cal | Spectralis | Spectralis_TRAIN041 | 0.0000 | none in data | none in data | 0.0000 | - | 0 | 0 |
| test26cal | Topcon | Topcon_TRAIN057 | none in data | 0.8017 | 0.8288 | 0.8232 | 0 | - | - |
| test26cal | Topcon | Topcon_TRAIN062 | 0.5064 | none in data | none in data | 0.5064 | - | 0 | 0 |
| experts | Cirrus | Cirrus_TRAIN007 | 0.7492 | none in data | none in data | 0.7492 | - | 0 | 0 |
| experts | Cirrus | Cirrus_TRAIN008 | 0.8086 | 0.5880 | none in data | 0.8000 | - | - | 0 |
| experts | Cirrus | Cirrus_TRAIN020 | 0.5180 | 0.8971 | 0.4885 | 0.8045 | - | - | - |
| experts | Spectralis | Spectralis_TRAIN034 | 0.5612 | none in data | none in data | 0.5612 | - | 0 | 0 |
| experts | Spectralis | Spectralis_TRAIN041 | 0.0000 | none in data | none in data | 0.0000 | - | 0 | 0 |
| experts | Topcon | Topcon_TRAIN057 | none in data | 0.7847 | 0.7891 | 0.7882 | 0 | - | - |
| experts | Topcon | Topcon_TRAIN062 | 0.5316 | none in data | none in data | 0.5316 | - | 0 | 0 |
| experts_base | Cirrus | Cirrus_TRAIN007 | 0.6453 | none in data | none in data | 0.6453 | - | 0 | 0 |
| experts_base | Cirrus | Cirrus_TRAIN008 | 0.8474 | 0.8418 | none in data | 0.8472 | - | - | 0 |
| experts_base | Cirrus | Cirrus_TRAIN020 | 0.6545 | 0.8679 | 0.4931 | 0.7931 | - | - | - |
| experts_base | Spectralis | Spectralis_TRAIN034 | 0.6899 | none in data | none in data | 0.6899 | - | 0 | 0 |
| experts_base | Spectralis | Spectralis_TRAIN041 | 0.0000 | none in data | none in data | 0.0000 | - | 0 | 0 |
| experts_base | Topcon | Topcon_TRAIN057 | none in data | 0.8042 | 0.8366 | 0.8300 | 0 | - | - |
| experts_base | Topcon | Topcon_TRAIN062 | 0.5164 | none in data | none in data | 0.5164 | - | 0 | 0 |

`px if absent`: predicted pixels of a fluid that the patient's ground truth does not contain.

## Cirrus (test): mean Dice over patients

| Model | IRF | SRF | PED | Fluid |
| --- | --- | --- | --- | --- |
| test26cal | 0.7269 (n=3) | 0.8486 (n=2) | 0.3890 (n=1) | 0.7660 (n=3) |
| experts | 0.6920 (n=3) | 0.7425 (n=2) | 0.4885 (n=1) | 0.7846 (n=3) |
| experts_base | 0.7157 (n=3) | 0.8548 (n=2) | 0.4931 (n=1) | 0.7618 (n=3) |

## Spectralis (test): mean Dice over patients

| Model | IRF | SRF | PED | Fluid |
| --- | --- | --- | --- | --- |
| test26cal | 0.3288 (n=2) | none in data | none in data | 0.3288 (n=2) |
| experts | 0.2806 (n=2) | none in data | none in data | 0.2806 (n=2) |
| experts_base | 0.3449 (n=2) | none in data | none in data | 0.3449 (n=2) |

## Topcon (test): mean Dice over patients

| Model | IRF | SRF | PED | Fluid |
| --- | --- | --- | --- | --- |
| test26cal | 0.5064 (n=1) | 0.8017 (n=1) | 0.8288 (n=1) | 0.6648 (n=2) |
| experts | 0.5316 (n=1) | 0.7847 (n=1) | 0.7891 (n=1) | 0.6599 (n=2) |
| experts_base | 0.5164 (n=1) | 0.8042 (n=1) | 0.8366 (n=1) | 0.6732 (n=2) |

## Fluid Dice against test26cal (test): paired patient bootstrap

| Model | Mean difference | 95% CI | Patients |
| --- | --- | --- | --- |
| experts | -0.0072 | [-0.0477, +0.0294] | 7 |
| experts_base | +0.0052 | [-0.0159, +0.0229] | 7 |
