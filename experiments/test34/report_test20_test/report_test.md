# Per-patient evaluation: test split

## Patients (test)

| Model | Scanner | Patient | IRF | SRF | PED | Fluid | IRF px if absent | SRF px if absent | PED px if absent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test20 | Cirrus | Cirrus_TRAIN007 | 0.5900 | none in data | none in data | 0.5900 | - | 0 | 0 |
| test20 | Cirrus | Cirrus_TRAIN008 | 0.8357 | 0.8522 | none in data | 0.8364 | - | - | 0 |
| test20 | Cirrus | Cirrus_TRAIN020 | 0.6682 | 0.8398 | 0.3719 | 0.7481 | - | - | - |
| test20 | Spectralis | Spectralis_TRAIN034 | 0.6328 | none in data | none in data | 0.6328 | - | 0 | 0 |
| test20 | Spectralis | Spectralis_TRAIN041 | 0.1692 | none in data | none in data | 0.1692 | - | 0 | 0 |
| test20 | Topcon | Topcon_TRAIN057 | none in data | 0.7893 | 0.8539 | 0.8404 | 295 | - | - |
| test20 | Topcon | Topcon_TRAIN062 | 0.5059 | none in data | none in data | 0.5059 | - | 0 | 0 |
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
| experts_raw | Cirrus | Cirrus_TRAIN007 | 0.7279 | none in data | none in data | 0.7279 | - | 0 | 0 |
| experts_raw | Cirrus | Cirrus_TRAIN008 | 0.8517 | 0.6269 | none in data | 0.8437 | - | - | 0 |
| experts_raw | Cirrus | Cirrus_TRAIN020 | 0.6138 | 0.8961 | 0.5200 | 0.8146 | - | - | - |
| experts_raw | Spectralis | Spectralis_TRAIN034 | 0.6575 | none in data | none in data | 0.6575 | - | 0 | 0 |
| experts_raw | Spectralis | Spectralis_TRAIN041 | 0.0000 | none in data | none in data | 0.0000 | - | 0 | 0 |
| experts_raw | Topcon | Topcon_TRAIN057 | none in data | 0.7891 | 0.7904 | 0.7902 | 0 | - | - |
| experts_raw | Topcon | Topcon_TRAIN062 | 0.5241 | none in data | none in data | 0.5241 | - | 0 | 0 |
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
| test20 | 0.6980 (n=3) | 0.8460 (n=2) | 0.3719 (n=1) | 0.7249 (n=3) |
| experts | 0.6920 (n=3) | 0.7425 (n=2) | 0.4885 (n=1) | 0.7846 (n=3) |
| experts_base | 0.7157 (n=3) | 0.8548 (n=2) | 0.4931 (n=1) | 0.7618 (n=3) |
| experts_raw | 0.7312 (n=3) | 0.7615 (n=2) | 0.5200 (n=1) | 0.7954 (n=3) |
| test26cal | 0.7269 (n=3) | 0.8486 (n=2) | 0.3890 (n=1) | 0.7660 (n=3) |

## Spectralis (test): mean Dice over patients

| Model | IRF | SRF | PED | Fluid |
| --- | --- | --- | --- | --- |
| test20 | 0.4010 (n=2) | none in data | none in data | 0.4010 (n=2) |
| experts | 0.2806 (n=2) | none in data | none in data | 0.2806 (n=2) |
| experts_base | 0.3449 (n=2) | none in data | none in data | 0.3449 (n=2) |
| experts_raw | 0.3288 (n=2) | none in data | none in data | 0.3288 (n=2) |
| test26cal | 0.3288 (n=2) | none in data | none in data | 0.3288 (n=2) |

## Topcon (test): mean Dice over patients

| Model | IRF | SRF | PED | Fluid |
| --- | --- | --- | --- | --- |
| test20 | 0.5059 (n=1) | 0.7893 (n=1) | 0.8539 (n=1) | 0.6732 (n=2) |
| experts | 0.5316 (n=1) | 0.7847 (n=1) | 0.7891 (n=1) | 0.6599 (n=2) |
| experts_base | 0.5164 (n=1) | 0.8042 (n=1) | 0.8366 (n=1) | 0.6732 (n=2) |
| experts_raw | 0.5241 (n=1) | 0.7891 (n=1) | 0.7904 (n=1) | 0.6571 (n=2) |
| test26cal | 0.5064 (n=1) | 0.8017 (n=1) | 0.8288 (n=1) | 0.6648 (n=2) |

## Fluid Dice against test20 (test): paired patient bootstrap

| Model | Mean difference | 95% CI | Patients |
| --- | --- | --- | --- |
| experts | -0.0126 | [-0.0844, +0.0607] | 7 |
| experts_base | -0.0002 | [-0.0616, +0.0418] | 7 |
| experts_raw | +0.0050 | [-0.0646, +0.0665] | 7 |
| test26cal | -0.0054 | [-0.0687, +0.0461] | 7 |
