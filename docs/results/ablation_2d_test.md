# Per-patient evaluation: test split

## Patients (test)

| Model | Scanner | Patient | IRF | SRF | PED | Fluid | IRF px if absent | SRF px if absent | PED px if absent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test20 | Cirrus | Cirrus_TRAIN007 | 0.5925 | none in data | none in data | 0.5925 | - | 0 | 0 |
| test20 | Cirrus | Cirrus_TRAIN008 | 0.8358 | 0.8522 | none in data | 0.8365 | - | - | 0 |
| test20 | Cirrus | Cirrus_TRAIN020 | 0.6704 | 0.8393 | 0.3695 | 0.7466 | - | - | - |
| test20 | Spectralis | Spectralis_TRAIN034 | 0.6330 | none in data | none in data | 0.6330 | - | 0 | 0 |
| test20 | Spectralis | Spectralis_TRAIN041 | 0.3650 | none in data | none in data | 0.3650 | - | 0 | 0 |
| test20 | Topcon | Topcon_TRAIN057 | none in data | 0.7888 | 0.8524 | 0.8392 | 460 | - | - |
| test20 | Topcon | Topcon_TRAIN062 | 0.5055 | none in data | none in data | 0.5055 | - | 0 | 0 |
| test33_2d | Cirrus | Cirrus_TRAIN007 | 0.5965 | none in data | none in data | 0.5965 | - | 0 | 0 |
| test33_2d | Cirrus | Cirrus_TRAIN008 | 0.8369 | 0.8501 | none in data | 0.8374 | - | - | 0 |
| test33_2d | Cirrus | Cirrus_TRAIN020 | 0.6903 | 0.8502 | 0.4133 | 0.7667 | - | - | - |
| test33_2d | Spectralis | Spectralis_TRAIN034 | 0.5430 | none in data | none in data | 0.5430 | - | 0 | 0 |
| test33_2d | Spectralis | Spectralis_TRAIN041 | 0.1607 | none in data | none in data | 0.1607 | - | 0 | 0 |
| test33_2d | Topcon | Topcon_TRAIN057 | none in data | 0.7908 | 0.8515 | 0.8388 | 1972 | - | - |
| test33_2d | Topcon | Topcon_TRAIN062 | 0.5623 | none in data | none in data | 0.5623 | - | 0 | 0 |

`px if absent`: predicted pixels of a fluid that the patient's ground truth does not contain.

## Cirrus (test): mean Dice over patients

| Model | IRF | SRF | PED | Fluid |
| --- | --- | --- | --- | --- |
| test20 | 0.6996 (n=3) | 0.8458 (n=2) | 0.3695 (n=1) | 0.7252 (n=3) |
| test33_2d | 0.7079 (n=3) | 0.8502 (n=2) | 0.4133 (n=1) | 0.7336 (n=3) |

## Spectralis (test): mean Dice over patients

| Model | IRF | SRF | PED | Fluid |
| --- | --- | --- | --- | --- |
| test20 | 0.4990 (n=2) | none in data | none in data | 0.4990 (n=2) |
| test33_2d | 0.3519 (n=2) | none in data | none in data | 0.3519 (n=2) |

## Topcon (test): mean Dice over patients

| Model | IRF | SRF | PED | Fluid |
| --- | --- | --- | --- | --- |
| test20 | 0.5055 (n=1) | 0.7888 (n=1) | 0.8524 (n=1) | 0.6723 (n=2) |
| test33_2d | 0.5623 (n=1) | 0.7908 (n=1) | 0.8515 (n=1) | 0.7006 (n=2) |

## Fluid Dice against test20 (test): paired patient bootstrap

| Model | Mean difference | 95% CI | Patients |
| --- | --- | --- | --- |
| test33_2d | -0.0304 | [-0.0970, +0.0205] | 7 |
