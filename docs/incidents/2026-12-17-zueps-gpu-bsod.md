# Incident: zueps reboots with GPU driver BSOD

Date: 2026-12-17
Status: open

## Symptom

BSOD `0x116` VIDEO_TDR_FAILURE in `nvlddmkm.sys` (Kernel-Power 41 at 08:44 and 09:28, dumps in `C:\Windows\Minidump`). The RETFound CPU benchmark was lost with the 08:44 reboot.

## Root cause

Unknown: hardware or driver not verified. Driver at the time: 32.0.16.1088 (610.88).

## Fix

Mitigation, effect unproven: GPU power limit 140 W and clocks locked 210-1700 MHz (startup task `octgpulimits`), `TdrDelay` / `TdrDdiDelay` = 60 s. If it recurs: roll the driver back to 596.36 or check the PSU.

## Prevention

Training is resumable with `--resume <run dir>` ([ADR 0009](../decisions/0009-wznawialny-trening.md), [INFRASTRUCTURE](../INFRASTRUCTURE.md)).
