# Incident: zueps reboots with GPU driver BSOD

Date: 2026-12-17
Status: open

## Symptom

BSOD `0x116` VIDEO_TDR_FAILURE in `nvlddmkm.sys` (Kernel-Power 41 at 08:44 and 09:28, dumps in `C:\Windows\Minidump`). The RETFound CPU benchmark was lost with the 08:44 reboot.

After the mitigations below the faults continued:

- 2026-12-19 00:25: bugcheck event 1001 (last boot 00:24:34).
- 2026-12-24 14:38: `nvlddmkm` event 153.
- 2026-12-25: `nvidia-smi` reported "GPU is lost" without a reboot.

## Root cause

Unknown: hardware or driver not verified. Driver at the time: 32.0.16.1088 (610.88).

## Fix

Not fixed. The mitigations did not stop the faults: GPU power limit 140 W and clocks locked 210-1700 MHz (startup task `octgpulimits`), `TdrDelay` / `TdrDdiDelay` = 60 s. Next to check: driver rollback to 596.36, PSU.

Recovery from "GPU is lost" without a reboot (worked on 2026-12-25): run the scheduled task `octrecover` (`recover_gpu.ps1`), then run `outputs\gpu_limits.bat` again, because recovery resets the power limit to 170 W. Confirm 140 W in `nvidia-smi`.

## Prevention

Training is resumable with `--resume <run dir>` ([ADR 0009](../decisions/0009-wznawialny-trening.md), [INFRASTRUCTURE](../INFRASTRUCTURE.md)).
