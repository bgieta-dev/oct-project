# Incident: full C: disk broke checkpoint saves on zueps

Date: 2026-10-15
Status: resolved

## Symptom

`RuntimeError: [enforce fail at inline_container.cc:672] . unexpected pos 735593280 vs 735593168` in `torch.save`; the RETFound ablations test22 and test23 failed after epoch 1 and their checkpoints are unusable.

## Root cause

The `C:` disk of zueps was full.

## Fix

Run everything from `E:\python\oct-project`. Both ablations were rerun on 2026-12-17 as test30 and test31 ([EXPERIMENTS](../EXPERIMENTS.md)).

## Prevention

Check free space on `E:` before starting a run ([INFRASTRUCTURE](../INFRASTRUCTURE.md)). No automated check.
