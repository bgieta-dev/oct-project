# Incident: zueps unreachable after reboot until user login

Date: 2026-12-17
Status: open

## Symptom

zueps dropped off the Tailscale network after every restart until someone logged in.

## Root cause

Tailscale `ForceDaemon` (unattended mode) was not set, so the automatic service did not connect without a user session.

## Fix

`tailscale set --unattended`; `sshd` and `Tailscale` set to automatic with restart on failure; `sshd` firewall rule on profile `Any`; `gupdate` service disabled.

## Prevention

Open: a reboot test without login has not been run. `tailscale debug prefs` must show `"ForceDaemon": true`.
