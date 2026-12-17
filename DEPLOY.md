# Temple R2 Organizer three-cycle deployment

Use the full checkout. The launcher imports the bundled SDK and R1 packet encoder. This snapshot assumes the configured Linux laptop with the existing G1 Python environment at `~/Downloads/miniforge3/envs/g1`, the shared lock directory `~/g1-local`, and a direct route to `192.168.123.161` on `eno1`. It does not install the environment or configure networking.

## Live launcher

This command can move the robot. The hardware run and final recovery are unverified. The launcher requires manual debug mode and a trained crew with fall arrest. Follow the on-screen support and clearance instructions. It does not restore the Unitree controller automatically.

```bash
cd ~/Downloads/temple-r2-three-cycles-main/R2
./temple-real dance --cli --organizer --loop --intro
```

1. Confirm the launcher's prerequisites before typing `STAND`. This moves the joints.
2. Follow the placement prompt, then type `BALANCE` to start standing feedback.
3. When ready, type `START` once. The first pass runs from 0 to 30.5 seconds. The next two run from 3 to 30.5 seconds with a 0.4-second blend at each join. The total is 85.5 seconds at 40 Hz. There is no audio playback.
4. The launcher requests standing feedback after cycle three. Motors remain active. `FINISH` requests an earlier return at the next cycle boundary. In the ready hold, `START` repeats all three cycles. Follow the full-support prompt before typing `DAMP`. SELECT and Ctrl+C request damping, which can cause collapse.

Keep both flags. Omitting `--intro` with `--loop` selects indefinite repetition. Telemetry is buffered and saved under `R2/logs/` during shutdown.

## Offline simulation

From R2, run the following without a robot connection.

```bash
~/Downloads/miniforge3/envs/g1/bin/python -IBu organizer_gate.py --loop --intro
```

The recorded result in [intro.log](R2/organizer/intro.log) was 10/10 against the requested 8/10 survival threshold with 0–10 ms sensor delay. It covers three cycles and two joins. It does not exercise the live launcher or the return to hold.

## Local model files

Git and the bundle exclude ONNX weights. Before using a fresh checkout, restore your own matching files at the following paths. The Organizer launcher checks the original Temple assets as well.

- `R2/organizer/policy.onnx`
- `R2/temple-17/Temple-R2/policy.onnx`
