# Temple R2 three-cycle deployment

Use the full checkout. The launcher imports the bundled SDK and R1 packet encoder. This snapshot assumes the configured Linux laptop with the existing G1 Python environment at `~/Downloads/miniforge3/envs/g1`, the shared lock directory `~/g1-local`, and a direct route to `192.168.123.161` on `eno1`. It does not install the environment or configure networking.

## Choose a policy

Place your matching private export in the folder for its flag under R2, named `policy.onnx`. For example, BEARHUSS attempt 02 goes in `R2/bearhuss-02/policy.onnx`. The launcher verifies the file against [the pinned hashes](R2/organizer_policy.py). No weights are included.

| Export | Flag |
|---|---|
| Organizer Smooth Technical | `--organizer` |
| GSF T03 attempt 03 | `--gsf` |
| BEARHUSS T05 attempts 01, 02, 03 | `--bearhuss-01`, `--bearhuss-02`, `--bearhuss-03` |
| RoboticsIsGoodForYou T01 attempts 01, 02, 03 | `--robotics-01`, `--robotics-02`, `--robotics-03` |

The older flags `--bearhuss` and `--robotics` use their own folders and expect BEARHUSS 02 and Robotics 03 respectively. The team exports lack joint and gain metadata. Confirm the Temple interface with the exporter before hardware use.

From R2, substitute your chosen flag in both examples. The first command is offline. Read the live instructions before using the second.

```bash
python -IBu organizer_gate.py --bearhuss-02 --loop --intro
```

## Live launcher

This command can move the robot. The hardware run and final recovery are unverified. The launcher requires a verified empty controller name before low-level control and a trained crew with fall arrest. Follow the on-screen support and clearance instructions. It does not restore the Unitree controller automatically.

```bash
cd ~/Downloads/temple-r2-three-cycles-main/R2
./temple-real dance --cli --organizer --loop --intro
```

At startup, an empty controller name (`""`) skips release. With `ai` active, the launcher requires verified damping (FSM 1) and explicit `RELEASE` confirmation. From zero torque (FSM 0), it first requires a separate `DAMP` confirmation. Other states stop the sequence. The robot can go limp. Only confirm with full hoist support, feet clear, a trained remote operator ready and everyone 2 m clear. The launcher requests release once and verifies `""`. It stops on missing sensor feedback or failed verification. A release does not start the dance.

1. Confirm the launcher's prerequisites before typing `STAND`. This moves the joints.
2. Follow the placement prompt, then type `BALANCE` to start standing feedback.
3. When ready, type `START` once. The first pass runs from 0 to 30.5 seconds. The next two run from 3 to 30.5 seconds with a 0.4-second blend at each join. The total is 85.5 seconds at 40 Hz. There is no audio playback.
4. The launcher requests standing feedback after cycle three. Motors remain active. `FINISH` requests an earlier return at the next cycle boundary. In the ready hold, `START` repeats all three cycles. Follow the full-support prompt before typing `DAMP`. SELECT and Ctrl+C request damping, which can cause collapse.

Keep both flags. For Organizer, omitting `--intro` with `--loop` selects indefinite repetition. Telemetry is buffered and saved under `R2/logs/` during shutdown.

## Offline simulation

From R2, run the following without a robot connection.

```bash
~/Downloads/miniforge3/envs/g1/bin/python -IBu organizer_gate.py --loop --intro
```

The recorded result in [intro.log](R2/organizer/intro.log) was 10/10 against the requested 8/10 survival threshold with 0–10 ms sensor delay. It covers three cycles and two joins. It does not exercise the live launcher or the return to hold.

## Local model files

Git exclude ONNX weights. Before using a fresh checkout, restore your own matching files at the following paths. All live modes check the original Temple assets as well.

- `R2/organizer/policy.onnx` for Organizer, or the chosen team path above
- `R2/temple-17/Temple-R2/policy.onnx`
