# Temple R2 · Three dance cycles for Unitree G1

**One START runs three cycles in 85.5 seconds.** The first pass includes the opening. The next two skip the first three seconds and blend across the join over 0.4 seconds. The controller then requests standing feedback. Motor commands continue during the hold.

| Pass | Policy segment | Elapsed time |
|---|---|---|
| 1 | 0–30.5 s | 0–30.5 s |
| 2 | 3–30.5 s | 30.5–58 s |
| 3 | 3–30.5 s | 58–85.5 s |

**No ONNX weights are included or downloaded.** You need your own matching export for simulation. The live launcher also checks the original Temple export. Without these files you can still review the [loop code](R2/organizer_loop.py) and [recorded simulation results](R2/organizer/intro.log).

## 1. Download the snapshot

On Ubuntu x86-64, [download the ZIP](https://github.com/fjkrch/temple-r2-three-cycles/archive/refs/heads/main.zip) and extract with Linux unzip to preserve symbolic links. Use a fresh folder.

```bash
cd ~/Downloads
unzip temple-r2-three-cycles-main.zip
cd temple-r2-three-cycles-main/R2
```

## 2. Add your private files locally

The examples use Organizer. For GSF, BEARHUSS or RoboticsIsGoodForYou, see [team flags and file paths](DEPLOY.md#choose-a-policy).

Copy each file to the indicated path relative to R2. Keep both directories separate, since both files must be named policy.onnx.

| Export | Destination | Needed for |
|---|---|---|
| G1-R2-Organizer-Smooth-Technical-20261217.onnx | `organizer/policy.onnx` | Simulation and live |
| Original Temple R2 VM-I | `temple-17/Temple-R2/policy.onnx` | Live asset checks |

Verify the Organizer file from R2. A mismatch means you need the matching export. Keep the integrity checks intact.

```bash
echo 'f210436e00dd7e71cd399ff22461faaa6db39a499295aebfbcb0ab96a2709ad1  organizer/policy.onnx' | sha256sum -c -
```

## 3. Run offline first

Use Python 3.10 with venv support. These commands run MuJoCo locally without connecting to a robot.

```bash
python3.10 -m venv ~/.venvs/temple-r2
source ~/.venvs/temple-r2/bin/activate
python -m pip install numpy==2.2.6 onnxruntime==1.23.2 mujoco==3.17.0
python -IBu organizer_gate.py --loop --intro
```

The recorded Organizer run survived 10 of 10 trials with 0–10 ms simulated sensor delay. The threshold was 8 of 10. The simulation covers two joins. It does not verify hardware, real-time delivery or recovery after the third cycle.

## 4. Live operation for trained crews

Read [the deployment guide](DEPLOY.md) before using the live launcher. It assumes a separately configured G1 workstation with CycloneDDS 0.10.2, the simulation dependencies above, a shared session lock directory and wired robot networking. The SDK source is bundled. The offline virtual environment alone does not set up hardware.

The live command can move the robot. Keep fall arrest attached. **Omitting `--intro` from the looping command causes indefinite repetition.** This snapshot contains no music player or automatic updater.

## Credits

Includes the [Unitree SDK](sdk/LICENSE), [G1 simulation assets](R2/g1-local2/robot/LICENSE) and the packet encoder from the [G1 hackathon deployment kit](https://github.com/jordipck/g1-hackathon-deploy).
