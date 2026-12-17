"""Interactive, isolated Street loop with the Temple VM-I model and virtual G1."""
import hashlib
from pathlib import Path
import signal
import socket
import sys
import termios
import threading

if any(name != "lo" for _, name in socket.if_nameindex()):
    raise SystemExit("Start this simulation through the isolated Temple launcher.")
signal.signal(signal.SIGINT, signal.default_int_handler)
HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
sys.path.insert(0, str(HERE))
import numpy as np
import onnx
import github_street as loop
import street_policy as policy
from virtual_g1 import VirtualG1

SECONDS = policy.SECONDS


def load():
    manifest = (HERE / "ASSETS.sha256").read_bytes()
    digest = lambda b: hashlib.sha256(b).hexdigest()
    loop.require(digest(manifest) == "cafa9ac0215b52a7e7624115430c49b1bc8cbee04afc277f1c585035e316fd81",
                 "Unexpected Temple asset manifest")
    for row in manifest.decode().splitlines():
        expected, name = row.split("  ", 1)
        loop.require(digest((HERE/name).read_bytes()) == expected, f"Changed asset {name}")
    graph = onnx.load(ASSETS / "policy.onnx", load_external_data=False)
    dims = {v.name: tuple(v.dims) for v in graph.graph.initializer}
    loop.require(dims.get("plan") == (1360, 23) and dims.get("nominal") == (1360, 51)
                 and dims.get("inner_clock") == (1360, 2), "Wrong Temple motion reference")
    p = policy.Policy(ASSETS)
    print("[SIM] Verified Temple VM-I and embedded R2 motion. 1,360 frames at 40 Hz, 34 s.")
    return p


def replay(p):
    with np.load(ASSETS / "baseline.npz", allow_pickle=False) as baseline:
        x, y = baseline["obs"], baseline["actions"]
    loop.require(x.shape == (1360, 80) and y.shape == (1360, 23), "Incorrect baseline dimensions")
    phase = np.arange(len(x))*2*np.pi/(p.hz*p.T)
    np.testing.assert_allclose(x[:, 9:11], np.column_stack([np.sin(phase), np.cos(phase)]), atol=1e-6)
    predicted = np.array([p.sess.run(["actions"], {"obs": row[None]})[0][0] for row in x])
    diff = float(np.max(np.abs(predicted - y)))
    loop.require(diff <= 1e-5, "Baseline replay mismatch")
    print(f"PASS Temple baseline 1360/1360, maximum absolute action difference {diff:.3g}")


def run(stage, p, rig, interactive=True):
    if interactive:
        loop.require(sys.stdin.isatty() and sys.stdout.isatty(), "Use an interactive terminal")
        flags = termios.tcgetattr(0)[3]
        loop.require(flags & termios.ICANON and flags & termios.ISIG,
                     "Terminal must have line input and Ctrl+C enabled")
        termios.tcflush(0, termios.TCIFLUSH)
        if input("[SIM] Type STAND to start the six-second pose ramp, Enter to cancel > ").strip() != "STAND":
            print("Cancelled before the virtual ramp.")
            return
    try:
        loop.ramp(p, rig, .5 if stage == "pose" else 1.)
        if stage == "pose":
            if interactive:
                termios.tcflush(0, termios.TCIFLUSH)
                input("[SIM] Pose held. Press Enter to finish > ")
            return
        if interactive:
            termios.tcflush(0, termios.TCIFLUSH)
            print("[STAND] Holding the virtual entry pose.")
            while input("[SIM] Type BALANCE to place both feet and start ONNX feedback > ").strip() != "BALANCE":
                termios.tcflush(0, termios.TCIFLUSH)
                print("[SIM] Waiting for BALANCE. Ctrl+C ends the rehearsal.")
        rig.place_feet()
        entry = rig.get(neutral=True)
        loop.require(loop.quiet(entry), "Virtual entry is moving")
        loop.cli_dances(policy, p, rig, rig, threading.Event(), entry, SECONDS[stage])
        loop.require(all(rig.lift_checks), "Simulated return completed, lift check failed")
        print(f"[SIM] Completed {len(rig.completed)} run(s). Peak tilt {rig.peak_tilt:.2f} deg.")
    finally:
        rig.damp()


def test(p):
    import contextlib
    import io
    from unittest.mock import patch

    class Clock:
        seconds = 0.
        def monotonic(self):
            return self.seconds
        def sleep(self, dt):
            self.seconds += dt
            loop.require(self.seconds < 120, "Simulated run did not settle")

    replay(p)
    for stage, seconds in SECONDS.items():
        rig = VirtualG1(ASSETS, p)
        commands = []
        clock = Clock()
        def key(*choices):
            # Each request must follow the real feedback loop's ready checks.
            if "START" not in choices or clock.seconds < 14:
                return None
            command = "DAMP" if len(rig.completed) == 2 else "START"
            loop.require(command in choices, "Unexpected prompt")
            commands.append(command)
            return command
        with patch.object(loop, "time", clock), patch.object(loop.termios, "tcflush"), \
                patch.object(loop, "keyboard_command", key), contextlib.redirect_stdout(io.StringIO()) as log:
            run(stage, p, rig, interactive=False)
        output = log.getvalue()
        loop.require(commands == ["START", "START", "DAMP"] and rig.stop, "Wrong command sequence")
        loop.require(output.count("[RAMP]") == 1 and output.count("[RETURN]") == 2
                     and output.count("Steady readings after dance") == 2, "Failed repetition or return")
        loop.require([len(h) for h in rig.completed] == [round(40*seconds)]*2, "Incomplete dance")
        print(f"PASS {stage} • one ramp, two runs of {int(40*seconds)} frames each, two steady returns, DAMP")
        if stage == "dance":
            print(f"Right sole at 8 s, runs 1 and 2: {rig.completed[0][320,1]:.2f} cm, "
                  f"{rig.completed[1][320,1]:.2f} cm. Peak speed {rig.max_speed:.2f} rad/s.")
    # Abort during the ramp. A missing stop must fail the test.
    rig = VirtualG1(ASSETS, p)
    with patch.object(loop, "time", Clock()), patch.object(rig, "button", return_value=True):
        try:
            run("dance", p, rig, interactive=False)
        except policy.Abort as err:
            loop.require(str(err) == "SELECT pressed" and rig.stop and not rig.grounded, "Unexpected stop")
        else:
            raise AssertionError("Failed simulated stop")
    print("PASS simulated stop before foot placement")


if __name__ == "__main__":
    try:
        p = load()
        stage = sys.argv[1]
        if stage == "audit":
            from audit import audit
            audit(p, run, ASSETS)
        elif stage == "repeat":
            from compare import compare
            compare(p, run, ASSETS)
        elif stage == "stress":
            from stress import stress
            if not stress(ASSETS, p, run):
                raise SystemExit(1)
        elif stage == "test":
            test(p)
        elif stage == "check":
            replay(p)
        else:
            run(stage, p, VirtualG1(ASSETS, p))
    except (KeyboardInterrupt, EOFError):
        raise SystemExit("Simulation cancelled.")
    except (OSError, ValueError, policy.Abort) as error:
        raise SystemExit(f"Simulation stopped. {error}")
