"""Two independent MuJoCo sessions, each with a fresh START and a repeat from hold."""
import contextlib
import hashlib
from io import StringIO
from unittest.mock import patch

import numpy as np
import github_street as loop
import street_policy as r2
from virtual_g1 import VirtualG1


class Capture(VirtualG1):
    def __init__(self, assets, policy):
        super().__init__(assets, policy)
        self.trace = []

    def send(self, motors, target, kp, kd):
        if self.heights is not None:
            _, _, gyro, quat, q, dq = self.get()
            self.trace.append(np.concatenate((self.policy.prev, target, q, dq, gyro, quat)))
        super().send(motors, target, kp, kd)


class Clock:
    seconds = 0.
    def monotonic(self):
        return self.seconds
    def sleep(self, dt):
        self.seconds += dt
        loop.require(self.seconds <= 120, "Simulated repeat did not settle")


def session(p, run, assets):
    rig = Capture(assets, p)
    def key(*choices):
        if "START" not in choices or rig.ground_steps < 8*r2.HZ:
            return None
        return "DAMP" if len(rig.completed) == 2 else "START"
    with patch.object(loop, "time", Clock()), patch.object(loop.termios, "tcflush"), \
            patch.object(loop, "keyboard_command", key), contextlib.redirect_stdout(StringIO()) as log:
        run("dance", p, rig, interactive=False)
    loop.require(rig.stop and len(rig.completed) == 2 and len(rig.lift_checks) == 2,
                 "Expected two full dances and a stop")
    loop.require(log.getvalue().count("Steady readings after dance") == 2, "Incomplete return")
    a = np.asarray(rig.trace)
    loop.require(a.shape == (2*r2.FRAMES, 99) and np.isfinite(a).all(), "Wrong trace size")
    print("Right-foot lift at 8 seconds", ", ".join(f"{h[320,1]:.2f} cm" for h in rig.completed))
    return a.reshape(2, r2.FRAMES, 99)


def compare(p, run, assets):
    a = session(p, run, assets)
    b = session(r2.Policy(assets), run, assets)
    for idx, label in enumerate(("fresh START", "repeat START after hold")):
        trace = a[idx].tobytes()
        loop.require(trace == b[idx].tobytes(), f"{label} traces differed across sessions")
        print(f"PASS {label} across independently initialized sessions, {r2.FRAMES} frames")
        print("SHA-256", hashlib.sha256(trace).hexdigest())
    print(f"Within one session, maximum joint angle difference between STARTs "
          f"{np.max(abs(a[0,:,46:69]-a[1,:,46:69])):.6f} rad")
