"""Street's keyboard, standing feedback, dance, and pose ramp for a simulated G1."""
import os
import select
import sys
import termios
import time

if __name__ == "__main__":
    sys.exit("Run the R2 launcher with dance --cli --sim for the Temple R2 simulator.")

import numpy as np

from fullbody_control import control, transition
from street_policy import RAMP_S, SELECT, Abort, check


def require(ok, message):
    if not ok:
        raise Abort(message)


def ramp(P, R, gain):
    kp, kd = P.kp * gain, P.kd * gain
    # ramp to Temple entry pose
    gyro, quat, q0, dq = R.read(P.motors)
    n = int(RAMP_S / 0.02)
    print(f"[RAMP] moving to Temple entry pose over {RAMP_S:.0f} s")
    for i in range(n):
        if R.button(SELECT):
            raise Abort("SELECT pressed")
        gyro, quat, q, dq = R.read(P.motors)
        check(gyro, quat, q, dq)
        s = (i + 1) / n
        R.send(P.motors, (1 - s) * q0 + s * P.entry, kp * min(1, 2 * s), kd)
        time.sleep(0.02)
    print("[HOLD] at Temple entry pose.")


def keyboard_command(*words):
    # The hold loop must keep publishing while the operator types.
    fd = sys.stdin.fileno()
    if not select.select([fd], [], [], 0)[0]:
        return None
    line = os.read(fd, 4096)
    require(line, "Terminal input closed")
    for word in words:
        if line == (word + "\n").encode():
            return word
    print(f"Still holding. Type {' or '.join(words)} and press Enter, or Ctrl+C for damping.")
    return None


def quiet(sample):
    _, tilt, gyro, _, q, dq = sample
    return (tilt < 6 and np.max(abs(gyro)) < .3 and np.max(abs(dq)) < .65
            and min(q[3], q[9]) > -.08 and max(q[3], q[9]) < .9)


def standing_feedback(repo, policy, sensors, robot, stopping, *, entry=None, completed=None):
    """Keep publishing feedback until a fresh permitted terminal command."""
    returning = completed is not None
    require(returning != (entry is not None), "Invalid standing phase")
    elbows = [16, 21]
    if returning:
        # Preserve action history. Ignore any lines queued during the dance.
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
        print("[RETURN] Blending into ONNX standing feedback. Virtual G1 only.")
        print("DAMP ends the simulated hold.")
    else:
        policy.reset()
        initial = entry[4][elbows].copy()
        print("[BALANCE] Temple ONNX standing feedback active. Virtual G1 only.")
    last = None
    frame = calm = 0
    ready = False
    period = 1. / policy.hz
    deadline = time.monotonic()
    while True:
        if stopping.is_set() or sensors.stop:
            raise repo.Abort("Stop requested")
        sample = sensors.get()
        tick, tilt, gyro, quat, q, dq = sample
        require(last is None or 0 < (tick-last) % 2**32 < 2**31,
                "Balance sensor clock stalled or reversed")
        last = tick
        # A short trial may finish mid-crouch. Keep the runner's dance checks
        # throughout the blend and apply the standing limit once it completes.
        if not returning or frame >= 16:
            require(tilt < 12, "Too much tilt during standing feedback")
        obs = gyro, quat, q, dq
        repo.check(*obs)
        # Both elbows should have moved from the ramp pose toward the standing
        # reference. Stillness by itself is insufficient evidence of control.
        responding = ((returning or np.all(np.abs(q[elbows] - initial) > .08))
                      and np.max(np.abs(q[elbows] - .45)) < .28)
        calm = calm+1 if frame >= 16 and responding and quiet(sample) else 0
        if ready and not calm:
            ready = False
            print("[BALANCE] Posture changed. Waiting for steady readings again.")
        if frame and frame % 200 == 0 and not ready and calm < 40:
            reason = "both elbows to respond" if not responding else "a steady upright posture"
            print(f"[BALANCE] Waiting for {reason}. Ctrl+C ends the rehearsal.")
        if not ready and calm >= 40:
            # Flush even partial input from the previous dance or recovery.
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
            ready = True
            if returning:
                print("[BALANCE] Steady readings after dance. ONNX hold active. Keep the terminal open.")
                print("The simulator is still running at 40 Hz.")
                print("[READY] START repeats the same dance from frame zero. DAMP ends the hold.")
                print("Simulation only.")
            else:
                print("[READY] Steady readings. Type START and press Enter to run the Temple dance.")
        elif ready:
            command = keyboard_command("START", "DAMP") if returning else keyboard_command("START")
            if command == "DAMP":
                return command
            if command == "START":
                require(quiet(sensors.get(neutral=True)), "Posture changed at START")
                require(not stopping.is_set() and not sensors.stop, "Stop requested")
                return command
        elif returning and keyboard_command("DAMP"):
            return "DAMP"
        if returning:
            action, target = control(policy, obs, completed, transition(frame, 16))
        else:
            action, target = control(policy, obs, 0, 1.)
        repo.check(*obs, action)
        # Ease away from the ramp pose over 0.4 s.
        if not returning and frame < 16:
            target = policy.entry + transition(frame,16)*(target-policy.entry)
        require(time.monotonic()-deadline < period, "Missed standing feedback deadline")
        robot.send(policy.motors, target, policy.kp, policy.kd)
        frame += 1
        deadline += period
        time.sleep(max(0.,deadline-time.monotonic()))


def cli_dances(repo, policy, sensors, robot, stopping, entry, seconds):
    """One ramp, then operator-triggered runs of the same GitHub policy."""
    period = 1. / policy.hz
    total = round(seconds * policy.hz)
    command = standing_feedback(repo, policy, sensors, robot, stopping, entry=entry)
    runs = 0
    while command == "START":
        runs += 1
        policy.reset()
        robot.begin_run(runs, total)
        print(f"[DANCE] running {seconds:.1f} s, run {runs}")
        deadline = time.monotonic()
        late = 0
        for frame in range(total):
            if robot.button(repo.SELECT):
                raise repo.Abort("SELECT pressed")
            obs = robot.read(policy.motors)
            action, target, _ = policy.step(*obs)
            require(policy.tick == frame+1, "Unexpected dance frame")
            repo.check(*obs, action)
            robot.send(policy.motors, target, policy.kp, policy.kd)
            deadline += period
            slack = deadline - time.monotonic()
            if slack < -period:
                late += 1
                if late > 5:
                    raise repo.Abort("Control loop running late")
            time.sleep(max(0., slack))
        robot.finish_run()
        print(f"[DANCE] finished {seconds:.1f} s, run {runs}")
        command = standing_feedback(repo, policy, sensors, robot, stopping, completed=total)
    require(command == "DAMP" and runs > 0, "Unexpected terminal command")
