#!/usr/bin/env python3
"""
Street 3302 - staged HARDWARE runner for Unitree G1 23-DoF (low-level, rt/lowcmd).

Use only with the policy author's approval and venue staff present,
robot hanging from the hoist. Run the stages in order:

  dry    READ-ONLY. Never creates a command publisher. Reads the real robot's
         sensors, runs the policy, prints what it WOULD command.
  pose   Robot HANGING in DEBUG mode (L2+R2). Slowly ramps all 23 joints
         to the policy's default pose and holds it. (--gain 0.5 is fine here.)
  dance  FEET FLAT ON THE FLOOR, hoist still attached with a little slack,
         debug mode. Ramp to default pose, wait for START on the remote,
         run the policy for --seconds (default 3 s), then damping.
         Requires --gain 1.0: in simulation the policy falls at lower gains,
         and in the air (hanging) it swings the legs violently.

Stops (all go to damping: kp=0, kd=8 on every joint, like the repo):
  remote SELECT, Ctrl+C in the Terminal, or any safety check failing.
  In debug mode Unitree's own controller is OFF: this program's stop,
  the hoist and the battery power button are the stops.

Examples:
  python street_hw_runner.py dry   --package ~/street-3302 --iface enx9c53223fc307
  python street_hw_runner.py pose  --package ~/street-3302 --iface enx9c53223fc307 --gain 0.5
  python street_hw_runner.py dance --package ~/street-3302 --iface enx9c53223fc307 --gain 1.0 --seconds 3
"""
import argparse, hashlib, json, math, sys, time
from pathlib import Path

import numpy as np
import onnxruntime as ort

POLICY_SHA256 = "d2aa55fbd496e2f56509212fc3bf180da1d7174e230b97845bf4a8ecdf46a2db"

# G1 motor numbers (unitree_hg, 29-slot layout) for the 23 policy joints
MOTOR_OF = {
    "left_hip_pitch_joint": 0, "left_hip_roll_joint": 1, "left_hip_yaw_joint": 2,
    "left_knee_joint": 3, "left_ankle_pitch_joint": 4, "left_ankle_roll_joint": 5,
    "right_hip_pitch_joint": 6, "right_hip_roll_joint": 7, "right_hip_yaw_joint": 8,
    "right_knee_joint": 9, "right_ankle_pitch_joint": 10, "right_ankle_roll_joint": 11,
    "waist_yaw_joint": 12,
    "left_shoulder_pitch_joint": 15, "left_shoulder_roll_joint": 16, "left_shoulder_yaw_joint": 17,
    "left_elbow_joint": 18, "left_wrist_roll_joint": 19,
    "right_shoulder_pitch_joint": 22, "right_shoulder_roll_joint": 23, "right_shoulder_yaw_joint": 24,
    "right_elbow_joint": 25, "right_wrist_roll_joint": 26,
}
SELECT, START = 3, 2          # wireless remote button indices (KeyMap)
MAX_ABS_ACTION = 10.0         # simulation peak was ~5.2
MAX_TILT_DEG = 50.0           # pelvis tilt from upright
MAX_JOINT_SPEED = 25.0        # rad/s, measured
RAMP_S = 6.0


def gravity_from_quat(q):      # q = w,x,y,z ; returns gravity in pelvis frame
    w, x, y, z = q
    return np.array([2 * (-z * x + w * y), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)])


class Policy:
    def __init__(self, pkg):
        pol, itf = pkg / "policy.onnx", pkg / "interface.json"
        h = hashlib.sha256(pol.read_bytes()).hexdigest()
        if h != POLICY_SHA256:
            sys.exit(f"policy.onnx hash mismatch ({h}). Stop.")
        C = json.load(open(itf))
        self.names = C["joint_order"]
        assert len(self.names) == 23 and set(self.names) == set(MOTOR_OF), "joint names mismatch"
        self.motors = [MOTOR_OF[n] for n in self.names]
        self.kp, self.kd = np.array(C["kp"]), np.array(C["kd"])
        self.default = np.array(C["default_joint_pos"])
        self.scale = np.array(C["output"]["scale"])
        self.lim = np.array(C["output"]["joint_limits"])
        self.cmd = np.array(C["command"], dtype=np.float64)
        self.hz = C["control_hz"]
        self.T = C["phase_period_s"]["R1"]
        self.sess = ort.InferenceSession(str(pol), providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self):
        self.prev = np.zeros(23, np.float32)
        self.tick = 0

    def step(self, gyro, quat, q, dq):
        t = self.tick / self.hz
        ph = 2 * math.pi * t / self.T
        obs = np.concatenate([gyro, gravity_from_quat(quat), self.cmd, [math.sin(ph), math.cos(ph)],
                              q - self.default, dq, self.prev]).astype(np.float32)[None]
        a = self.sess.run(["actions"], {"obs": obs})[0][0]
        self.prev = a
        self.tick += 1
        tgt = np.clip(self.default + self.scale * a, self.lim[:, 0], self.lim[:, 1])
        return a, tgt, t


class Robot:
    def __init__(self, iface, allow_commands):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber, ChannelPublisher
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_, LowCmd_
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.utils.crc import CRC
        ChannelFactoryInitialize(0, iface)
        self.state = None
        self.sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub.Init(self._cb, 10)
        self.pub = None
        if allow_commands:
            self.pub = ChannelPublisher("rt/lowcmd", LowCmd_)
            self.pub.Init()
            self.cmd = unitree_hg_msg_dds__LowCmd_()
            self.crc = CRC()

    def _cb(self, msg):
        self.state = msg

    def wait(self):
        t0 = time.time()
        while self.state is None or self.state.tick == 0:
            if time.time() - t0 > 5:
                sys.exit("No data from the robot in 5 s. Check cable / ping / interface name.")
            time.sleep(0.02)

    def read(self, motors):
        s = self.state
        q = np.array([s.motor_state[m].q for m in motors])
        dq = np.array([s.motor_state[m].dq for m in motors])
        return (np.array(s.imu_state.gyroscope, float), np.array(s.imu_state.quaternion, float), q, dq)

    def button(self, idx):
        r = self.state.wireless_remote
        keys = r[2] | (r[3] << 8)          # unitree remote bit layout
        return (keys >> idx) & 1

    def send(self, motors, q, kp, kd):
        c = self.cmd
        c.mode_pr = 0
        c.mode_machine = self.state.mode_machine
        for i in range(len(c.motor_cmd)):
            c.motor_cmd[i].mode = 1
            c.motor_cmd[i].q = 0.0; c.motor_cmd[i].dq = 0.0
            c.motor_cmd[i].kp = 0.0; c.motor_cmd[i].kd = 8.0; c.motor_cmd[i].tau = 0.0
        for j, m in enumerate(motors):
            c.motor_cmd[m].q = float(q[j]); c.motor_cmd[m].kp = float(kp[j]); c.motor_cmd[m].kd = float(kd[j])
        c.crc = self.crc.Crc(c)
        self.pub.Write(c)

    def damping(self, seconds=2.0):
        if self.pub is None:
            return
        c = self.cmd
        for _ in range(int(seconds / 0.02)):
            for i in range(len(c.motor_cmd)):
                c.motor_cmd[i].mode = 1
                c.motor_cmd[i].q = 0.0; c.motor_cmd[i].dq = 0.0
                c.motor_cmd[i].kp = 0.0; c.motor_cmd[i].kd = 8.0; c.motor_cmd[i].tau = 0.0
            c.mode_machine = self.state.mode_machine
            c.crc = self.crc.Crc(c)
            self.pub.Write(c)
            time.sleep(0.02)
        print("[STOP] damping sent. Robot is soft. The hoist holds it.")


class Abort(Exception):
    pass


def check(gyro, quat, q, dq, a=None):
    g = gravity_from_quat(quat)
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, -g[2]))))
    if tilt > MAX_TILT_DEG:
        raise Abort(f"tilt {tilt:.0f} deg > {MAX_TILT_DEG}")
    if np.max(np.abs(dq)) > MAX_JOINT_SPEED:
        raise Abort(f"joint speed {np.max(np.abs(dq)):.1f} rad/s too high")
    if a is not None:
        if not np.all(np.isfinite(a)):
            raise Abort("policy output not finite")
        if np.max(np.abs(a)) > MAX_ABS_ACTION:
            raise Abort(f"policy action {np.max(np.abs(a)):.1f} too large")
    return tilt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["dry", "pose", "dance"])
    ap.add_argument("--package", required=True)
    ap.add_argument("--iface", required=True)
    ap.add_argument("--gain", type=float, default=0.5, help="fraction of policy kp/kd (0.2-1.0)")
    ap.add_argument("--seconds", type=float, default=3.0, help="dance length for stage 'dance'")
    a = ap.parse_args()
    if not 0.1 <= a.gain <= 1.0:
        sys.exit("--gain must be between 0.1 and 1.0")
    if a.stage == "dance" and a.gain != 1.0:
        sys.exit("dance needs --gain 1.0 (the policy falls in simulation at lower gains).")

    P = Policy(Path(a.package).expanduser())
    print(f"[OK] policy verified. stage={a.stage} gain={a.gain}")
    R = Robot(a.iface, allow_commands=(a.stage != "dry"))
    R.wait()
    print(f"[OK] robot data received. mode_machine={R.state.mode_machine}")
    dt = 1.0 / P.hz

    # ---------------- DRY: read only ----------------
    if a.stage == "dry":
        print("[DRY] read-only: NO commands are sent. Ctrl+C to quit.")
        P.reset(); last = 0
        try:
            while True:
                t0 = time.perf_counter()
                gyro, quat, q, dq = R.read(P.motors)
                act, tgt, t = P.step(gyro, quat, q, dq)
                if time.time() - last > 0.5:
                    last = time.time()
                    g = gravity_from_quat(quat)
                    tilt = math.degrees(math.acos(max(-1, min(1, -g[2]))))
                    worst = int(np.argmax(np.abs(tgt - q)))
                    print(f"t={t:5.1f}s tilt={tilt:4.1f}deg |act|max={np.abs(act).max():4.2f} "
                          f"largest jump: {P.names[worst]} {q[worst]:+.2f}->{tgt[worst]:+.2f} rad")
                if P.tick >= int(P.T * P.hz):
                    P.reset()
                time.sleep(max(0.0, dt - (time.perf_counter() - t0)))
        except KeyboardInterrupt:
            print("\n[DRY] done. Nothing was sent to the robot.")
        return

    # ---------------- POSE / DANCE: commands ----------------
    where = "HANGING (feet off the floor)" if a.stage == "pose" else "FEET FLAT ON THE FLOOR, hoist attached"
    print(f"\n!!! This stage SENDS MOTOR COMMANDS. Robot: {where}, DEBUG mode (L2+R2),")
    print("!!! staff on the hoist, everyone 1.5 m away, SELECT / Ctrl+C ready.")
    if input("Type GO and press Enter to continue: ").strip() != "GO":
        sys.exit("Not started.")

    kp, kd = P.kp * a.gain, P.kd * a.gain
    try:
        # ramp to default pose
        gyro, quat, q0, dq = R.read(P.motors)
        n = int(RAMP_S / 0.02)
        print(f"[RAMP] moving to default pose over {RAMP_S:.0f} s")
        for i in range(n):
            if R.button(SELECT):
                raise Abort("SELECT pressed")
            gyro, quat, q, dq = R.read(P.motors)
            check(gyro, quat, q, dq)
            s = (i + 1) / n
            R.send(P.motors, (1 - s) * q0 + s * P.default, kp * min(1, 2 * s), kd)
            time.sleep(0.02)
        print("[HOLD] at default pose.")

        if a.stage == "pose":
            print("[HOLD] holding. Press SELECT or Ctrl+C to stop.")
            while True:
                if R.button(SELECT):
                    raise Abort("SELECT pressed")
                gyro, quat, q, dq = R.read(P.motors)
                check(gyro, quat, q, dq)
                R.send(P.motors, P.default, kp, kd)
                time.sleep(0.02)

        print(f"[READY] press START on the remote to dance for {a.seconds:.1f} s (SELECT = stop)")
        while not R.button(START):
            if R.button(SELECT):
                raise Abort("SELECT pressed")
            R.send(P.motors, P.default, kp, kd)
            time.sleep(0.02)

        P.reset()
        late = 0
        n = int(a.seconds * P.hz)
        print("[DANCE] running")
        nxt = time.perf_counter()
        for k in range(n):
            if R.button(SELECT):
                raise Abort("SELECT pressed")
            gyro, quat, q, dq = R.read(P.motors)
            act, tgt, t = P.step(gyro, quat, q, dq)
            check(gyro, quat, q, dq, act)
            R.send(P.motors, tgt, kp, kd)
            nxt += dt
            slack = nxt - time.perf_counter()
            if slack < -dt:
                late += 1
                if late > 5:
                    raise Abort("control loop running late (laptop too slow / busy)")
            time.sleep(max(0.0, slack))
        print(f"[DANCE] finished {a.seconds:.1f} s. Holding default pose 2 s.")
        for _ in range(100):
            R.send(P.motors, P.default, kp, kd)
            time.sleep(0.02)
        raise Abort("finished")
    except Abort as e:
        print(f"\n[STOP] {e}")
        R.damping()
    except KeyboardInterrupt:
        print("\n[STOP] Ctrl+C")
        R.damping()
    except Exception as e:
        print(f"\n[STOP] error: {e}")
        R.damping()
        raise


if __name__ == "__main__":
    main()
