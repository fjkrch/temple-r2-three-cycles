"""Street runner policy and observation checks, configured for the Temple VM-I rehearsal."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent / "temple-17" / "Temple-R2"
ROUND = "R2"
HZ = 40
DURATION = 34.0
FRAMES = round(DURATION * HZ)
HOLD_TICK = 58
SECONDS = {"dance3": 3, "dance8": 8, "dance": DURATION}
INTERFACE_SHA256 = "a97b4fad549b1798b6e5519eb0cb3501fcd7dd9c59347a33cbe63ca7f0e7efde"
POLICY_SHA256 = "16afe6ab0f9003663bd7caa7cf9c6dca06064e70a8d65d11445fd8fb1234da5a"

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
MAX_ABS_ACTION = 10.0
MAX_TILT_DEG = 50.0           # pelvis tilt from upright
MAX_JOINT_SPEED = 25.0        # rad/s, measured
RAMP_S = 6.0


def gravity_from_quat(q):      # q = w,x,y,z ; returns gravity in pelvis frame
    w, x, y, z = q
    return np.array([2 * (-z * x + w * y), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)])


class Policy:
    def __init__(self, pkg):
        pol, itf = pkg / "policy.onnx", pkg / "interface.json"
        weights, metadata = pol.read_bytes(), itf.read_bytes()
        if hashlib.sha256(weights).hexdigest() != POLICY_SHA256:
            raise ValueError("Expected the December 17 Temple R2 VM-I ONNX export")
        if hashlib.sha256(metadata).hexdigest() != INTERFACE_SHA256:
            raise ValueError("Temple R2 interface mismatch")
        C = json.loads(metadata)
        self.names = C["joint_order"]
        if self.names != list(MOTOR_OF) or self.names != C["actuator_order"]:
            raise ValueError("Wrong joint layout")
        self.motors = [MOTOR_OF[n] for n in self.names]
        self.kp, self.kd = np.array(C["kp"]), np.array(C["kd"])
        self.default = np.array(C["default_joint_pos"])
        self.scale = np.array(C["output"]["scale"])
        self.lim = np.array(C["output"]["joint_limits"])
        self.cmd = np.array(C["command"], dtype=np.float64)
        self.hz = C["control_hz"]
        self.T = C["phase_period_s"][ROUND]
        # The ONNX observation offset stays unchanged. The ramp endpoint differs.
        self.entry = np.array(C["reset"]["joint_rad"], dtype=float)
        self.entry[[16, 21]] = self.default[[16, 21]]
        if not (self.hz == HZ and self.T == DURATION and self.entry.shape == (23,)
                and np.all(self.entry >= self.lim[:, 0]) and np.all(self.entry <= self.lim[:, 1])):
            raise ValueError("Invalid Temple timing or starting pose")
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(weights, sess_options=options, providers=["CPUExecutionProvider"])
        inputs, outputs = self.sess.get_inputs(), self.sess.get_outputs()
        for nodes, name, dim in ((inputs, "obs", 80), (outputs, "actions", 23)):
            if len(nodes) != 1 or nodes[0].name != name or nodes[0].shape != [1, dim] or nodes[0].type != "tensor(float)":
                raise ValueError(f"Unexpected Temple R2 tensor {name}")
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
