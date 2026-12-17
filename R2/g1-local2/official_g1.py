"""Read-only G1 telemetry checks for the local Round 2 launcher."""
import math
import struct
import time

import numpy as np
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_, LowCmd_
from unitree_sdk2py.utils.crc import CRC

SLOTS = (*range(13), *range(15, 20), *range(22, 27))


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


class State:
    def __init__(self):
        self.crc = CRC()
        self.latest = None
        self.stop = False
        self.sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub.Init(self.receive, 1)

    def receive(self, msg):
        if msg.wireless_remote[2] & 8:
            self.stop = True
        if msg.tick and (self.latest is None or msg.tick != self.latest[0].tick):
            self.latest = msg, time.monotonic()

    def get(self, neutral=False):
        require(not self.stop, "Remote Select was pressed")
        require(self.latest is not None, "No G1 lowstate received")
        s, arrival = self.latest
        require(0 <= time.monotonic() - arrival < 0.05, "Stale lowstate")
        require(s.mode_machine == 4 and s.mode_pr == 0, "Unexpected G1 model or joint mode")
        require(self.crc.Crc(s) == s.crc, "Invalid sensor CRC")
        motors = [s.motor_state[i] for i in SLOTS]
        require(all(m.motorstate == 0 and m.vol > 0 for m in motors), "Check motor status or power")
        q = np.array([m.q for m in motors])
        dq = np.array([m.dq for m in motors])
        gyro = np.array(s.imu_state.gyroscope)
        quat = np.array(s.imu_state.quaternion)
        require(np.isfinite(np.concatenate((q, dq, gyro, quat))).all(), "Invalid sensor reading")
        norm = np.linalg.norm(quat)
        require(abs(norm - 1) < 0.01, "Invalid orientation")
        quat /= norm
        tilt = math.degrees(math.acos(np.clip(1 - 2 * (quat[1]**2 + quat[2]**2), -1, 1)))
        if neutral:
            remote = s.wireless_remote
            axes = struct.unpack("<5f", bytes(remote[4:24]))
            require(not any(remote[2:4]) and all(abs(a) < 0.1 for a in axes),
                    "Release remote controls before changing state")
        return s.tick, tilt, gyro, quat, q, dq


def settled(state, *, straight=False):
    last = None
    for _ in range(15):
        tick, tilt, gyro, _, q, dq = state.get(neutral=True)
        require(last is None or 0 < (tick-last) % 2**32 < 2**31, "Sensor clock stalled")
        last = tick
        require(tilt < 12 and np.max(np.abs(gyro)) < 0.3 and np.max(np.abs(dq)) < 0.65,
                "G1 must be upright, supported and still")
        require(max(abs(q[3]), abs(q[9])) < (0.85 if straight else 1.5),
                "Unexpected knee angle for a supported stand")
        time.sleep(0.025)
