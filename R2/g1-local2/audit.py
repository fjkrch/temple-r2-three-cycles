"""Compare the pinned Street math and packet layout in an isolated MuJoCo run."""
import hashlib
from copy import copy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_, unitree_hg_msg_dds__LowState_

import github_street as loop
import official_g1 as sdk
import reader
import street_policy as r2
import test_round2
from compare import Clock
from virtual_g1 import VirtualG1

REFERENCE = "f777dbcda137e2cd4c339966a723631a6ad15a8093a16cbacf476b868e8919ea"


class Sensors(sdk.State):
    """Use the reader's real CRC and state checks, with no DDS subscriber."""
    def __init__(self):
        self.crc = sdk.CRC()
        self.latest = None
        self.stop = False
        self.msg = unitree_hg_msg_dds__LowState_()
        self.msg.mode_machine = 4
        for slot in sdk.SLOTS:
            self.msg.motor_state[slot].vol = 48.

    def sample(self, raw, neutral):
        msg = self.msg
        msg.tick, _, gyro, quat, q, dq = raw
        msg.imu_state.gyroscope = gyro.tolist()
        msg.imu_state.quaternion = quat.tolist()
        for i, slot in enumerate(sdk.SLOTS):
            motor = msg.motor_state[slot]
            motor.q, motor.dq = float(q[i]), float(dq[i])
        msg.crc = self.crc.Crc(msg)
        self.receive(sdk.LowState_.deserialize(msg.serialize()))
        return self.get(neutral=neutral)


class PacketRig(VirtualG1):
    def __init__(self, assets, policy, reference):
        super().__init__(assets, policy)
        self.reference = reference
        self.sensors = Sensors()
        self.audit = reader.PacketAudit(policy)
        # Never instantiate the hardware class. Its unbound packet encoder writes
        # one serialized reference message to a local list for each comparison.
        self.messages = []
        self.encoder = SimpleNamespace(cmd=unitree_hg_msg_dds__LowCmd_(), crc=sdk.CRC(),
                                       state=self.sensors.msg, pub=SimpleNamespace(
                                           Write=lambda msg: self.messages.append(msg.serialize())))
        self.matched_steps = self.packets = 0

    def get(self, neutral=False):
        return self.sensors.sample(super().get(neutral), neutral)

    def begin_run(self, run, frames):
        super().begin_run(run, frames)
        self.shadow = copy(self.policy)
        self.reference.Policy.reset(self.shadow)

    def read(self, motors):
        obs = super().read(motors)
        if self.heights is not None:
            # Street's observation builder and action transform, with Temple's
            # model, phase period and independent history from the last START.
            self.expected = self.reference.Policy.step(self.shadow, *obs)
        return obs

    def send(self, motors, target, kp, kd):
        if self.heights is not None:
            action, expected, _ = self.expected
            loop.require(np.array_equal(action, self.policy.prev) and np.array_equal(target, expected)
                         and self.shadow.tick == self.policy.tick, "Street and Temple step differed")
            self.matched_steps += 1
        audit = self.audit
        if not self.grounded:
            ramp = copy(self.policy)
            ramp.kp = ramp.kp * min(1., 2 * ((self.ramp_steps + 1) / 300))
            audit = reader.PacketAudit(ramp)
        decoded = audit.verify(target)
        self.reference.Robot.send(self.encoder, motors, target, kp, kd)
        loop.require(self.messages == [decoded.serialize()], f"Packet mismatch at {self.packets}")
        self.messages.clear()
        self.packets += 1
        joints = [decoded.motor_cmd[i] for i in sdk.SLOTS]
        # Feed the decoded float32 values, including the gains, to physics.
        values = np.array([(m.q, m.kp, m.kd) for m in joints])
        super().send(motors, *values.T)


def audit(p, run, assets):
    path = Path(__file__).with_name("r1_reference.py")
    loop.require(hashlib.sha256(path.read_bytes()).hexdigest() == REFERENCE, "R1 reference changed")
    import r1_reference as ref
    loop.require(ref.MOTOR_OF == r2.MOTOR_OF and tuple(p.motors) == sdk.SLOTS, "Slot mismatch")
    loop.require(r2.PACKAGE.samefile(assets), "Reader and simulation packages differ")
    print("PASS shared interface, R1 source hash, R2 asset path and 23 motor slots")
    tests = unittest.defaultTestLoader.loadTestsFromModule(test_round2)
    if not unittest.TextTestRunner(verbosity=2).run(tests).wasSuccessful():
        raise SystemExit(1)
    rig = PacketRig(assets, p, ref)

    def key(*choices):
        if "START" in choices and rig.ground_steps >= 8 * r2.HZ:
            return "DAMP" if len(rig.completed) == 2 else "START"

    with patch.object(loop, "time", Clock()), patch.object(loop.termios, "tcflush"), \
            patch.object(loop, "keyboard_command", key):
        run("dance", p, rig, interactive=False)
    loop.require(rig.stop and rig.matched_steps == 2 * r2.FRAMES and len(rig.completed) == 2
                 and len(rig.lift_checks) == 2 and rig.packets == rig.ramp_steps + rig.ground_steps,
                 "Incomplete packet rehearsal")
    print(f"PASS {rig.matched_steps} dance steps matched Street math using Temple timing and weights.")
    print(f"PASS {rig.packets} byte-identical R1/R2 command packets across ramp, holds, dances and returns.")
    print("Virtual clock, simulated sensors and supported damping only. No DDS or physical handoff.")
