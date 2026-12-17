"""Read-only status or 34 s of Temple R2 inference on the G1 sensor stream."""
import json
from pathlib import Path
import sys
import threading
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
from unitree_sdk2py.g1.loco.g1_loco_api import (
    ROBOT_API_ID_LOCO_GET_FSM_MODE, ROBOT_API_ID_LOCO_GET_BALANCE_MODE,
)
import official_g1 as sdk
import street_policy as r2


class PacketAudit:
    """Round-trip R1-style HG packets in memory. Never open a publisher."""
    def __init__(self, policy):
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        sdk.require(tuple(policy.motors) == sdk.SLOTS, "G1 joint order mismatch")
        self.policy = policy
        self.packet = unitree_hg_msg_dds__LowCmd_()
        self.packet.mode_machine = 4
        self.packet.mode_pr = 0
        self.crc = sdk.CRC()
        for motor in self.packet.motor_cmd:
            motor.mode = 1
            motor.kd = 8.
        for i, slot in enumerate(sdk.SLOTS):
            motor = self.packet.motor_cmd[slot]
            motor.kp = float(policy.kp[i])
            motor.kd = float(policy.kd[i])

    def verify(self, target):
        p, cmd = self.policy, self.packet
        sdk.require(target.shape == (23,) and np.all(target >= p.lim[:, 0])
                    and np.all(target <= p.lim[:, 1]), "Invalid motor target")
        for slot, q in zip(sdk.SLOTS, target):
            cmd.motor_cmd[slot].q = float(q)
        cmd.crc = self.crc.Crc(cmd)
        decoded = sdk.LowCmd_.deserialize(cmd.serialize())
        sdk.require(self.crc.Crc(decoded) == decoded.crc, "Command CRC mismatch")
        sdk.require(decoded.mode_machine == 4 and decoded.mode_pr == 0 and
                    all(m.mode == 1 and m.dq == m.tau == 0 and
                        (i in sdk.SLOTS or (m.q == m.kp == 0 and m.kd == 8))
                        for i, m in enumerate(decoded.motor_cmd)), "Unexpected command fields")
        values = np.array([(decoded.motor_cmd[i].q, decoded.motor_cmd[i].kp,
                            decoded.motor_cmd[i].kd) for i in sdk.SLOTS])
        expected = np.column_stack((target, p.kp, p.kd)).astype(np.float32)
        sdk.require(np.isfinite(values).all() and np.array_equal(values, expected),
                    "Command serialization mismatch")
        return decoded


def dry(state, policy, clock=time):
    audit = PacketAudit(policy)
    policy.reset()
    worst = 0.
    start = clock.monotonic()
    previous = None
    peak = 0.
    for i in range(r2.FRAMES):
        tick, tilt, gyro, quat, q, dq = state.get(neutral=True)
        sdk.require(previous is None or 0 < (tick-previous) % 2**32 < 2**31,
                    "Repeated or reversed sensor time")
        previous = tick
        action, target, _ = policy.step(gyro, quat, q, dq)
        r2.check(gyro, quat, q, dq, action)
        sdk.require(np.isfinite(target).all() and policy.tick == i + 1, "Invalid inference")
        peak = max(peak, float(np.max(np.abs(action))))
        audit.verify(target)
        if i % 200 == 0:
            print(f"[READ ONLY] {i/r2.HZ:4.1f} s, tilt {tilt:.2f} deg, peak action {peak:.3f}")
        remaining = start + (i+1)/r2.HZ - clock.monotonic()
        worst = max(worst, 1/r2.HZ - remaining)
        sdk.require(remaining > 0, f"Missed inference deadline at frame {i+1}")
        clock.sleep(max(0., remaining))
    print(f"Processed {policy.tick} frames in {clock.monotonic()-start:.2f} s. No motor output.")
    print(f"Verified {policy.tick} in-memory packets. Worst frame completion {1000*worst:.2f} ms from scheduled start.")
    print("Standing inputs cannot establish dance balance or foot clearance.")


def status(state):
    switcher = sdk.MotionSwitcherClient()
    switcher.SetTimeout(1.5)
    switcher.Init()
    def read_mode():
        code, mode = switcher.CheckMode()
        sdk.require(code == 0 and isinstance(mode, dict) and isinstance(mode.get("name"), str),
                    f"Unknown controller state, SDK code {code}")
        return mode["name"]
    name = read_mode()
    print("Unitree controller reported", repr(name) if name else "no name")
    if name:
        sdk.require(name == "ai", f"Unexpected controller {name!r}")
        loco = LocoClient()
        loco.SetTimeout(1.5)
        loco.Init()
        code, fsm = loco.GetFsmId()
        sdk.require(code == 0 and type(fsm) is int, "Unknown Unitree FSM")
        sdk.require(read_mode() == name, "Controller changed during observation")
        label = {0: "zero torque", 1: "damping", 4: "locked stand", 500: "locomotion"}
        print(f"FSM {fsm} ({label.get(fsm, 'unknown')}). Controller active. No release or mode change requested.")
        if fsm != 1:
            print("R1 release condition unmet. Supported damping required.")
            return
        sdk.settled(state)
        sdk.require(loco.GetFsmId() == (0, 1) and read_mode() == name,
                    "Damping or controller changed during observation")
        state.get(neutral=True)
        print("Damping and settled readings observed. Hoist support and crew readiness unverified.")
        return
    busy = threading.Event()
    sub = sdk.ChannelSubscriber("rt/lowcmd", sdk.LowCmd_)
    try:
        sub.Init(lambda _: busy.set(), 1)
        sdk.require(not busy.wait(1.), "Another low-level publisher was observed")
    finally:
        sub.Close()
    sdk.settled(state)
    sdk.require(read_mode() == name, "Controller changed during observation")
    state.get(neutral=True)
    print("No controller name or competing stream observed. Balance and ownership are unconfirmed.")


def preflight(state):
    """Read the venue's Temple requirements. Never request a mode change."""
    switcher = sdk.MotionSwitcherClient()
    switcher.SetTimeout(1.5)
    switcher.Init()

    def require_owner():
        code, mode = switcher.CheckMode()
        sdk.require(code == 0 and isinstance(mode, dict),
                    f"Cannot read controller owner (SDK code {code})")
        name = mode.get("name")
        sdk.require(name == "ai", f"Temple needs Unitree 'ai' ownership. Observed {name!r}. "
                    "Stationary balance and handoff are unverified.")

    require_owner()
    loco = LocoClient()
    loco.SetTimeout(1.5)
    loco.Init()

    def stationary():
        code, fsm = loco.GetFsmId()
        sdk.require(code == 0 and type(fsm) is int and fsm == 500,
                    f"Expected FSM 500, got {fsm!r} (SDK code {code})")
        for api, label in ((ROBOT_API_ID_LOCO_GET_FSM_MODE, "stationary mode"),
                           (ROBOT_API_ID_LOCO_GET_BALANCE_MODE, "balance mode")):
            code, data = loco._Call(api, "{}")
            sdk.require(code == 0, f"Cannot read {label} (SDK code {code})")
            value = json.loads(data).get("data")
            sdk.require(type(value) is int and value == 0, f"Expected {label} 0, got {value!r}")

    stationary()
    busy = threading.Event()
    sub = sdk.ChannelSubscriber("rt/user_lowcmd", sdk.LowCmd_)
    try:
        sub.Init(lambda _: busy.set(), 1)
        sdk.require(not busy.wait(1.), "Competing user command stream")
        sdk.settled(state, straight=True)
        require_owner()
        stationary()
        state.get(neutral=True)
        sdk.require(not busy.is_set(), "Competing user command stream")
    finally:
        sub.Close()
    print("Read-only observation: ai, FSM 500, stationary and balance modes 0, steady sensors.")
    print("No transfer attempted. Physical takeover, handback and crew support remain unverified.")


def main(mode):
    sdk.require(mode in ("check", "preflight", "dry"), "Only read-only modes are supported")
    policy = r2.Policy(r2.PACKAGE)
    sdk.require(tuple(policy.motors) == sdk.SLOTS, "G1 joint order mismatch")
    sdk.ChannelFactoryInitialize(0, "eno1")
    state = sdk.State()
    try:
        deadline = time.monotonic() + 5
        while state.latest is None and time.monotonic() < deadline:
            time.sleep(.01)
        _, tilt, *_ = state.get(neutral=True)
        print(f"Received CRC-checked sensors. Tilt {tilt:.2f} deg.")
        if mode == "check":
            status(state)
        elif mode == "preflight":
            preflight(state)
        else:
            dry(state, policy)
    finally:
        state.sub.Close()


if __name__ == "__main__":
    try:
        if len(sys.argv) != 2:
            raise SystemExit("Use github3302 check, preflight or dry")
        main(sys.argv[1])
    except (Exception, KeyboardInterrupt) as exc:
        sys.exit("Read-only session stopped. " + (str(exc) or "Cancelled"))
