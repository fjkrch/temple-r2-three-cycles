"""Experimental live Temple R2. Use only with a staffed fall-arrest hoist."""
from pathlib import Path
from collections import deque
from itertools import count
import signal
import sys
import termios
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "sdk"), str(ROOT / "R2"), str(ROOT / "R2/g1-local2"),
                str(ROOT / "R1/g1-hackathon-deploy/scripts")]
import street_policy as policy
import github_street as loop
import organizer_loop as segment
import official_g1 as sdk
import street_hw_runner as transport
from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
from unitree_sdk2py.core.channel import ChannelPublisher
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_

require = sdk.require
TOPIC = "rt/lowcmd"
LowCmd_ = sdk.LowCmd_

def controller_name(switcher):
    code, mode = switcher.CheckMode()
    require(code == 0 and isinstance(mode, dict) and isinstance(mode.get("name"), str),
            f"Could not read Unitree controller ({code})")
    return mode["name"]


def confirm(text, word):
    check_terminal()
    termios.tcflush(sys.stdin, termios.TCIFLUSH)
    print(text)
    require(input(f"Type {word} to confirm, or Enter to cancel > ").strip() == word, "Cancelled")


def prepare_cli(switcher, sensors):
    """Only the operator can release the stock controller, once, from damping."""
    check_terminal()
    name = controller_name(switcher)
    if name == "":
        return
    require(name == "ai", f"Unexpected controller {name!r}")
    loco = LocoClient()
    loco.SetTimeout(1.5)
    loco.Init()

    def read_fsm():
        require(controller_name(switcher) == "ai", "Controller changed during handoff")
        code, fsm = loco.GetFsmId()
        require(code == 0 and type(fsm) is int, "Cannot verify Unitree FSM")
        return fsm

    def verify_damping(*, allow_zero=False):
        fsm = read_fsm()
        if fsm == 0 and allow_zero:
            sensors.get(neutral=True)
            confirm("Zero torque. DAMP changes motor state. Confirm full hoist support, "
                    "feet clear, trained operator ready and everyone 2 m clear.", "DAMP")
            sdk.settled(sensors)
            require(read_fsm() == 0, "FSM changed before damping")
            sensors.get(neutral=True)
            require(loco.SetFsmId(1) == 0, "Damping request failed")
            deadline = time.monotonic() + 6
            while time.monotonic() < deadline:
                time.sleep(.1)
                sensors.get(neutral=True)
                fsm = read_fsm()
                if fsm != 0:
                    break
        require(fsm == 1, f"Unitree FSM {fsm}. Release requires supported damping (FSM 1)")
        sensors.get(neutral=True)

    verify_damping(allow_zero=True)
    confirm("Unitree reports damping. RELEASE disables its motion controller. "
                "Only proceed with the hoist supporting the full weight, both feet clear, "
                "a trained remote operator ready and everyone 2 m clear. "
                "The G1 can go limp. Exiting will not restore balance.", "RELEASE")
    sdk.settled(sensors)
    verify_damping()
    print("Requesting release once. Keep the hoist supporting the G1.")
    result, _ = switcher.ReleaseMode()
    require(result == 0, f"Unitree release returned {result}. Actual mode unconfirmed")
    until = time.monotonic() + 5.
    while time.monotonic() < until:
        require(not sensors.stop, "Remote Select pressed")
        name = controller_name(switcher)
        if name == "":
            print("Unitree reports no active controller. Verify physical support before moving.")
            return
        require(name == "ai", f"Unexpected controller {name!r}")
        time.sleep(.2)
    raise RuntimeError("Release unconfirmed. No retry. No joint targets sent")


def check_controller(switcher):
    name = controller_name(switcher)
    require(name == "",
            f"Unitree controller {name!r} active. No low-level control. "
            "The hoist crew must prepare debug mode using GitHub guide 6")


def check_terminal():
    require(sys.stdin.isatty(), "Use an interactive terminal")
    flags = termios.tcgetattr(sys.stdin)[3]
    require(flags & termios.ICANON and flags & termios.ISIG,
            "Terminal must have line input and Ctrl+C enabled")


def check_idle(switcher, state):
    check_controller(switcher)
    busy = threading.Event()
    monitor = sdk.ChannelSubscriber(TOPIC, LowCmd_)
    try:
        monitor.Init(lambda _: busy.set(), 1)
        require(not busy.wait(1.), "Another rt/lowcmd stream is active")
    finally:
        monitor.Close()
    sdk.settled(state)
    check_controller(switcher)
    state.get(neutral=True)


class Hardware(transport.Robot):
    """Reuse the R1 HG packet encoder with the R2 sensor stream and policy."""
    def __init__(self, sensors, stopping):
        self.sensors = sensors
        self.stopping = stopping
        self.state = sensors.latest[0]
        self.crc = sensors.crc
        self.cmd = unitree_hg_msg_dds__LowCmd_()
        self.channel = ChannelPublisher(TOPIC, LowCmd_)
        self.pub = self
        self.last_send = None
        self.soft = False
        self.failed = False
        self.samples = []

    def save_log(self, digest):
        if not self.samples:
            return
        path = ROOT / "R2/logs" / f"dance-{time.time_ns()}.npz"
        fields = ("run", "frame", "read_time_s", "sent_time_s", "gyro", "quat",
                  "q", "dq", "action", "target")
        columns = dict(zip(fields, zip(*self.samples)))
        np.savez(path, model_sha256=digest, **columns)
        print(f"Dance telemetry saved to {path}")

    def Write(self, msg):
        try:
            if self.channel.Write(msg) is not True:
                raise RuntimeError("DDS write failed")
        except Exception:
            self.failed = True
            if not self.soft:
                raise

    def button(self, index):
        require(index == policy.SELECT, "Unexpected button")
        return self.stopping.is_set() or self.sensors.stop

    def read(self, motors):
        require(tuple(motors) == sdk.SLOTS, "Unexpected joint order")
        require(not self.button(policy.SELECT), "Stop requested")
        obs = self.sensors.get()[2:]
        policy.check(*obs)
        return obs

    def send(self, motors, q, kp, kd):
        self.read(motors)
        require(np.isfinite([q, kp, kd]).all(), "Invalid command")
        now = time.monotonic()
        require(self.last_send is None or now - self.last_send < .075, "Command stream interrupted")
        self.last_send = now
        super().send(motors, q, kp, kd)

    def shutdown(self):
        if self.last_send is None:
            return
        self.soft = True
        print("Damping requested. Maintain full hoist support.")
        # Keep attempting delivery for two seconds even after a failed write.
        for _ in range(100):
            for joint in self.cmd.motor_cmd:
                joint.mode = 1
                joint.q = joint.dq = joint.kp = joint.tau = 0.
                joint.kd = 8.
            self.cmd.mode_pr = 0
            self.cmd.mode_machine = self.state.mode_machine
            self.cmd.crc = self.crc.Crc(self.cmd)
            self.Write(self.cmd)
            time.sleep(.02)
        require(not self.failed, "DDS failure. Damping delivery unconfirmed")

    def begin_run(self, run, frames):
        require(frames == policy.FRAMES, "Unexpected dance length")

    def finish_run(self):
        pass


def perform(p, sensors, robot, stopping, looping=False, intro=False):
    loop.ramp(p, robot, 1.)
    termios.tcflush(sys.stdin, termios.TCIFLUSH)
    print("Keep fall arrest attached. Lower feet flat onto level ground. Type BALANCE when ready.")
    while True:
        robot.send(p.motors, p.entry, p.kp, p.kd)
        if loop.keyboard_command("BALANCE"):
            entry = sensors.get(neutral=True)
            if loop.quiet(entry):
                break
            print("Wait for steady posture and type BALANCE again.")
        time.sleep(.02)
    cli_dances(policy, p, sensors, robot, stopping, entry, policy.DURATION, looping, intro)


# R2 feedback and dance loop with live operator messages.
keyboard_command = loop.keyboard_command
quiet = loop.quiet
control = loop.control
transition = loop.transition


def standing_feedback(repo, policy, sensors, robot, stopping, *, entry=None, completed=None):
    """Keep publishing feedback until a fresh permitted terminal command."""
    returning = completed is not None
    require(returning != (entry is not None), "Invalid standing phase")
    elbows = [16, 21]
    if returning:
        # Preserve action history. Ignore any lines queued during the dance.
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
        print("[RETURN] Blending into ONNX standing feedback. Keep fall arrest attached.")
        print("Support full weight before typing DAMP.")
    else:
        policy.reset()
        initial = entry[4][elbows].copy()
        print("[BALANCE] Temple ONNX standing feedback active. Keep fall arrest attached.")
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
            print(f"[BALANCE] Waiting for {reason}. Ctrl+C requests damping.")
        if not ready and calm >= 40:
            # Flush even partial input from the previous dance or recovery.
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
            ready = True
            if returning:
                print("[BALANCE] Steady readings after dance. ONNX hold active. Keep the terminal open.")
                print("Real motors remain active at 40 Hz.")
                print("[READY] START repeats the same dance from frame zero. DAMP ends the hold.")
                print("Support full weight before DAMP.")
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


def cli_dances(repo, policy, sensors, robot, stopping, entry, seconds, looping=False, intro=False):
    """One ramp, then operator-triggered runs of the same GitHub policy."""
    period = 1. / policy.hz
    total = round(seconds * policy.hz)
    command = standing_feedback(repo, policy, sensors, robot, stopping, entry=entry)
    runs = 0
    while command == "START":
        runs += 1
        if not looping:
            policy.reset()
        robot.begin_run(runs, total)
        if looping:
            if intro:
                print("[DANCE] Three cycles. First starts at 0 s, next two at 3 s.")
            print(f"[DANCE] Repeating {segment.length(intro)/policy.hz:.1f} s. Type FINISH to return to hold at the next join.")
        else:
            print(f"[DANCE] running {seconds:.1f} s, run {runs}")
        deadline = time.monotonic()
        late = 0
        finish = False
        frames = range(segment.END + 2 * segment.length(True)) if intro else (count() if looping else range(total))
        for frame in frames:
            if robot.button(repo.SELECT):
                raise repo.Abort("SELECT pressed")
            obs = robot.read(policy.motors)
            read_time = time.monotonic()
            if looping:
                if not finish and keyboard_command("FINISH"):
                    finish = True
                    print("Returning to hold at the end of this loop.")
                action, target = segment.step(policy, obs, frame, intro)
            else:
                action, target, _ = policy.step(*obs)
                require(policy.tick == frame+1, "Unexpected dance frame")
            repo.check(*obs, action)
            robot.send(policy.motors, target, policy.kp, policy.kd)
            robot.samples.append((runs, frame, read_time, time.monotonic(),
                                  *obs, action, target))
            deadline += period
            slack = deadline - time.monotonic()
            if slack < -period:
                late += 1
                if late > 5:
                    raise repo.Abort("Control loop running late")
            time.sleep(max(0., slack))
            if finish and segment.at_end(frame, intro):
                break
        robot.finish_run()
        print(f"[DANCE] finished {(frame+1)*period:.1f} s, run {runs}")
        command = standing_feedback(repo, policy, sensors, robot, stopping, completed=segment.END if looping else total)
    require(command == "DAMP" and runs > 0, "Unexpected terminal command")


def main():
    import organizer_policy
    args = sys.argv[1:]
    models = {"--"+name: name for name in organizer_policy.HASHES}
    model = models.get(args[2]) if len(args) >= 3 else None
    intro = bool(model and args[3:] == ["--loop", "--intro"])
    looping = intro or args[2:] == ["--organizer", "--loop"]
    require(args[:2] == ["dance", "--cli"] and
            (len(args) == 2 or args[2:] == ["--organizer"] or looping),
            "Use ./temple-real dance --cli --MODEL --loop --intro")
    check_terminal()
    if model:
        p = organizer_policy.load(model)
        digest = organizer_policy.HASHES[model]
        print("Selected R2 policy", model, digest)
    else:
        p = policy.Policy(policy.PACKAGE)
        digest = policy.POLICY_SHA256
        print("Temple R2", digest)
    (ROOT / "R2/logs").mkdir(exist_ok=True)
    require(tuple(p.motors) == sdk.SLOTS and p.T == 34 and p.hz == 40, "Unexpected R2 interface")
    stopping = threading.Event()
    sdk.ChannelFactoryInitialize(0, "eno1")
    sensors = sdk.State()
    try:
        switcher = sdk.MotionSwitcherClient()
        switcher.SetTimeout(1.5)
        switcher.Init()
        prepare_cli(switcher, sensors)
        check_idle(switcher, sensors)
        print("REAL Temple R2. No automatic controller release or restoration.")
        print("Trained crew only. Confirm debug mode, full hoist support, feet clear,")
        print("remote operator ready and everyone 2 m clear. Select or Ctrl+C requests")
        print("damping and can cause collapse. Maintain fall arrest throughout.")
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
        require(input("STAND moves 23 joints. Type STAND to proceed > ").strip() == "STAND", "Cancelled")
        check_idle(switcher, sensors)
        robot = Hardware(sensors, stopping)
        if looping:
            robot.samples = deque(maxlen=20*segment.length(intro))
            print("Three cycles then standing hold." if intro else "Continuous loop enabled.")
        for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
            signal.signal(sig, lambda *_: stopping.set())
        try:
            robot.channel.Init()
            time.sleep(.35)
            check_controller(switcher)
            sensors.get(neutral=True)
            perform(p, sensors, robot, stopping, looping, intro)
        finally:
            try:
                robot.shutdown()
            finally:
                try:
                    robot.channel.Close()
                finally:
                    try:
                        robot.save_log(digest)
                    except Exception as error:
                        print(f"Telemetry save failed: {error}", file=sys.stderr)
    finally:
        sensors.sub.Close()


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        sys.exit(f"Stopped. {exc}. Maintain hoist support and verify robot state.")
