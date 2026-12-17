"""Measure the Street loop under controlled MuJoCo sensor latency. No real inputs."""
from collections import deque
from copy import copy
import contextlib
from io import StringIO
from unittest.mock import patch

import mujoco as mj
import numpy as np
import onnx
import onnxruntime as ort

import contacts
import github_street as loop
import street_policy as policy
from virtual_g1 import VirtualG1


class DelayedG1(VirtualG1):
    def __init__(self, assets, p, delay, combined):
        super().__init__(assets, p)
        self.history = deque(maxlen=delay + 1)
        self.delay = delay
        self.case = combined
        self.perturbed = False
        self.floor = contacts.FloorContacts(self.model)
        self.stop_state = None
        self.start_time = None
        if combined in ("combined", "friction"):
            m = self.model
            m.geom_friction[m.geom("floor").id, 0] = .4
            m.geom_friction[self.soles.ravel(), 0] = .4
        if combined in ("combined", "mass"):
            m = self.model
            m.body_mass[1:] *= 1.02
            m.body_inertia[1:] *= 1.02
            mj.mj_setConst(m, mj.MjData(m))

    def begin_run(self, run, frames):
        super().begin_run(run, frames)
        self.start_time = self.data.time
        self.start_state = copy(self.data), self.history.copy()

    def physics_step(self):
        when = self.data.time
        super().physics_step()
        self.floor.observe(self.data, when)

    def damp(self):
        self.stop_state = contacts.snapshot(self.model, self.data, self.floor)
        super().damp()

    def place_feet(self):
        super().place_feet()
        self.history.extend([super().get()[1:]] * (self.delay + 1))

    def get(self, neutral=False):
        if not self.grounded:
            return super().get(neutral)
        # Delay the actual virtual IMU and joint data, including while returning.
        return (self.tick, *self.history[0])

    def send(self, motors, target, kp, kd):
        if self.grounded and self.case in ("combined", "gain"):
            kp, kd = .98 * kp, .98 * kd
        if self.case in ("combined", "push") and self.heights is not None and len(self.heights) == 214:
            self.data.qvel[1] -= .025
            self.perturbed = True
        super().send(motors, target, kp, kd)
        if self.grounded:
            self.history.append(super().get()[1:])


class Clock:
    seconds = 0.
    def monotonic(self):
        return self.seconds
    def sleep(self, dt):
        self.seconds += dt
        if self.seconds > 58:
            raise policy.Abort("No steady return within the test window")


class LiftObserver:
    """Record actual model inputs. Only after the run, inspect the internal correction weight."""
    def __init__(self, assets):
        graph = onnx.load(assets / "policy.onnx", load_external_data=False)
        graph.graph.output.append(onnx.helper.make_tensor_value_info("prob", onnx.TensorProto.FLOAT, None))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        self.observer = ort.InferenceSession(graph.SerializeToString(), sess_options=opts,
                                             providers=["CPUExecutionProvider"])

    def record(self, rig, p):
        self.samples = []
        original = p.sess.run
        def infer(names, feed, *args, **kwargs):
            if rig.heights is not None and 200 <= p.tick < 360:
                self.samples.append((p.tick, feed["obs"].copy()))
            return original(names, feed, *args, **kwargs)
        return patch.object(p.sess, "run", infer)

    def report(self):
        if not self.samples:
            return
        trace = [(t, float(self.observer.run(["prob"], {"obs": obs})[0].item()))
                 for t, obs in self.samples]
        at_lift = [value for t, value in trace if 280 <= t < 360]
        if len(at_lift) == 80:
            count = sum(value >= .999 for value in at_lift)
            print(f"    ONNX correction weight from 7 to 9 s   mean {np.mean(at_lift):.4f}   "
                  f"full (>= 0.999) on {count}/80 frames")


def stress(assets, p, run):
    observer = LiftObserver(assets)
    passed = hits = full = cuts = after = probe_hits = 0
    for label in ("nominal", "combined", "friction", "mass", "gain", "push"):
        for delay in ((0, 1, 2) if label in ("nominal", "combined") else (0,)):
            rig = DelayedG1(assets, p, delay, label)
            if label == "nominal" and delay == 0:
                contacts.self_test(rig.model)
            print(f"{label:9s} sensor delay {25 * delay:2d} ms", end="  ", flush=True)
            def key(*options):
                if "START" in options and rig.ground_steps >= 320:
                    return "DAMP" if rig.completed else "START"
            clock = Clock()
            try:
                with observer.record(rig, p), patch.object(loop, "time", clock), patch.object(loop.termios, "tcflush"), \
                        patch.object(loop, "keyboard_command", key), contextlib.redirect_stdout(StringIO()) as output:
                    run("dance", p, rig, interactive=False)
                loop.require("Steady readings after dance" in output.getvalue() and len(rig.completed) == 1,
                             "No confirmed simulated return")
                loop.require(label not in ("combined", "push") or rig.perturbed, "Missing perturbation")
                loop.require(not rig.floor.hit, "Torso contact with floor")
                print(f"PASS  right foot {rig.completed[0][320,1]:.2f} cm  peak tilt {rig.peak_tilt:.2f} deg")
                passed += 1
            except policy.Abort as err:
                phase = "return" if rig.completed else ("balance" if rig.heights is None else f"dance after {len(rig.heights)} samples")
                h = np.asarray(rig.completed[0] if rig.completed else (rig.heights or []))
                details = ""
                if len(h) >= 360:
                    details = (f"  right at 8s {h[320,1]:.2f} cm, right median {np.median(h[280:360,1]):.2f} cm,"
                               f" left max {h[280:360,0].max():.2f} cm")
                print(f"FAIL  {phase}  {err}{details}")
            end = rig.stop_state
            loop.require(end is not None and rig.floor.samples == round(end.time / rig.model.opt.timestep)+1,
                         "Missing physics contact samples")
            hits += int(rig.floor.hit)
            print(f"    Grounded simulation before damping ({rig.floor.samples} samples, "
                  f"t=0 at foot placement): {rig.floor.summary()}")
            if rig.completed:
                full += 1
            elif rig.heights is not None:
                cuts += 1
                print(f"    Early stop {end.time - rig.start_time:.4f}s after START. "
                      "Remaining dance unobserved.")
                probe = contacts.full_motion_probe(rig)
                probe_hits += int(probe.hit)
                print(f"    Separate 34s motion probe, exact state match at stop, t=0 at START: {probe.summary()}")
                branch = contacts.unsupported_damping(rig.model, copy(end))
                after += int(branch.hit)
                print(f"    Separate 2s unsupported damping simulation, t=0 at stop: {branch.summary()}")
            observer.report()
    print(f"Torso to floor before damping: {hits}/10 cases. Full dances: {full}/10. "
          f"Interrupted dances: {cuts}/10.")
    print(f"Separate 34s motion probes for interrupted cases: {probe_hits}/{cuts} torso contacts.")
    print(f"Separate unsupported damping after interruption: {after}/{cuts} torso contacts.")
    print(f"Passed {passed}/10 simulated conditions. These are sensitivity tests only.")
    return passed == 10
