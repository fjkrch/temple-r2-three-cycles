"""Local MuJoCo G1. Only the grounded portion uses rigid-body dynamics."""
import json
import math
import numpy as np
import mujoco as mj

import street_policy as policy
from github_street import require


class VirtualG1:
    def __init__(self, assets, p):
        config = json.loads((assets / "interface.json").read_bytes())
        self.policy = p
        self.model = m = mj.MjModel.from_xml_path(str(assets / "robot/g1_23dof.xml"))
        require(p.names == [m.joint(i+1).name for i in range(23)]
                == [m.actuator(i).name for i in range(23)], "Unexpected 23-joint order")
        require(config["physics_hz"] == 400 and p.hz == 40, "Clock mismatch")
        m.opt.timestep = 1 / config["physics_hz"]
        m.dof_armature[6:] = config["joint_armature"]
        self.soles = np.array([[j for j in range(m.ngeom) if m.geom_contype[j]
                                and m.geom_bodyid[j] == m.body(side + "_ankle_roll_link").id]
                               for side in ("left", "right")])
        require(self.soles.shape == (2, 4), "Unexpected sole geometry")
        self.data = mj.MjData(m)
        self.data.qpos[3:7] = (1., 0., 0., 0.)
        self.data.qpos[7:] = 0.
        self.grounded = self.stop = False
        self.tick = self.ramp_steps = self.ground_steps = 0
        self.heights = None
        self.completed = []
        self.lift_checks = []
        self.max_speed = self.peak_tilt = 0.

    def feet_cm(self):
        return 100. * (self.data.geom_xpos[self.soles, 2]
                       - self.model.geom_size[self.soles, 0]).min(axis=1)

    def place_feet(self):
        require(self.ramp_steps == 300 and not self.grounded, "Incomplete ramp")
        require(np.allclose(self.data.qpos[7:], self.policy.entry, atol=1e-6), "Wrong entry pose")
        mj.mj_forward(self.model, self.data)
        self.data.qpos[2] -= self.feet_cm().min() / 100.
        mj.mj_forward(self.model, self.data)
        require(np.max(abs(self.feet_cm())) < .05, "Simulated foot contact mismatch")
        self.grounded = True

    def get(self, neutral=False):
        self.tick += 1
        d = self.data
        tilt = math.degrees(math.acos(np.clip(1-2*np.sum(d.qpos[4:6]**2), -1, 1)))
        return (self.tick, tilt, d.qvel[3:6].copy(), d.qpos[3:7].copy(),
                d.qpos[7:].copy(), d.qvel[6:].copy())

    def button(self, index):
        return self.stop

    def read(self, motors):
        require(motors == self.policy.motors, "Joint order mismatch")
        obs = self.get()[2:]
        policy.check(*obs)
        return obs

    def begin_run(self, run, frames):
        require(self.grounded and self.heights is None, "Expected standing feedback")
        require(self.policy.tick == 0 and not np.any(self.policy.prev), "Dance history did not reset")
        self.run, self.frames = run, frames
        self.heights = []

    def finish_run(self):
        require(len(self.heights) == self.frames == self.policy.tick, "Unexpected reference length")
        h = np.array(self.heights)
        self.heights = None
        if self.frames == 1360:
            median = np.median(h[280:360, 1])
            print(f"[SIM] Right foot at 8 s {h[320,1]:.2f} cm, median across 7–9 s {median:.2f} cm.")
            # This is an offline metric. Measure the actual return even if lift was low.
            self.lift_checks.append(min(h[320,1], median) >= 18. and h[280:360,0].max() < 1.)
            if not self.lift_checks[-1]:
                print("[SIM] Lift check failed. Measuring the return separately.")
        self.completed.append(h)

    def send(self, motors, target, kp, kd):
        require(motors == self.policy.motors and target.shape == (23,)
                and np.isfinite([target, kp, kd]).all(), "Invalid virtual target")
        d, m = self.data, self.model
        if not self.grounded:
            # As in the Street rehearsal, assume perfect tracking while suspended.
            self.ramp_steps += 1
            d.qpos[7:] = target
            return
        if self.heights is not None:
            mj.mj_forward(m, d)
            self.heights.append(self.feet_cm())
        for _ in range(10):
            tau = kp * (target - d.qpos[7:]) - kd * d.qvel[6:]
            d.ctrl[:] = np.clip(tau, *m.jnt_actfrcrange[1:].T)
            self.physics_step()
            speed = np.max(np.abs(d.qvel[6:]))
            upright = 1 - 2 * np.sum(d.qpos[4:6]**2)
            require(np.isfinite(d.qpos).all() and np.isfinite(speed), "Nonfinite virtual state")
            if speed >= 25:
                joint = self.policy.names[int(np.argmax(abs(d.qvel[6:])))]
                raise policy.Abort(f"{joint} reached {speed:.2f} rad/s (limit 25)")
            if d.qpos[2] < .42 or upright < math.cos(math.radians(50)):
                tilt = math.degrees(math.acos(np.clip(upright, -1, 1)))
                raise policy.Abort(f"Simulated fall threshold, pelvis {d.qpos[2]:.3f} m, tilt {tilt:.2f} deg")
            self.max_speed = max(self.max_speed, speed)
        self.ground_steps += 1
        self.peak_tilt = max(self.peak_tilt, math.degrees(math.acos(np.clip(upright, -1, 1))))

    def physics_step(self):
        mj.mj_step(self.model, self.data)

    def damp(self):
        # Model the supported *joint* response only. No free fall or cable dynamics.
        d, m = self.data, self.model
        self.stop = True
        root = d.qpos[:7].copy()
        root[2] = 1.3
        for _ in range(800):
            d.qpos[:7] = root
            d.qvel[:6] = 0.
            d.ctrl[:] = np.clip(-8 * d.qvel[6:], *m.jnt_actfrcrange[1:].T)
            mj.mj_step(m, d)
        print("[SIM] Damping complete with virtual pelvis support. No robot connection.")
