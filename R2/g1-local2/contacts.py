"""MuJoCo floor contacts for the Temple stress test, independent of tilt and lift."""
from copy import copy

import mujoco as mj
import numpy as np


class FloorContacts:
    def __init__(self, model):
        self.floor = model.geom("floor").id
        self.names = {}
        for i in range(model.ngeom):
            if not model.geom_contype[i]:
                continue
            mesh = model.geom_dataid[i]
            if mesh >= 0:
                self.names[i] = model.mesh(mesh).name
        if list(self.names.values()).count("torso_link") != 1:
            raise ValueError("Expected one collidable torso mesh")
        self.model = model
        self.torso = next(i for i, name in self.names.items() if name == "torso_link")
        self.minimum = float("inf")
        self.first = {}
        self.samples = 0

    def observe(self, d, when):
        # Head, logo and waist are on the same body. Use the mesh, not body ID.
        self.samples += 1
        gap = mj.mj_geomDistance(self.model, d, self.floor, self.torso, 3., None)
        if not np.isfinite(gap):
            raise ValueError("Invalid torso clearance")
        self.minimum = min(self.minimum, gap)
        for contact in d.contact:
            a, b = contact.geom
            if self.floor != a and self.floor != b:
                continue
            other = b if a == self.floor else a
            name = self.names.get(other)
            if name and contact.dist <= 0 and contact.efc_address >= 0:
                self.first.setdefault(name, when)

    @property
    def hit(self):
        return "torso_link" in self.first

    def summary(self):
        if (self.minimum < -1e-6) != self.hit and abs(self.minimum) > 1e-6:
            raise ValueError("Signed torso distance disagrees with floor contact")
        return f"min torso clearance {100*self.minimum:.2f} cm, " + ", ".join(f"{key}={self.first[key]:.4f}s" if key in self.first else f"{key}=none"
                         for key in ("torso_link", "head_link", "pelvis_contour_link",
                                     "waist_support_link", "logo_link"))


def snapshot(model, data, contacts):
    # mj_step's contact list corresponds to the state before integration.
    # Recompute the final sample on a copy, leaving the live trajectory untouched.
    end = copy(data)
    mj.mj_forward(model, end)
    contacts.observe(end, end.time)
    return end


def unsupported_damping(model, end):
    """Counterfactual only, with no pelvis support. Do not resume the dance."""
    c = FloorContacts(model)
    start = end.time
    for _ in range(round(2.0 / model.opt.timestep)):
        t = end.time - start
        end.ctrl[:] = np.clip(-8 * end.qvel[6:], *model.jnt_actfrcrange[1:].T)
        mj.mj_step(model, end)
        c.observe(end, t)
    if not np.isfinite(end.qpos).all() or abs(end.time-start-2.) > 1e-7:
        raise ValueError("Invalid simulated stop")
    mj.mj_forward(model, end)
    c.observe(end, end.time-start)
    return c


def self_test(model):
    probe = mj.MjData(model)
    c = FloorContacts(model)
    # Force a sole contact, then an unmistakable torso intersection on a test pose.
    mj.mj_forward(model, probe)
    feet = [i for i in range(model.ngeom) if model.geom_contype[i] and
            model.body(model.geom_bodyid[i]).name.endswith("_ankle_roll_link")]
    probe.qpos[2] -= min(probe.geom_xpos[i, 2]-model.geom_size[i, 0] for i in feet) + .001
    mj.mj_forward(model, probe)
    c.observe(probe, 0.)
    if c.hit or not any(c.floor in con.geom and any(i in feet for i in con.geom)
                        for con in probe.contact):
        raise ValueError("Sole contact control failed")
    probe.qpos[2] = -.15
    mj.mj_forward(model, probe)
    c.observe(probe, 1.)
    if c.first.get("torso_link") != 1.:
        raise ValueError("Torso contact control failed")
    print("PASS floor detector controls: sole excluded, torso detected")


def full_motion_probe(rig):
    """Offline counterfactual from START. Verify exact state parity at the original cutoff."""
    model = rig.model
    d, history = rig.start_state
    p = copy(rig.policy)
    p.reset()
    c = FloorContacts(model)
    gain = .98 if rig.case in ("combined", "gain") else 1.
    kp, kd = p.kp * gain, p.kd * gain
    matched = False
    for frame in range(rig.frames):
        _, target, _ = p.step(*history[0][1:])
        if rig.case in ("combined", "push") and frame == 214:
            d.qvel[1] -= .025
        mj.mj_forward(model, d)
        for _ in range(10):
            t = d.time - rig.start_time
            tau = kp * (target - d.qpos[7:]) - kd * d.qvel[6:]
            d.ctrl[:] = np.clip(tau, *model.jnt_actfrcrange[1:].T)
            mj.mj_step(model, d)
            c.observe(d, t)
            if d.time == rig.stop_state.time:
                np.testing.assert_array_equal(d.qpos, rig.stop_state.qpos)
                np.testing.assert_array_equal(d.qvel, rig.stop_state.qvel)
                matched = True
        history.append((None, d.qvel[3:6].copy(), d.qpos[3:7].copy(), d.qpos[7:].copy(), d.qvel[6:].copy()))
    mj.mj_forward(model, d)
    c.observe(d, d.time - rig.start_time)
    if (not matched or not np.isfinite(d.qpos).all() or
            abs(d.time-rig.start_time-rig.frames/p.hz) > 1e-7 or any(d.warning.number)):
        raise ValueError("Invalid counterfactual dance or state mismatch at cutoff")
    return c
