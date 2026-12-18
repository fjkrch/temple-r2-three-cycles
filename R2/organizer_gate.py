"""Offline sensor delay survival trials."""
import sys
from pathlib import Path
from collections import deque
import random
import numpy as np
root = Path(__file__).resolve().parent
sys.path[:0] = [str(root), str(root / "g1-local2")]
import organizer_policy
from street_policy import FRAMES
from virtual_g1 import VirtualG1, mj
from fullbody_control import control, transition

import organizer_loop as segment

def trial(p, seed, looping=False, intro=False):
    rng = random.Random(seed)
    p.reset()
    rig = VirtualG1(root / "organizer", p)
    m, d = rig.model, rig.data
    for _ in range(300):
        rig.send(p.motors, p.entry, p.kp, p.kd)
    rig.place_feet()
    history = deque([rig.get()[2:]] * 5, maxlen=5)
    for frame in range(-320, (segment.END + 2*segment.length(True)) if intro else (3*segment.LENGTH if looping else FRAMES)):
        lag = seed if seed < 5 else rng.randrange(5)
        obs = history[-1-lag]
        if frame < 0:
            _, target = control(p, obs, 0, 1.)
            target = p.entry + transition(frame+320, 16)*(target-p.entry)
        else:
            if looping:
                _, target = segment.step(p, obs, frame, intro)
            else:
                if frame == 0:
                    p.reset()
                _, target, _ = p.step(*obs)
        for _ in range(10):
            tau = p.kp*(target-d.qpos[7:])-p.kd*d.qvel[6:]
            d.ctrl[:] = np.clip(tau, *m.jnt_actfrcrange[1:].T)
            mj.mj_step(m, d)
            sample = rig.get()
            if not np.isfinite(d.qpos).all() or d.qpos[2] < .42 or sample[1] > 50:
                print("FAIL at frame", frame)
                return 0
            history.append(sample[2:])
    print("PASS")
    return 1

if __name__ == "__main__":
    flags = {"--"+key: key for key in organizer_policy.HASHES}
    name = flags[sys.argv.pop(1)] if len(sys.argv)>1 and sys.argv[1] in flags else "organizer"
    if sys.argv[1:] not in ([], ["--loop"], ["--loop", "--intro"]):
        sys.exit("Unknown model or loop arguments")
    p = organizer_policy.load(name)
    print(name, organizer_policy.HASHES[name])
    intro = sys.argv[1:] == ["--loop", "--intro"]
    looping = intro or sys.argv[1:] == ["--loop"]
    if intro:
        print("0–30.5 s then 3–30.5 s twice, two joins")
    elif looping:
        print("3 x 29.5 seconds, two joins")
    count = 0
    for i in range(10):
        print(f"{2.5*i:g} ms" if i < 5 else f"jitter seed {i}", end=" ", flush=True)
        count += trial(p, i, looping, intro)
    print(f"{count}/10 survived, threshold 8/10")
    sys.exit(int(count < 8))
