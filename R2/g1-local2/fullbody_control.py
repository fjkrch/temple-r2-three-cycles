"""Full 23-DoF Temple R2 standing and stop experiments. No DDS or robot IO."""
import numpy as np

from street_policy import FRAMES, HOLD_TICK


def control(policy, obs, tick, weight=0.):
    previous = policy.prev
    if weight < 1:
        policy.tick = min(tick, FRAMES - 1)
        action, _, _ = policy.step(*obs)
    if weight > 0:
        policy.prev = previous
        policy.tick = HOLD_TICK
        hold, _, _ = policy.step(*obs)
        action = hold if weight >= 1 else (1-weight)*action + weight*hold
    policy.prev = action
    target = np.clip(policy.default + policy.scale*action,*policy.lim.T)
    return action, target


def transition(i,n):
    w=min(1.,float(i+1)/n)
    return w*w*(3-2*w)
