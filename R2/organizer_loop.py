"""Repeated Organizer segment at 40 Hz, with continuous action history."""
import numpy as np
from fullbody_control import transition

START = 40
END = 1220
LENGTH = END - START
INTRO_END = 120
BLEND = 16

def length(intro):
    return END - (INTRO_END if intro else START)


def at_end(frame, intro=False):
    first_end = END if intro else LENGTH
    return frame + 1 >= first_end and (frame + 1 - first_end) % length(intro) == 0


def step(p, obs, frame, intro=False):
    if intro and frame < END:
        p.tick = frame
        action, target, _ = p.step(*obs)
        return action, target
    start = INTRO_END if intro else START
    offset = (frame - END if intro else frame) % length(intro)
    previous = p.prev
    p.tick = start + offset
    action, target, _ = p.step(*obs)
    if (intro or frame >= LENGTH) and offset < BLEND:
        p.prev = previous
        p.tick = END - 1
        outgoing, _, _ = p.step(*obs)
        weight = transition(offset, BLEND)
        action = (1-weight)*outgoing + weight*action
        p.prev = action
        p.tick = start + offset + 1
        target = np.clip(p.default + p.scale*action, *p.lim.T)
    return action, target
