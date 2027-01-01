"""The game's own private servers: on the title screen CODES opens the panel VIP SERVERS at the bottom left. GENERATE puts a
code into its white field ("- - -" before that). A click on that code and one out of it, and the choice LOBBY / TRADE of that
server comes. (Built after two pictures of 2026-12-31; what the field looks like with a code in it was not seen yet.) The panel
keeps to the corner of the window, so the button is looked for there by its colour, with the white field right above it."""
import cv2
import numpy as np

from .config import region_px
from .vision import _gold

WHERE = [0, .75, .25, .25]
TITLE_CODES = (.5, .785)
EMPTY = (.3, .3)                    # nothing to press there: a click closes the panel or at least leaves its field


def button(frame):
    """(x, y, width) of GENERATE in shares of the picture, or None when the panel is not open."""
    x0, y0, _, _ = region_px(frame.shape, WHERE)
    H, W = frame.shape[:2]
    mask = _gold(frame, WHERE)
    for line in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(line)
        if not .06 * W < w < .16 * W or not 4 < w / h < 6.2 or cv2.contourArea(line) < .85 * w * h:
            continue
        found = (x0 + x + w / 2) / W, (y0 + y + h / 2) / H, w / W
        if _field(frame, found) is not None:
            return found
    return None


def _field(frame, found):
    """The middle of the white field above the button in grey, or None when there is no such field."""
    H, W = frame.shape[:2]
    x, y, w = found[0] * W, found[1] * H, found[2] * W
    x0, x1, y0, y1 = (round(v) for v in (x - .5 * w, x + .5 * w, y - .315 * w, y - .185 * w))
    if x0 < 0 or y0 < 0:
        return None
    part = frame[y0:y1, x0:x1].min(axis=2)
    ends = np.hstack([part[:, :part.shape[1] // 12], part[:, -(part.shape[1] // 12):]])     # nothing is written there
    return part if part.size and float((ends > 200).mean()) > .8 else None


def field(frame, found):
    """Where to click into the white field."""
    x, y, w = found
    return x, y - .25 * w * frame.shape[1] / frame.shape[0]


def code_there(frame, found):
    """Does a code stand in the field? Letters and digits are high, the dashes of the empty field are flat."""
    part = _field(frame, found)
    if part is None:
        return False
    ink = cv2.connectedComponentsWithStats((part < 140).astype(np.uint8))[2][1:]
    high = [c for c in ink if c[cv2.CC_STAT_HEIGHT] > .35 * part.shape[0] and c[cv2.CC_STAT_WIDTH] < .3 * part.shape[1]]
    return len(high) >= 2
