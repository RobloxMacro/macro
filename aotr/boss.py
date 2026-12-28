"""What a raid shows and a mission does not: the health bar of the boss, the red skull on him, and the chests at the end.
Places and colours are from the recording of 2026-12-27 15:38 (a Female Titan raid, 2558x1598)."""
import os

import cv2
import numpy as np

from . import capture

BAR = (835, 1744, 120, 142)         # the red bar at the top: left and right end, upper and lower edge (2560x1440)
EDGES = (114, 147)                  # the golden lines above and below it
SKY, FLOOR = 150, 1170              # between the bar of the boss and our own slots
SIZES = (.5, .56, .63, .71, .8, .9, 1.0, 1.12)      # the skull is drawn bigger the closer he is
LEAST = .62                         # how alike a skull has to be
MARKS = (24, 29, 35, 42, 50, 60, 72, 86, 103, 120)      # width of the white diamond above the boss
MARK_LEAST = .62
SIGNS = 1.35                        # all of this is for a display scaling of 150 % and a window 1600 lines high
_skull = None
_marks = None


def health(frame):
    """How much health the boss has left, 0..1, or None: his bar is not there (or a flash covers it)."""
    x0, x1, y0, y1 = BAR
    for y in EDGES:
        line = cv2.cvtColor(frame[y - 4:y + 5, x0 + 60:x1 - 60:3], cv2.COLOR_BGR2HSV)
        gold = cv2.inRange(line, (10, 60, 60), (36, 255, 255))
        if float((gold > 0).any(axis=0).mean()) < .6:
            return None
    bar = frame[y0:y1, x0:x1].astype(np.int16)
    red = np.median(bar[..., 2] - bar[..., 1], axis=0) >= 18
    # the edge that fits best: red left of it, grey right of it
    edge = int(np.argmax(np.concatenate([[0], np.cumsum(np.where(red, 1, -1))])))
    fits = (red[:edge].sum() + (~red[edge:]).sum()) / len(red)
    return edge / len(red) if fits > .85 else None


def signs():
    """How big the game draws the skull and the diamond here, compared to the pictures they were learned from. They grow with
    the display scaling of Windows and not with the window. At 100 % they are a quarter smaller, so the boss seemed to be far
    away when he was right there: the macro walked through him and in circles (2026-12-27 19:22)."""
    if not capture.SCALING[0]:
        return 1.0
    k = capture.SCALING[0] / 100 * capture.HIGH / capture.SCREEN[0] / SIGNS
    return k if abs(k - 1) > .06 else 1.0


def _as_learned(part, k):
    return part if k == 1 else cv2.resize(part, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA if k > 1 else cv2.INTER_LINEAR)


def _redness(part):
    b, g, r = cv2.split(part)
    return cv2.subtract(r, cv2.max(b, g))


def skull(frame, near=None):
    """(x, y, size) of the red skull that the game draws on the boss, in window fractions, or None. size = 1 when he is
    right in front of us, about .55 from far away. near = (x, y) where it was a moment ago: looked at first, which is faster."""
    global _skull
    if _skull is None:
        _skull = cv2.imread(os.path.join(os.path.dirname(os.path.abspath(__file__)), "skull.png"), cv2.IMREAD_GRAYSCALE)
    H, W = frame.shape[:2]
    k = signs()

    def look(x0, x1, y0, y1):
        if y1 <= y0 or x1 <= x0:
            return None
        found = _skull_in(_as_learned(frame[y0:y1, x0:x1], k))
        return found and ((x0 + k * found[0]) / W, (y0 + k * found[1]) / H, found[2])
    found = None
    if near:
        x, y = int(near[0] * W), int(near[1] * H)
        found = look(max(0, x - 260), x + 260, max(SKY, y - 220), min(FLOOR, y + 220))
    return found or look(0, W, SKY, FLOOR)


def _skull_in(part):
    """Roughly first, in a quarter of the size, then exactly around the places that look like it. On 540 pictures of a raid it
    finds the same as looking exactly everywhere, in a third of the time."""
    if min(part.shape[:2]) < 80:
        return None
    red = _redness(cv2.resize(part, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA))
    spots = []
    for i in range(0, len(SIZES), 2):
        mark = cv2.resize(_skull, None, fx=SIZES[i] / 4, fy=SIZES[i] / 4, interpolation=cv2.INTER_AREA)
        like = cv2.matchTemplate(red, mark, cv2.TM_CCOEFF_NORMED)
        for _ in range(5):
            _, fit, _, (x, y) = cv2.minMaxLoc(like)
            if fit < .3:
                break
            spots.append((fit, 4 * x + 2 * mark.shape[1], 4 * y + 2 * mark.shape[0], i))
            cv2.rectangle(like, (x - 6, y - 6), (x + 6, y + 6), 0, -1)
    best, looked = None, []
    for _, x, y, i in sorted(spots, reverse=True):
        if any(abs(x - a) < 16 and abs(y - b) < 16 for a, b in looked):
            continue
        if len(looked) == 10 or best and best[0] > .8:
            break
        looked.append((x, y))
        ax, ay = max(0, x - 44), max(0, y - 48)
        cut = part[ay:y + 48, ax:x + 44]
        here, pale = _redness(cut), cut.min(axis=2)
        for s in SIZES[max(0, i - 2):i + 3]:
            mark = cv2.resize(_skull, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            h, w = mark.shape
            if h > here.shape[0] or w > here.shape[1]:
                continue
            _, fit, _, (u, v) = cv2.minMaxLoc(cv2.matchTemplate(here, mark, cv2.TM_CCOEFF_NORMED))
            if fit < LEAST or best and fit <= best[0]:
                continue
            # the forehead is white: the red numbers and a red coat have nothing white there
            white = pale[v + int(.16 * h):v + int(.36 * h), u + int(.25 * w):u + int(.75 * w)]
            if white.size and float(np.median(white)) > 165:
                best = fit, ax + u + w / 2, ay + v + h / 2, s
    return best and best[1:]


def _mark(width):
    """The sign as the game draws it: a diamond with a hole and an arrow down below it, both flat white."""
    k, fine = width / 80, 8
    img = np.zeros((int(142 * k) * fine, int(96 * k) * fine), np.uint8)
    for points, colour in (([(48, 8), (88, 50), (48, 92), (8, 50)], 255), ([(48, 29), (68, 50), (48, 71), (28, 50)], 0),
                           ([(9, 96), (19, 86), (48, 115), (77, 86), (87, 96), (48, 134)], 255)):
        cv2.fillPoly(img, [(np.array(points) * k * fine).astype(np.int32)], colour)
    return cv2.resize(img, (int(96 * k), int(142 * k)), interpolation=cv2.INTER_AREA)


def marker(frame, far=True):
    """(x, y, width) of the white diamond that floats above the boss, in window fractions and pixels, or None. It is seen
    from further away than the skull, and when the skull is behind our own bars. far = False: only when he is near (a quarter of
    the time)."""
    global _marks
    if _marks is None:      # the big ones are looked for in a quarter of the size, which is faster
        _marks = [(w, 2 if w < 50 else 4, _mark(w / (2 if w < 50 else 4))) for w in MARKS]
    H, W = frame.shape[:2]
    top, bottom, k = SKY, 1000, signs()
    part = cv2.resize(frame[top:bottom], None, fx=.5 / k, fy=.5 / k, interpolation=cv2.INTER_AREA)
    pale = cv2.min(cv2.min(part[..., 0], part[..., 1]), part[..., 2])
    # only what is a bit brighter than right next to it, and all of that alike: in the fog the sign is hardly brighter
    thin = cv2.min(cv2.morphologyEx(pale, cv2.MORPH_TOPHAT, np.ones((13, 13), np.uint8)), 14)
    thin[:int(130 / k), int(1000 / k):] = 0       # OBJECTIVES
    views = {2: thin, 4: cv2.resize(thin, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)}
    best = None
    for width, by, mark in _marks if far else _marks[4:]:
        _, fit, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(views[by], mark, cv2.TM_CCOEFF_NORMED))
        if fit >= MARK_LEAST and (best is None or fit > best[0]):
            best = fit, (x + mark.shape[1] / 2) * by * k / W, (top + (y + .35 * mark.shape[0]) * by * k) / H, width
    return best and best[1:]


def chest_buttons(frame):
    """([(x, y)] of the OPEN buttons from left to right, (x, y) of FINISH) on the page with the chests after a raid, in
    window fractions, or None: it is not there. FINISH is always there, OPEN only as long as a chest can be opened."""
    H, W = frame.shape[:2]
    top = int(.5 * H)
    gold = cv2.inRange(cv2.cvtColor(frame[top:], cv2.COLOR_BGR2HSV), (12, 70, 130), (32, 255, 255))
    gold = cv2.morphologyEx(gold, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))      # the letters are dark
    opens, finish = [], None
    for x, y, w, h, area in cv2.connectedComponentsWithStats(gold)[2][1:]:
        if not (.05 < w / W < .16 and 3 < w / h < 9 and area > .8 * w * h):
            continue
        cx, cy = (x + w / 2) / W, (top + y + h / 2) / H
        if abs(cx - .5) < .02 and cy > .85:
            finish = cx, cy
        elif abs(cx - .5) > .08 and cy < .88:
            opens.append((cx, cy))
    return (sorted(opens), finish) if finish else None
