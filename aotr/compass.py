"""Which way does the camera look? The mountains and clouds around a map are always at the same place, wherever on the
start platform you spawn, so they work like a compass: compare the picture with a saved panorama of them.
Every picture is first unrolled into angles (yaw x pitch), where turning the camera is a plain slide."""
import math
import os

import cv2
import numpy as np

from . import gate
from .calibrate import FOV

PPD = 6.0                       # pixels per degree of the panorama and of the exact measurement (turned)
FAST = 3.0                      # the same for finding the direction: 10 times as fast and as good as exact
SMALL = 480                     # so high is the picture made for it
YAWS, UP, DOWN = 48, 30, 22     # how far it reaches to each side, up and down
FLYING = 95, 90, 100, 105, FOV       # while we fly the game shows more at once (field of view); standing on the ground it is FOV
SEEN = -100, 125                # further to the sides the panoramas have nothing to compare with
SPAWN = -55, 75                 # that far we may stand turned to the left and right at the start (seen: 32 left to 54 right)
LEVEL = 3.75                    # the panoramas count up and down from a camera that looks so much down
_grids = {}


def _grid(H, W, up, fov, ppd):
    """Where in the picture each angle is, when the camera looks this many degrees up."""
    key = H, W, up, fov, ppd
    if key not in _grids:
        f = H / 2 / math.tan(math.radians(fov / 2))
        yaw = np.radians(np.arange(-YAWS, YAWS, 1 / ppd))[None, :]
        pitch = np.radians(np.arange(-UP, DOWN, 1 / ppd) - up)[:, None]
        right, down, ahead = np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)
        c, s = math.cos(math.radians(up)), math.sin(math.radians(up))
        depth = np.maximum(ahead * c - down * s, .05)
        _grids[key] = ((right / depth * f + W / 2).astype(np.float32),
                       ((down * c + ahead * s) / depth * f + H / 2).astype(np.float32))
    return _grids[key]


def small(frame):
    """The picture for unroll with FAST, so that several tries don't each begin with the big one."""
    H, W = frame.shape[:2]
    return cv2.resize(frame, (round(W * SMALL / H), SMALL), interpolation=cv2.INTER_AREA)


def shown(frame):
    """1 where the picture shows the world, 0 at our own character, the bars and the objectives."""
    H, W = frame.shape[:2]
    use = np.ones((H, W), np.uint8)
    for x0, x1, y0, y1 in ((0, 1, 0, .075), (0, 1, .75, 1), (.36, .64, .4, 1), (.82, 1, .14, .36)):
        use[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)] = 0
    seen = np.flatnonzero(frame[::8, :, 1].max(axis=0))     # black at the sides: the window is not that wide
    if len(seen) and (seen[0] > 2 or seen[-1] < W - 3):
        edge = math.ceil(8 * H / 1440)
        use[:, :seen[0] + edge] = use[:, seen[-1] + 1 - edge:] = 0
        # Roblox's own performance bar is lower there, and the objectives are pasted in a bigger box (layout.py)
        use[:int(.1 * H)] = 0
        use[int(.13 * H):int(.36 * H), int(.79 * W):] = 0
    return use


def unroll(frame, up=0, fov=FOV, ppd=PPD):
    """(contrast, mask): the picture in angles, without our own character, the bars and the objectives."""
    H, W = frame.shape[:2]
    x, y = _grid(H, W, up, fov, ppd)
    grey = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (0, 0), 3 * H / 1440)
    use = shown(frame)
    grey = cv2.remap(grey, x, y, cv2.INTER_LINEAR).astype(np.float32)
    mask = cv2.remap(use, x, y, cv2.INTER_NEAREST).astype(np.float32)
    # how much brighter than its surroundings, compared to how much the surroundings vary: the same in fog and in sun
    near = lambda a: cv2.GaussianBlur(a, (0, 0), 14 * ppd / PPD)
    share = near(mask) + 1e-3
    diff = (grey - near(grey * mask) / share) * mask
    return np.clip(diff / (np.sqrt(near(diff * diff) / share) + 2), -2.5, 2.5) * mask, mask


def compare(a, b, up=0, reach=16, yaws=None, known=None, ppd=PPD):
    """How far b is turned to the right of a and down from a, in degrees: (yaw, pitch, score, margin). score = how well
    they fit there (1 = the same picture), margin = how much better than anywhere else. up = b was unrolled for that
    angle, so it is looked for there (reach degrees more or less). known = a dict that keeps the work done on a."""
    (a, ma), (b, mb) = a, b
    size = cv2.getOptimalDFTSize(a.shape[0] + b.shape[0]), cv2.getOptimalDFTSize(a.shape[1] + b.shape[1])
    to = lambda x: np.fft.rfft2(x, size)
    slide = lambda x, y: np.fft.irfft2(x * np.conj(y), size)
    known = {} if known is None else known
    if size not in known:
        known[size] = to(a), to(ma), to(a * a)
    fa, fma, faa = known[size]
    fb, fmb = to(b), to(mb)
    s = slide(fa, fb) / np.sqrt(np.maximum(slide(faa, fmb) * slide(fma, to(b * b)), 1))
    s[slide(fma, fmb) < .18 * mb.sum()] = -1        # they would hardly overlap
    s = np.fft.fftshift(s)
    cy, cx = size[0] // 2, size[1] // 2
    # b's middle against a's middle: the two can have different sizes
    cy, cx = cy + (a.shape[0] - b.shape[0]) / 2, cx + (a.shape[1] - b.shape[1]) / 2
    s[:max(0, int(cy - (up + reach) * ppd))] = -1
    s[int(cy - (up - reach) * ppd):] = -1
    if yaws:
        s[:, :max(0, int(cx + yaws[0] * ppd))] = -1
        s[:, int(cx + yaws[1] * ppd):] = -1
    y, x = np.unravel_index(np.argmax(s), s.shape)
    best = float(s[y, x])

    def between(before, here, after):  # the top of the hill lies between the pixels
        bend = before - 2 * here + after
        return float(np.clip(.5 * (before - after) / bend, -.5, .5)) if min(before, after) > -1 and bend < 0 else 0.0
    inside = 0 < y < s.shape[0] - 1 and 0 < x < s.shape[1] - 1
    dy = between(s[y - 1, x], best, s[y + 1, x]) if inside else 0.0
    dx = between(s[y, x - 1], best, s[y, x + 1]) if inside else 0.0
    beside = round(2 * ppd)     # what is that close belongs to the same hill
    s[max(0, y - beside):y + beside, max(0, x - 2 * beside):x + 2 * beside] = -1
    return (x + dx - cx) / ppd, (y + dy - cy) / ppd, best, best - float(s.max())


def turned(before, after):
    """Degrees that the camera turned between two pictures: (right, down), or None when that can't be told."""
    yaw, pitch, score, margin = compare(unroll(before), unroll(after))
    return (yaw, pitch) if score > .6 and margin > .1 else None


class Panorama:
    """One saved panorama: (contrast, mask), and the work already done on it (see compare)."""

    def __init__(self, path):
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)     # imread can't open every Windows path
        mask = (image > 0).astype(np.float32)
        size = round(image.shape[1] * FAST / PPD), round(image.shape[0] * FAST / PPD)
        less = lambda a: cv2.resize(a, size, interpolation=cv2.INTER_AREA)
        whole = less(mask)
        self.map = less((image.astype(np.float32) - 128) / 50 * mask) / np.maximum(whole, .01), (whole > .5).astype(np.float32)
        self.map[0][whole <= .5] = 0
        self.known = {}


class Outline:
    """The outline of the mountains against the sky: how far down (minus = up) it is at every angle, in compass_x.npz. The game
    turns the clouds (10 degrees on 2026-12-28, and the panoramas did not fit any more) and draws others with other graphics
    settings, but the mountains stay. Below the outline there is only even blue fog, above it the greyer sky."""
    PPD = 4.0
    TILTS = np.arange(-7, 7.01, .5)     # how many degrees up or down it may be from where it is expected

    def __init__(self, path):
        with np.load(path) as f:
            self.yaw, self.down = f["yaw"], f["down"]
        self.yaws = np.arange(SPAWN[0], SPAWN[1] + .01, .5)

    def _edges(self, frame, up, fov):
        """(edges, mask) in angles: how much bluer it is just below each point than just above it."""
        H, W = frame.shape[:2]
        x, y = _grid(H, W, up, fov, self.PPD)
        blue = cv2.subtract(frame[..., 0].astype(np.int16), frame[..., 2].astype(np.int16)).astype(np.float32)
        blue = cv2.remap(cv2.GaussianBlur(blue, (0, 0), 2.5 * H / 1440), x, y, cv2.INTER_LINEAR)
        mask = cv2.erode(cv2.remap(shown(frame), x, y, cv2.INTER_NEAREST), np.ones((5, 5), np.uint8)).astype(np.float32)
        step = round(.5 * self.PPD)
        edges = np.zeros_like(blue)
        edges[step:-step] = np.clip(blue[2 * step:] - blue[:-2 * step], -6, 6) / 6
        return edges * mask, mask

    def _search(self, frame, up, fov, yaws, tilts):
        """[(score, share of the outline that is in the picture)] for every yaw and tilt."""
        edges, mask = self._edges(frame, up, fov)
        H, W = edges.shape
        col = np.round((self.yaw[None] - yaws[:, None] + YAWS) * self.PPD).astype(int)          # yaw x outline
        row = np.round((self.down[None] + UP + up + tilts[:, None]) * self.PPD).astype(int)          # tilt x outline
        there = ((col >= 0) & (col < W))[:, None] & ((row >= 0) & (row < H))[None]
        at = np.clip(row, 0, H - 1)[None], np.clip(col, 0, W - 1)[:, None]
        seen = mask[at] * there
        n = seen.sum(axis=2)
        return np.where(n > 150, (edges[at] * there).sum(axis=2) / np.maximum(n, 1), -1)

    def look(self, frame, up=LEVEL, fov=FOV):
        """(degrees that we look too far right, how far down we look, score, how much better than anywhere else).
        up = about how many degrees up the camera looks (minus = down)."""
        if frame.shape[0] > 720:
            frame = cv2.resize(frame, (round(frame.shape[1] * 720 / frame.shape[0]), 720), interpolation=cv2.INTER_AREA)
        s = self._search(frame, up, fov, self.yaws, self.TILTS)
        i, j = np.unravel_index(np.argmax(s), s.shape)
        yaw, best = self.yaws[i], float(s[i, j])
        margin = best - float(s[np.abs(self.yaws - yaw) > 3].max())
        # once more and finer, now that we know how far up the camera looks. A camera that looks further down shows it higher up
        real = up + self.TILTS[j]
        yaws, tilts = yaw + np.arange(-1, 1.01, .125), np.arange(-1, 1.01, .125)
        fine = self._search(frame, real, fov, yaws, tilts)
        near = fine > fine.max() - .02
        a, b = np.nonzero(near)
        return float(yaws[a].mean()), float(-(real + tilts[b].mean())), float(fine.max()), margin


class Compass:
    """The saved panoramas of a map. Their middle is the direction in which the boosts should go. The mountains are the same
    everywhere, but the clouds are not: with other graphics settings the game draws completely different ones. So there can
    be more than one panorama, compass_x.png, compass_x_2.png, ... The first one that surely fits is the one of this PC."""

    def __init__(self, name):
        stem, end = os.path.splitext(os.path.join(os.path.dirname(os.path.abspath(__file__)), name))
        paths = [stem + end] + ["%s_%d%s" % (stem, i, end) for i in range(2, 10)]
        self._all, self._fov = [Panorama(p) for p in paths if os.path.exists(p)], FLYING[0]
        self.maps = self._all       # only the right one, once it is known
        self.outline = Outline(stem + ".npz") if os.path.exists(stem + ".npz") else None
        self.outlined = False   # the last sure look was at the outline of the mountains, so the clouds are not to be trusted
        self.best = None        # the last look: (right, down, score, margin), however bad

    def _fit(self, picture, up, reach, maps, fov=FOV):
        """How the picture fits these panoramas: [(right, down, score, margin, which one)]."""
        found, views = [], {}
        for m in maps:
            first = m is self._all[0]
            used = up if first or not up else round(up - LEVEL)
            if used not in views:
                views[used] = unroll(picture, used, fov, FAST)
            r = compare(m.map, views[used], up, reach, SEEN if first else SPAWN, m.known, FAST)
            if not first and -30 < r[1] < 25:
                # the others are drawn from the true angles: once we know about how far up the camera looks, they fit far
                # better (looking 12 degrees down: .9 instead of .5), and then nothing else comes close
                real = round(-r[1] - LEVEL)
                if abs(real - used) > 2:
                    again = compare(m.map, unroll(picture, real, fov, FAST), -r[1], 6, SPAWN, m.known, FAST)
                    r = again if again[2] > r[2] else r
            found.append(r + (m,))
            if r[2] > .55 and r[3] > .1:
                break
        return found

    def _needs(self, which):
        """The score from which on it is surely this panorama. Standing in front of the right one of the others gives .78 to
        .95, the wrong sky up to .51."""
        return .45 if which is self._all[0] else .6

    def look(self, frame, reach=16):
        """(degrees that we look too far right, too far down, score, sure), or None when these are not the known
        mountains. Not sure = it looks like it, but something stands in front of them (gas tanks, a wall).
        reach = how many degrees up or down the camera can be off."""
        if not self.maps:
            return None
        # The mountains first: they are the same with every graphics setting, the clouds are not.
        # A new mission starts about level, and levelling the camera ends 4 degrees down.
        seen = max((self.outline.look(frame, up) for up in (4 - LEVEL, -8 - LEVEL)), key=lambda r: r[2]) if self.outline else None
        # the right place: .86 to 1.0 and at least .2 better, the wrong one .51 at most (24 pictures)
        there = seen is not None and seen[2] > .75 and seen[3] > .12 and abs(seen[1] - LEVEL) < reach
        picture, sure = small(frame), lambda r: r[2] > self._needs(r[4]) and r[3] > .1
        best = lambda maps: max(self._fit(picture, 0, reach, maps), key=lambda r: r[2] - self._needs(r[4]))
        found, others = best(self.maps), [m for m in self._all if m not in self.maps]
        if others and not sure(found):      # Roblox can change its graphics quality by itself, and the clouds with it
            other = best(others)
            found = other if sure(other) else found
        yaw, pitch, score, margin, which = found
        self.best = yaw, pitch, score, margin
        if there:       # in the air only the clouds can tell, but they are only right there when they agree with the mountains
            self.outlined = not (sure(found) and abs(yaw - seen[0]) < 2.5 and abs(pitch - (seen[1] - LEVEL)) < 2.5)
            if not self.outlined:
                self.maps = [which]
            self.best = seen[0], seen[1] - LEVEL, seen[2], seen[3]
            return self.best[:3] + (True,)
        if sure(found):
            self.maps, self.outlined = [which], False
            return yaw, pitch, score, True
        return (yaw, pitch, score, False) if score > self._needs(which) - .06 and margin > .035 and abs(pitch) < 6 else None

    def look_up(self, frame, up):
        """The same while we fly and look about that many degrees up: (right, down, score, standing), or None. down is
        about -up. standing = the field of view is the one of the ground, so we do not fly any more.
        In the boost pictures of the night of 2026-12-22: at most 1 degree off, scores .49 to .74."""
        if not self.maps:
            return None
        if self.outlined:       # the clouds would turn us the wrong way, and in the air we hide most of the mountains ourselves
            return None
        best, picture = None, small(frame)
        for fov in sorted(FLYING, key=lambda v: v != self._fov):    # the one that fitted last time comes first
            yaw, pitch, score, margin, which = max(self._fit(picture, round(up), 10, self.maps, fov), key=lambda r: r[2])
            if len(self.maps) > 1 and score < (.47 if which is self._all[0] else .5):
                score = 0.      # not known yet whether this is the sky of this PC: rather nothing than a wrong direction
            if best is None or score > best[2]:
                best = yaw, pitch, score, margin
                self._fov = fov
            if score > .6 and margin > .1:
                break
        self.best = best
        return best[:3] + (self._fov == FOV,) if best[2] > .42 and best[3] > .08 else None


_maps = {}


def get(name):
    """The panorama with that name, read only once. "gate" = Shiganshina, where the gate in the wall shows the way."""
    if name not in _maps:
        _maps[name] = gate.Gate() if name == "gate" else Compass(name)
    return _maps[name]


def save_map(path, pictures):
    """Make the panorama: pictures = [(frame, yaw, pitch)], where each one looks in degrees from the middle."""
    side = int(90 * PPD)
    h, w = int((UP + DOWN + 20) * PPD), 2 * side
    total, weight = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    for frame, yaw, pitch in pictures:
        a, m = unroll(frame)
        y, x = round((h - a.shape[0]) / 2 + pitch * PPD), round((w - a.shape[1]) / 2 + yaw * PPD)
        y0, x0, y1, x1 = max(0, y), max(0, x), min(h, y + a.shape[0]), min(w, x + a.shape[1])
        total[y0:y1, x0:x1] += a[y0 - y:y1 - y, x0 - x:x1 - x]
        weight[y0:y1, x0:x1] += m[y0 - y:y1 - y, x0 - x:x1 - x]
    image = np.where(weight > 0, np.clip(total / np.maximum(weight, 1) * 50 + 128, 1, 255), 0).astype(np.uint8)
    cv2.imencode(".png", image)[1].tofile(path)
    return image
