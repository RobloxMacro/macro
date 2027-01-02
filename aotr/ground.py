"""Shiganshina outside the wall: where are we, and which way do we look? The ground there is the same in every mission (the road, the
trees, the dark spots), so looking straight down we find it again on a saved map. That tells to a degree which way the camera looks, how
high we are and where the hole in the wall is, whoever turned the camera before."""
import math
import os
import time

import cv2
import numpy as np

FLYING = 95         # field of view while we fly
HIGH = 720          # so high is the picture made for it
MARGIN = .035       # so far (in heights) a place may be from where the map has it
_map = None


class Ground:
    def __init__(self, path=None):
        path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "breach_ground.npz")
        with np.load(path) as f:
            self.at, self.look = f["at"].astype(np.float32), f["look"].astype(np.float32)
            self.hole, self.scale = tuple(float(v) for v in f["hole"]), float(f["scale"])
        self._find = cv2.SIFT_create(2500, contrastThreshold=.02)
        self._pairs = cv2.BFMatcher()
        self.took = 0.0

    def points(self, frame, pitch, fov=FLYING):
        """(place on the ground, seen from the camera in heights: right and ahead; how it looks there) of every clear spot."""
        frame = cv2.resize(frame, (round(frame.shape[1] * HIGH / frame.shape[0]), HIGH), interpolation=cv2.INTER_AREA)
        H, W = frame.shape[:2]
        grey = cv2.createCLAHE(4, (8, 8)).apply(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        use = np.zeros_like(grey)
        use[int(.1 * H):int(.76 * H)] = 255
        use[int(.1 * H):int(.36 * H), int(.78 * W):] = 0        # the objectives
        use[int(.4 * H):int(.68 * H), int(.4 * W):int(.6 * W)] = 0      # our own character, and the titans below us
        seen = np.flatnonzero(frame[::8, :, 1].max(axis=0))     # black at the sides: the window is not that wide
        if not len(seen):
            return np.zeros((0, 2), np.float32), None
        use[:, :seen[0] + 8] = use[:, max(0, seen[-1] - 8):] = 0
        spots, look = self._find.detectAndCompute(grey, use)
        if look is None:
            return np.zeros((0, 2), np.float32), None
        f = H / 2 / math.tan(math.radians(fov / 2))
        x = np.array([p.pt for p in spots], np.float32).reshape(-1, 2)
        u, v = (x[:, 0] - W / 2) / f, (x[:, 1] - H / 2) / f
        c, s = math.cos(pitch), math.sin(pitch)
        down, ahead = v * c + s, c - v * s
        ok = down > .3
        return np.stack([u / down, ahead / down], 1)[ok].astype(np.float32), look[ok]

    def where(self, frame, pitch):
        """(yaw: 0 = away from the wall, radians to the right; height; how far we are to the right of the hole and how far outside of it;
        how many spots fit), or None when this is not the ground out there."""
        began = time.perf_counter()
        here, look = self.points(frame, pitch)
        self.took = time.perf_counter() - began
        if look is None or len(look) < 30:
            return None
        pairs = [p[0] for p in self._pairs.knnMatch(look, self.look, k=2) if len(p) == 2 and p[0].distance < .8 * p[1].distance]
        self.took = time.perf_counter() - began
        if len(pairs) < 18:
            return None
        move, fits = cv2.estimateAffinePartial2D(here[[p.queryIdx for p in pairs]], self.at[[p.trainIdx for p in pairs]],
                                                 ransacReprojThreshold=MARGIN, maxIters=4000)
        self.took = time.perf_counter() - began
        if move is None:
            return None
        n, high = int(fits.sum()), math.hypot(move[0, 0], move[1, 0])
        # the right place has 20 to 250 that fit, by chance there are never more than 11 (2026-12-31 and 2027-01-01)
        if n < 18 or n < .25 * len(pairs) or not .2 < high < 4:
            return None
        return (-math.atan2(move[1, 0], move[0, 0]), high * self.scale, (float(move[0, 2]) - self.hole[0]) * self.scale,
                (float(move[1, 2]) - self.hole[1]) * self.scale, n)


def get():
    """The map, read only once (None when this PC's OpenCV can't do it)."""
    global _map
    if _map is None:
        try:
            _map = Ground()
        except Exception:
            _map = False
    return _map or None
