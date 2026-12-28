"""How the words of the menu look. Reading a word takes a few tenths of a second on a slower PC, comparing it with a picture
of the same word a thousandth. So every place of the menu is compared first and only read when it looks like nothing we know;
what was read is kept as long as the macro runs. menu_looks.npz has the words as they were on a 2560x1600 screen; the pictures
of every window are turned into the same size before (layout.py), so they fit on other screens too."""
import os

import cv2
import numpy as np

from .config import region_px

FITS, APART = .86, .12      # at least this much alike, and this much more than any other word at that place
EDGE = 4                    # the word may be this many pixels off (in a picture of half the size)
KEEP = 4                    # looks per word: the grade behind the difficulty changes, small screens blur


def _ink(frame, region):
    """The letters of that place in white, half as big, or None when there is nothing."""
    x0, y0, x1, y1 = region_px(frame.shape, region)
    light = frame[y0:y1, x0:x1].max(axis=2)
    if light.size == 0 or float(np.ptp(light[::2, ::2])) < 40:
        return None
    _, ink = cv2.threshold(light, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.GaussianBlur(cv2.resize(ink, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), (3, 3), 0)


class Looks:
    def __init__(self, shipped=True):
        self.known = {}             # {place: {word: [its looks]}}
        if shipped:
            self._load()

    def _load(self):
        try:
            data = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "menu_looks.npz"))
        except (OSError, ValueError):
            return
        for key in data.files:
            place, word, _ = key.split("|")
            self.known.setdefault(place, {}).setdefault(word, []).append(data[key])

    def save(self, path):
        np.savez_compressed(path, **{"%s|%s|%d" % (place, word, i): look for place, words in self.known.items()
                                     for word, looks in words.items() for i, look in enumerate(looks)})

    @staticmethod
    def _alike(look, ink):
        if abs(look.shape[0] - ink.shape[0]) > 2 or abs(look.shape[1] - ink.shape[1]) > 2:
            return -1.0
        return float(cv2.matchTemplate(ink, look[EDGE:-EDGE, EDGE:-EDGE], cv2.TM_CCOEFF_NORMED).max())

    def scores(self, place, frame, region):
        """[(how much alike, word)], the best one first."""
        words = self.known.get(place)
        ink = _ink(frame, region) if words else None
        if ink is None:
            return []
        return sorted(((max(self._alike(look, ink) for look in looks), word) for word, looks in words.items()), reverse=True)

    def find(self, place, frame, region):
        """Which word stands there, or None = none that we know, it has to be read."""
        fits = self.scores(place, frame, region)
        if fits and fits[0][0] >= FITS and (len(fits) == 1 or fits[0][0] - fits[1][0] >= APART):
            return fits[0][1]
        return None

    def learn(self, place, frame, region, word):
        """This word was read there."""
        ink = _ink(frame, region)
        if ink is not None:
            looks = self.known.setdefault(place, {}).setdefault(word, [])
            if len(looks) < KEEP:
                looks.append(ink)
