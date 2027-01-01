"""The list of modifiers in the room of a mission: which ones are on, and switching them until it is as wanted.
Places and colours are from the recording of 2026-12-21 14:10 (2560x1440), where all of them can be seen."""
import difflib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from . import log

PLAYED = log.ROOT / "logs" / "mission.json"
PROVED = log.ROOT / "logs" / "modifiers_proved.json"
# in the order of the game
NAMES = ("NO PERKS", "NO SKILLS", "NO MEMORIES", "NIGHTMARE", "ODDBALL", "INJURY PRONE", "CHRONIC INJURIES", "FOG",
         "GLASS CANNON", "TIME TRIAL", "FATIGUE", "EVOLUTION", "BORING", "SIMPLE", "PRIMITIVE")
NOT_IN_RAIDS = "NIGHTMARE", "EVOLUTION", "BORING", "SIMPLE", "PRIMITIVE"     # the list of a raid is shorter (2026-12-27)
# (mode, map, difficulty): what the logs up to 2026-12-28 showed every time. Everything else is found out while it runs
ABSENT = {("SKIRMISH", "OUTSKIRTS", "FREEDOM"): ("BORING", "SIMPLE", "PRIMITIVE"),
          ("BREACH", "SHIGANSHINA", "FREEDOM"): ("BORING", "SIMPLE", "PRIMITIVE")}      # looking for them took 16 s (2026-12-31)
# choices with which nothing switched anything else off, so they need no second look (run of 2026-12-31 17:22); more are kept in PROVED
SAFE = [(("BREACH", "SHIGANSHINA", "FREEDOM"),
         ("NIGHTMARE", "ODDBALL", "INJURY PRONE", "CHRONIC INJURIES", "FOG", "FATIGUE", "EVOLUTION"))]
ALONE = "FATIGUE",      # sometimes the game does not let us switch it, so nothing else is clicked together with it
REFUSES = {("RAID", "FEMALE", "FREEDOM"): ("FATIGUE",)}
TOP, BOTTOM = 631, 1116        # the part of the panel that shows the list (pixels of the 2560x1440 picture)
LEFT, RIGHT = (782, 796), (867, 881)    # the left and the right edge of the boxes
BOX, ROW = 90, 104.5           # height of a box, and from one to the next
NAME = (890, 1440)             # from where to where the names stand
CLICK_X, WHEEL = 950 / 2560, (1485 / 2560, .6)   # a click on the name; the wheel turns the list only with the cursor on it
NOTCH = 100                    # one notch of the wheel moves the list by this many pixels of the screen
SECONDS, PASSES = 80, 4        # longer or more often than this it does not try


def names(cfg):
    """The modifiers that this kind of mission has."""
    return tuple(n for n in NAMES if n not in NOT_IN_RAIDS) if cfg["mission"].get("mode") == "RAID" else NAMES


def wanted(cfg):
    """The modifiers that should be on, or None = leave them as they are."""
    chosen = cfg["mission"].get("modifiers")
    return None if chosen is None else {n for n in names(cfg) if n in chosen}


def chosen(cfg):
    """What was chosen for the mission in the window: [difficulty, modifiers or None]."""
    want = wanted(cfg)
    return [cfg["mission"].get("difficulty", ""), want if want is None else sorted(want)]


def played():
    """What was chosen when the macro last made a mission in the menu, or None. Something else is chosen now = after the
    mission that is running it goes through the menu once instead of pressing RETRY."""
    try:
        with open(PLAYED, encoding="utf-8") as f:
            level, mods = json.load(f)
        return [level, mods]
    except (OSError, ValueError, TypeError):
        return None


def keep_played(what):
    try:
        PLAYED.parent.mkdir(exist_ok=True)
        with open(PLAYED, "w", encoding="utf-8") as f:
            json.dump(what, f)
    except OSError:
        pass


def forget_played():
    """Another macro was chosen: its first mission is set up by hand, so nothing is known about it."""
    try:
        PLAYED.unlink(missing_ok=True)
    except OSError:
        pass


def load_proved():
    """{(kind of mission, chosen modifiers)} that were seen to stay as they were set."""
    known = {(kind, frozenset(mods)) for kind, mods in SAFE}
    try:
        with open(PROVED, encoding="utf-8") as f:
            known |= {(tuple(kind), frozenset(mods)) for kind, mods in json.load(f)}
    except (OSError, ValueError, TypeError):
        pass
    return known


def keep_proved(known):
    try:
        PROVED.parent.mkdir(exist_ok=True)
        with open(PROVED, "w", encoding="utf-8") as f:
            json.dump(sorted([list(kind), sorted(mods)] for kind, mods in known), f)
    except (OSError, TypeError):
        pass


def _name(text):
    """Which modifier this is, or None. Give or take what the reading gets wrong."""
    text = re.sub(r"[^A-Z]", "", text.upper())
    fits = sorted(((difflib.SequenceMatcher(None, n.replace(" ", ""), text).ratio(), n) for n in NAMES), reverse=True)
    return fits[0][1] if fits[0][0] >= .75 and fits[0][0] - fits[1][0] >= .08 else None


def boxes(frame):
    """Upper edges of the boxes that can be seen completely, from top to bottom."""
    v = frame[TOP:BOTTOM].max(axis=2)
    edge = (v[:, slice(*LEFT)].max(axis=1) > 90) & (v[:, slice(*RIGHT)].max(axis=1) > 90)
    ends = np.flatnonzero(np.diff(np.concatenate([[0], edge.astype(np.int8), [0]])))
    return [int(a) + TOP for a, b in zip(ends[::2], ends[1::2]) if abs(b - a - BOX) <= 7]


def ticked(frame, y):
    """Is there a tick in the box? A gold one covers a tenth of it."""
    inside = frame[y + 18:y + BOX - 18, LEFT[1] + 8:RIGHT[0] - 8].max(axis=2)
    return float((inside > 100).mean()) > .05


def rows(reader, frame, looks):
    """[(name or None, upper edge of its box, is it on?)] of what can be seen of the list. Names that look like one we know
    are not read (looks.py), all others at the same time."""
    H, W = frame.shape[:2]
    places = [(y, [NAME[0] / W, (y + 2) / H, (NAME[1] - NAME[0]) / W, 50 / H]) for y in boxes(frame)]

    def name(place):
        y, region = place
        found = looks.find("modifier", frame, region)
        if found is None:
            line = frame[y + 2:y + 52, slice(*NAME)].max(axis=2)
            _, line = cv2.threshold(line, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            ink = cv2.copyMakeBorder(255 - line, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
            found = _name(reader.t.image_to_string(ink, config="--psm 7"))
            if found:
                looks.learn("modifier", frame, region, found)
        return found
    if not places:
        return []
    with ThreadPoolExecutor(len(places)) as pool:
        found = list(pool.map(name, places))
    return [(n, y, ticked(frame, y)) for n, (y, _) in zip(found, places)]


def moved_on(before):
    """A test for Menu._wait: the list has moved since this picture."""
    look = lambda f: f[TOP:BOTTOM:2, LEFT[0]:NAME[1]:2].max(axis=2)
    first = look(before)
    return lambda f: float(cv2.absdiff(look(f), first).mean()) > 4


class Modifiers:
    """Goes through the list from the top to the bottom, clicks what is not as wanted, and goes back up to see that it all
    stayed that way: one modifier may switch another one off. Once that was so, the way back up is left out for the same
    choice. Every step() looks first and does one thing."""

    def __init__(self, menu):
        self.menu = menu
        self.forget()
        self.proved = load_proved()
        self.begin()

    def forget(self):
        """What it knows from the rooms before, for each kind of mission."""
        self.absent = {k: set(v) for k, v in ABSENT.items()}        # these are not in the list there
        self.refuses = {k: set(v) for k, v in REFUSES.items()}      # the game does not let us switch these there
        self.proved = set()         # with this choice nothing switched anything else off

    def begin(self):
        """A new room."""
        m = self.menu.cfg["mission"]
        self.kind = m.get("mode"), m.get("map"), m.get("difficulty")
        self.fixed = self.refuses.setdefault(self.kind, set())
        self.gone = self.absent.setdefault(self.kind, set())
        self.missed = set()         # were wanted, but the list ended before them
        self.batch = 0              # how many were clicked at once the last time
        self.single = False         # the game refused something: from now on one at a time
        self.last = None            # the one that was clicked last, and whether another one was switched before it
        self.done = False           # the list is as wanted, or it can't be done
        self.opened = 0             # how often MODIFIERS was clicked in this room
        self.since = None
        self._turn(-1)
        self.passes = 0
        self.sure = False           # that was measured, not guessed
        self.notch = 0              # how far one notch of the wheel moves the list in our picture

    def _turn(self, way):
        self.way = way              # -1 = down the list, 1 = up
        self.seen, self.clicked, self.changed = {}, {}, False
        self.moved = False                     # the list did move on this way
        self.before, self.still = None, 0      # the rows before the wheel was turned, and how often nothing moved since

    def step(self, frame):
        """True = nothing left to do here."""
        menu, want = self.menu, wanted(self.menu.cfg)
        now = time.monotonic()
        if self.since is None:
            self.since = now
            high = abs(menu.inp.capture.to_screen(.5, .7)[1] - menu.inp.capture.to_screen(.5, .5)[1])
            self.notch = NOTCH * .2 * frame.shape[0] / max(high, 1)
            menu.log.info("menu: modifiers wanted: %s", ", ".join(n for n in NAMES if n in (want or ())) or "none")
        if self.done or want is None:
            return True
        if now - self.since > SECONDS:
            return self._over("this takes too long")
        found = rows(menu.reader, frame, menu.looks)
        wrong = []
        for name, y, on in found:
            if name is None:
                continue
            self.seen[name] = on
            if on != (name in want) and name not in self.fixed and self.clicked.get(name, 0) < 3:
                wrong.append((name, y, on))
        if wrong:       # all that can be seen, one click right after the other
            together = [w for w in wrong if w[0] not in ALONE]
            wrong = together if together and not self.single else wrong[:1]
            self.batch = len(wrong)
            for i, (name, y, on) in enumerate(wrong, 1):
                self.last = name, self.changed
                menu._click("modifier %s %s" % (name, "off" if on else "on"), (CLICK_X, (y + BOX / 2) / frame.shape[0]), .6,
                            until=lambda f: all(ticked(f, y) != on for _, y, on in wrong), more=i < len(wrong))
                if menu.hidden:     # something covers it, nothing was clicked
                    break
                self.clicked[name] = self.clicked.get(name, 0) + 1
                self.changed, self.before = True, None
            return False
        if all(n in self.seen or n in self.gone for n in names(menu.cfg)):        # that was all of them, no need to look for the end
            return self._pass_over(want)
        self._wheel({name: y for name, y, _ in found if name}, frame)
        if self.still < 2:
            return False
        if self.way < 0 and self.moved and found and all(n for n, _, _ in found):
            # the end of the list. What would come after the last one is not there; when it is wanted, look twice
            there = names(menu.cfg)
            rest = there[max(there.index(n) for n in self.seen) + 1:]
            self.gone.update(n for n in rest if n not in want or n in self.missed)
            self.missed.update(rest)
        return self._pass_over(want)

    def refused(self):
        """The game says that the one we just clicked can't be switched (Fatigue, 2026-12-27): it stays as it is."""
        if self.batch > 1:      # which one was it? Once more, one at a time
            self.single, self.batch = True, 0
        elif self.last and self.last[0] not in self.fixed:
            name, self.changed = self.last
            self.fixed.add(name)
            self.menu.log.info("menu: the game does not let us switch %s -> it stays as it is", name)

    def _wheel(self, places, frame):
        """Turn the list on by about three rows, or four once we know how far a notch goes, so that nothing is skipped. It counts when it does not move any more."""
        menu = self.menu
        if self.before:
            moved = [abs(y - self.before[0][n]) for n, y in places.items() if n in self.before[0]]
            if moved and max(moved) > 5:
                self.notch = max(self.notch, max(moved) / self.before[1])    # less only means that the list ended
                self.sure = True
                self.still, self.moved = 0, True
            elif moved or not places:
                self.still += 1
            else:       # all others than before
                self.still, self.moved = 0, True
                if self._too_far(places):
                    return
        notches = max(1, int((410 if self.sure else 310) / self.notch))
        self.before = places, notches
        if self.still < 2:
            menu.inp.point_at(*WHEEL)
            menu.safety.sleep(.05)
            menu.inp.scroll(self.way * notches, pause=.03)
            menu._wait(.8, until=moved_on(frame))

    def _too_far(self, places):
        """No row is left of the ones before the wheel was turned. From their order follows how far the list went (with display
        scaling a notch is longer: 135 instead of 100 on the player's PC, 2026-12-31 17:31). Were some skipped, turn it back
        a little, True then."""
        order, (old, notches) = names(self.menu.cfg), self.before
        if not old:
            return False
        a, b = min(old, key=old.get), min(places, key=places.get)
        went = abs((order.index(b) - order.index(a)) * ROW + old[a] - places[b]) / notches
        if not 20 < went < 400:
            return False
        self.notch, self.sure = went, True
        first = max(map(order.index, old)) if self.way < 0 else min(map(order.index, old))
        now = min(map(order.index, places)) if self.way < 0 else max(map(order.index, places))
        skipped = abs(now - first) - 1
        if skipped < 1:
            return False
        menu, back = self.menu, max(1, round(skipped * ROW / went))
        if back >= notches:
            return False
        before = menu.inp.capture.grab()
        menu.inp.point_at(*WHEEL)
        menu.safety.sleep(.05)
        menu.inp.scroll(-self.way * back, pause=.03)
        self.before = None
        menu._wait(.8, until=moved_on(before))
        return True

    def _pass_over(self, want):
        self.passes += 1
        there = names(self.menu.cfg)
        wrong = [n for n in there if n not in self.fixed and self.seen.get(n, n not in want) != (n in want)]
        wrong = [n for n in wrong if n not in self.gone]
        unseen = [n for n in there if n not in self.seen and (n not in self.gone or n in want)]
        choice = self.kind, frozenset(want)
        if not wrong and not unseen:
            if not self.changed:
                if choice not in self.proved:
                    self.proved.add(choice)
                    keep_proved(self.proved)
            elif choice in self.proved:     # each click was seen to work, and nothing else changed the last time
                self.changed = False
        if self.passes < PASSES and (self.changed or wrong or any(n not in self.gone for n in unseen)):
            self._turn(-self.way)
            return False
        if wrong or unseen or self.changed:
            switched = [n for n in NAMES if n in self.clicked] if self.changed and not wrong else []
            return self._over(" and ".join(t % ", ".join(x) for t, x in (
                ("not switched: %s", wrong), ("not found: %s", unseen), ("do not stay as wanted: %s", switched)) if x))
        self.done = True
        self.menu.log.info("menu: modifiers are as wanted")
        return True

    def _over(self, why):
        self.done = True
        self.menu.log.warning("menu: modifiers: %s -> going on with them as they are", why)
        return True
