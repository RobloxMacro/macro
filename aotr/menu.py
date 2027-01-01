"""From the end panel back to the menu and into the same mission again (the player: after 10 RETRYs):
LEAVE -> lobby -> PLAY -> MISSIONS -> map -> OBJECTIVES: game mode -> difficulty -> REWARDS on -> CREATE -> MODIFIERS
(only when some were chosen in the window, modifiers.py) -> START.
A raid: PLAY -> RAIDS -> the titan on the right -> difficulty -> REWARDS on -> CREATE -> MODIFIERS -> START.
Nothing is clicked blindly: every step first looks which page is open (gold buttons by colour, their places never change;
the rest by reading a few narrow spots) and after CREATE map and difficulty are read once more before START.
The same way back when the connection was lost (offline.py): Reconnect -> SELECT under SLOT A (slots.py) -> PLAY -> NO to
the tutorial -> LOBBY -> ... With mission.private_server also CODES -> GENERATE before that PLAY (private.py)."""
import time

import cv2
import numpy as np

from . import capture, layout, log, modifiers, private, rejoin, slots, vision
from .looks import Looks
from .inputs import RobloxNotInFront

ROW = .8056                    # the gold buttons at the bottom of every panel
PAGES = {                      # which buttons are there (centres) -> which page it is
    "difficulty": (.3137, .4113, .509),   # BACK, OBJECTIVES, CREATE
    "raid": (.3627, .4605),               # BACK, CREATE: the difficulty of a raid
    "room": (.4014, .5, .599),            # LEAVE, MODIFIERS, START
    "mode": (.4113,),                     # BACK under the game modes
    "modifiers": (.5,),                   # BACK under the modifiers
}
OBJECTIVES, CREATE = (.4113, ROW), (.509, ROW)
LEAVE_ROOM, START, MODE_BACK, MODIFIERS = (.4014, ROW), (.599, ROW), (.4113, ROW), (.5, ROW)
PLAY, MISSIONS, RAIDS = (.873, .853), (.22, .58), (.409, .58)
PLAY_SPOTS = (.772, .853), (.873, .943), (.873, .77), PLAY      # ends of the button that a notification of Windows may leave free
CREATE_RAID = (.4605, ROW)
TITLE_PLAY, LOBBY_CARD = (.5, .565), (.408, .5)
REWARDS, REWARDS_ON = (.4113, .566), [.385, .553, .055, .026]  # the switch under REWARDS (luck rates): gold = on
ARROWS = {-1: (.2595, .4475), 1: (.5635, .4475)}
MAPS = {"SHIGANSHINA": (.69, .385), "TROST": (.69, .51), "OUTSKIRTS": (.69, .645), "FOREST": (.69, .77)}
RAID_TITANS = {"ATTACK": (.69, .385), "ARMORED": (.69, .51), "FEMALE": (.69, .645), "COLOSSAL": (.69, .77)}
CARDS = (.298, .417, .5315)    # the three game modes
NOWHERE = (.5, .215)           # the cursor waits here: a button goes dark while it is on it
MAP_NAME, LEVEL_NAME = [.235, .283, .35, .055], [.275, .425, .275, .047]      # on the difficulty page
# pages that are known by their words: where these stand, which ones, and how many of them have to be there
WORDS = {
    "loading": ([.4, .88, .2, .07], ("LOADING",), 1),
    "cards": ([.14, .32, .73, .065], ("MISSIONS", "RAIDS", "WAVES", "JOIN"), 2),
    "lobby": ([.79, .80, .165, .11], ("PLAY",), 1),
    "server": ([.33, .365, .34, .07], ("LOBBY", "TRADE"), 2),
    "title": ([.4, .54, .2, .42], ("CUSTOMIZATION", "ZONE", "CODES", "FRIENDS", "SETTINGS"), 2),
    "tab": ([.07, .055, .65, .045], ("QUESTS", "EQUIPMENT", "INVENTORY", "MARKET", "RANKINGS", "REGIMENT"), 2),
}
MODE_SEEN = {("OUTSKIRTS", "SKIRMISH"): 1}      # 269 of 269 times in the logs, so one look after START of the macro is enough
PANEL = [.31, .28, .27, .55]     # inside every panel: the lobby around it never stands still
POLL = .03          # how often it looks after a click whether the page has changed
DIFFICULTIES = ("EASY", "NORMAL", "HARD", "SEVERE", "ABERRANT", "FREEDOM")


def _runs(row, shortest):
    """(start, end) of the stretches of True in a row."""
    edge = np.flatnonzero(np.diff(np.concatenate([[0], row.astype(np.int8), [0]])))
    return [(a, b) for a, b in zip(edge[::2], edge[1::2]) if b - a >= shortest]


def gold_buttons(frame, y, width):
    """Centres of the gold buttons of that width in the row y (looked at above the letters)."""
    W = frame.shape[1]
    line = vision._gold(frame, [0, y - .0106, 1, .0022])
    row = (line > 0).mean(axis=0) > .5
    return [(a + b) / 2 / W for a, b in _runs(row, 20) if abs((b - a) / W - width) < .008]


def _same(found, places):
    return [p for p in places if any(abs(p - f) < .006 for f in found)]


def page(frame):
    """Which panel is open, by its gold buttons (1 ms), or None. One button may be dark (cursor on it, fading in)."""
    found = gold_buttons(frame, ROW, .0883)
    for name, places in PAGES.items():
        here = _same(found, places)
        if len(here) == len(found) and len(here) >= max(1, len(places) - 1):
            return name
    return None


def changed(region, before):
    """A test for _click: has this part of the picture changed since then?"""
    look = lambda f: cv2.resize(vision.crop(f, region).max(axis=2), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    first = look(before)
    return lambda f: float((cv2.absdiff(look(f), first) > 40).mean()) > .004


def dialog(frame):
    """Height of the NO / YES buttons of a question in the middle, or None."""
    for y in np.arange(.5, .72, .005):
        if len(_same(gold_buttons(frame, y, .0742), (.4527, .5473))) == 2:
            return float(y) + .006
    return None


RECONNECTS = 3          # so often Reconnect is pressed before the game is opened again (2 more each time that did not help)
CLOSE_AREA = [.9, .09, .1, .14]        # top right, below the tabs


def close_button(frame):
    """Middle of the gold X that closes the page over the lobby (Daily Rewards, sometimes there after joining), or None. It
    is looked for, because its place depends on the shape of the window. The X of the game modes is further left."""
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = vision.region_px(frame.shape, CLOSE_AREA)
    mask = layout.gold(frame[y0:y1, x0:x1])
    for line in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(line)
        if not .032 * H < h < .085 * H or not .87 < w / h < 1.15:
            continue
        box, e = mask[y:y + h, x:x + w] > 0, max(3, h // 12)
        sides = box[:e].any(axis=0), box[-e:].any(axis=0), box[:, :e].any(axis=1), box[:, -e:].any(axis=1)
        a, b = int(.2 * h), int(.2 * w)
        inside, corners = box[a:h - a, b:w - b], []
        n, m = inside.shape
        middle = inside[int(.35 * n):int(.65 * n), int(.35 * m):int(.65 * m)].mean()
        for part in (inside[:n // 4, m // 3:-(m // 3)], inside[-(n // 4):, m // 3:-(m // 3)]):    # above and below the crossing: nothing
            corners.append(part.mean())
        if min(s.mean() for s in sides) > .85 and middle > .25 and max(corners) < .12:
            return (x0 + x + w / 2) / W, (y0 + y + h / 2) / H
    return None


PLAY_AREA, TABS_AREA = [.81, .82, .125, .07], [0, .055, .65, .045]


def _light(frame, region):
    return float(np.percentile(vision.crop(frame, region).max(axis=2), 98))


def _like(a, b):
    """The same word, give or take what the reading gets wrong?"""
    import difflib
    return a in b or difflib.SequenceMatcher(None, a, b).ratio() >= .72


class Menu:
    def __init__(self, cfg, inp, safety, reader, offline=None):
        self.cfg, self.inp, self.safety, self.reader, self.offline = cfg, inp, safety, reader, offline
        self.log = log.get()
        self.layout = getattr(getattr(inp, "capture", None), "layout", None)
        self.lost_first = None     # the same, but it goes on while the game is opened again
        self.reopened = 0          # how often that was done since then
        self.lost = None           # since when the connection is gone, until a page of the game is there again
        self.looks = Looks()       # how the words look: comparing is much faster than reading
        self.modifiers = modifiers.Modifiers(self)
        self.mode_seen = dict(MODE_SEEN)    # how often a map opened with our game mode chosen already, since START of the macro
        self.begin()

    def begin(self, out=False, joining=False):
        """out = we are out of the mission already (the connection was lost). joining = the game is just being opened."""
        self.started = False       # START was pressed: only the loading of the mission is left
        self.made = None           # what was chosen in the window when START was pressed
        self.in_menu = out         # LEAVE worked, we are out of the mission
        self.rejoins = 0           # how often Reconnect was pressed in a row
        self.rejoining = joining   # Reconnect was pressed and we are not in the lobby yet: it asks for the slot
        self.server = {}           # the private server: what was pressed how often, and "done"
        self.slot = None           # where the SELECT button of our slot is
        self.mode_set = None       # the map for which the game mode is chosen
        self.modifiers.begin()
        self.seen, self.unread, self.blind = None, 0, 0
        self.clicks = {}           # what was clicked how often since the last new page
        self.hidden = False        # a window of something else is over the button we want
        self.at = -99.0
        self.words_before = None   # how the words of this page looked in the last picture
        self.expect = None         # the page that the last click should open: looked for first
        self.loading = None, -99.0      # was LOADING there, and when it was read
        self.began = self.last_new = time.monotonic()
        if joining:
            self.lost = self.began

    def _forget(self):
        """Something went wrong: maybe because of what was taken from earlier, so look at everything anew."""
        self.looks, self.mode_seen = Looks(), {}      # from now on it looks twice at the game mode as well
        self.modifiers.forget()

    # -- looking -----------------------------------------------------------------
    def _read(self, frame, region):
        return [w for w, _, _ in self.reader.words_at_once(frame, [region])[0]]

    def _has(self, frame, region, words, need):
        seen = set(self._read(frame, region))
        return sum(any(_like(k, w) for w in seen) for k in words) >= need

    def _page_words(self, frame, name):
        """Do the words of that page stand there? Reads them."""
        region, words, need = WORDS[name]
        there = self._has(frame, region, words, need)
        if there:
            self.looks.learn("page " + name, frame, region, name)
        return there

    def look(self, frame):
        """Name of the page, or None. The cheap checks first."""
        name = page(frame)
        # (the dark cards of the game modes look like Roblox's box, reading them took .4 s each time. A page that has just
        # opened needs no such look: the connection was there a moment ago)
        if self.offline and (self.offline.last or not name or time.monotonic() - self.last_new > 6) and self.offline.check(frame):
            return "offline"
        if vision.end_screen(frame):
            return "end"
        if dialog(frame):
            return "dialog"
        if self._slot(frame):
            return "slots"
        if name:
            return name
        if not self.started and _light(frame, TABS_AREA) > 100 and close_button(frame):
            return "daily"
        if vision.hud_visible(frame) and (self.started or vision.mission_loaded(frame, self.cfg)):
            return "mission"
        if float(frame[::16, ::16].mean()) < 4:
            return "black"
        if self.started:        # only the mission can come now, and that is seen without reading
            if self.looks.find("page loading", frame, WORDS["loading"][0]):
                return "loading"
            if time.monotonic() - self.loading[1] > 1.2:
                self.loading = self._page_words(frame, "loading"), time.monotonic()
            return "loading" if self.loading[0] else None
        # PLAY can be grey as well (131 instead of 254, 2026-12-27 17:37). Behind an open panel it is darker, and so are the tabs
        play, tabs = _light(frame, PLAY_AREA), _light(frame, TABS_AREA)
        may = {"lobby": play > 190 or play > 100 and tabs > 140, "tab": tabs > 100}
        for name, (region, _, _) in WORDS.items():      # all that we know by their look, before anything is read
            # (the tabs stand over the lobby too, so they only count when PLAY could not be read)
            if name != "tab" and may.get(name, True) and self.looks.find("page " + name, frame, region):
                if name == "title" and self.server and self._page_words(frame, "server"):
                    return "server"     # after the code of a private server the choice may lie over the title screen
                return name
        words = lambda name: lambda: may.get(name, True) and self._page_words(frame, name)
        tests = {
            "loading": words("loading"), "cards": words("cards"), "lobby": words("lobby"), "server": words("server"),
            "slots": lambda: self.rejoining and self._slot(frame, read_all=True),
            "title": words("title"),
            "notice": lambda: tabs < 100 and self._has(frame, [.25, .4, .5, .2], ["MODIFIER", "CANNOT", "DISABLED", "ENABLED"], 2),
            "tab": words("tab"),
            "roblox": lambda: self._has(frame, [.2, .1, .6, .8], ["RESUME", "RESPAWN", "PEOPLE", "GALLERY"], 2)}
        return next((n for n in sorted(tests, key=lambda n: n != self.expect) if tests[n]()), None)

    def _slot(self, frame, read_all=False):
        self.slot = slots.find(self.reader, frame, self.cfg["mission"].get("rejoin_slot", "A"), read_all)
        return self.slot is not None

    def _titles(self, frame, *places):
        """places = (kind, region, names): which of its names stands in each of them, or None. Only what does not look like
        a word that we know is read."""
        found = [self.looks.find(kind, frame, region) for kind, region, _ in places]
        found = [n if n in names else None for n, (_, _, names) in zip(found, places)]
        new = [i for i, n in enumerate(found) if n is None]
        if new:
            for i, words in zip(new, self.reader.words_at_once(frame, [places[i][1] for i in new])):
                kind, region, names = places[i]
                found[i] = next((n for n in names if any(_like(n, w) for w, _, _ in words)), None)
                if found[i]:
                    self.looks.learn(kind, frame, region, found[i])
        return found

    def _map_names(self):
        want = self.cfg["mission"]["map"]
        return [want] + [m for m in self.maps if m != want]

    @property
    def raid(self):
        return self.cfg["mission"].get("mode") == "RAID"

    @property
    def maps(self):
        """What can be chosen on the right: the maps, or in a raid the titans."""
        return RAID_TITANS if self.raid else MAPS

    # -- clicking ----------------------------------------------------------------
    def _click(self, what, point, wait=1.2, sure=False, until=None, more=False):
        """One click, then the cursor goes away from the buttons and the page gets time to change: wait seconds, or only
        until a test says of two pictures in a row that it has changed. more = the next click on this page comes at once."""
        over = self.inp.covered(*point)
        if over:        # never click on a notification (2026-12-29: an advert of the browser over PLAY)
            if not self.hidden:
                self.log.info("menu: another window covers %s (%s), waiting until it is gone", what, over)
            self.hidden = True
            self.last_new = time.monotonic()        # menu_seconds still ends this
            return self.safety.sleep(.5)
        self.hidden = False
        n = self.clicks[what] = self.clicks.get(what, 0) + 1
        if n == 3 and self.layout and self.layout.words(self.reader):   # nothing happens: maybe the button is elsewhere
            self.inp.capture.grab()
        self.log.info("menu: %s%s", what, "" if n == 1 else " again (%d)" % n)
        if self.inp.click_at(*point, sure=sure) is False:
            self.log.info("shift lock holds the cursor in the middle -> switching it off for the click")
            self.inp.tap(self.cfg["keys"]["lock"])
            self.safety.sleep(.3)
            self.inp.click_at(*point)
        if more:
            self.at = time.monotonic()
            return self.safety.sleep(.04)
        self.safety.sleep(.04 if until else .25)
        self.inp.point_at(*NOWHERE)
        self.at = time.monotonic()
        self._wait(wait, until)

    def _wait(self, seconds, until=None):
        if until is None:
            return self.safety.sleep(seconds)
        # the page has to stand still too: while it fades in, it may not take a click yet
        end, there, last = time.monotonic() + seconds, 0, None
        while there < 2 and time.monotonic() < end:
            self.safety.sleep(POLL)
            frame = self.inp.capture.grab()
            if frame is None:
                continue
            middle = vision.crop(frame, PANEL)[::6, ::6]
            still = last is not None and last.shape == middle.shape and float(cv2.absdiff(middle, last).mean()) < .8
            last = middle.copy()
            there = there + 1 if until(frame) and still else 0

    @staticmethod
    def _other_page(was=None):
        """A test for _click: another panel is open."""
        return lambda frame: page(frame) not in (None, was)

    # -- one step ----------------------------------------------------------------
    def step(self, frame):
        """Look and do the next thing. "done" = the mission is there, "stuck" = no way forward, None = going on.
        Any other text = stop, and why."""
        try:
            return self._step(frame)
        except RobloxNotInFront:  # paused: that time does not count
            self.clicks, self.at = {}, -99.0
            self.began = self.last_new = time.monotonic()
            raise

    def _step(self, frame):
        now, name = time.monotonic(), self.look(frame)
        self.safety.progress()
        if name != self.seen:
            self.log.info("menu: page %s", name or "unknown")
            log.save_frame(frame, "menu_%s" % (name or "unknown"), ext="jpg", keep=4)
            if name:
                self.last_new = now
                self.clicks, self.unread, self.expect = {}, 0, None
                self.words_before = None
            self.seen = name
        if name and name not in ("end", "dialog", "mission", "black", "loading"):
            self.in_menu = True
        self.blind = 0 if name else self.blind + 1
        if self.layout and name:
            self.layout.keep(name)
        elif self.layout and self.blind in (2, 6, 14, 30, 60, 100):   # not 16:9: maybe this page is somewhere else
            self.layout.words(self.reader)
        m = self.cfg["mission"]
        if self.lost:
            if name in (None, "offline", "black", "loading"):  # Roblox takes its time to come back
                self.began = now
            else:
                self.log.info("menu: back in the game after %.0f s", now - self.lost)
                self.lost, self.rejoins, self.lost_first, self.reopened = None, 0, None, 0
        patience = m.get("rejoin_page_seconds", 240) if self.lost else m.get("menu_page_seconds", 90)
        if now - self.last_new > patience and name != "offline" or now - self.began > m.get("menu_seconds", 300) \
                or max(self.clicks.values(), default=0) > 8:
            self._forget()
            return "stuck"
        if name == "mission":
            if self.started or now - self.last_new > 8:
                return "done"
            self.safety.sleep(.3)
            return None
        handler = getattr(self, "on_" + name, None) if name else None
        if handler is None:
            self.safety.sleep(.05)
            return None
        if name in WORDS and not self._steady(frame, name):
            return self.safety.sleep(POLL)
        return handler(frame)

    def _steady(self, frame, name):
        """These pages are recognised while they still fade in, and a click then gets lost. So the words have to look the
        same twice, but it does not wait longer than a second for that."""
        x, y, w, h = WORDS[name][0]
        now, before = vision.crop(frame, [x, y, w, h])[::3, ::3].copy(), self.words_before
        self.words_before = now
        same = before is not None and before.shape == now.shape and float(cv2.absdiff(now, before).mean()) < 1.5
        return same or time.monotonic() - self.last_new > 1

    def on_offline(self, frame):
        """Roblox's box "Disconnected": Reconnect. As long as the internet is gone it comes back, so wait longer each
        time. When that does not help although the internet works, it is this one server that does not answer: Reconnect
        only ever asks the same one again (2026-12-31, error 279 after a RETRY: 32 times in 30 minutes). A game that is
        opened anew gets another one. Returns "reopen" for that, why it gives up, or None."""
        now, box = time.monotonic(), self.offline.last
        if self.lost is None:
            self.lost, self.at = now, -99.0
        if self.lost_first is None:
            self.lost_first, self.reopened = self.lost, 0
        self.rejoining = True
        if box["button"]:
            self.last_new = now
        self.started, self.in_menu, self.mode_set, self.clicks, self.server = False, True, None, {}, {}
        if box["stay_out"]:
            return "kicked or logged in somewhere else, so it does not rejoin by itself. Roblox says: %s" % box["text"]
        if now - self.lost_first > 60 * self.cfg["mission"].get("rejoin_minutes", 30):
            return "no connection for %.0f minutes" % ((now - self.lost_first) / 60)
        if box["button"] is None:
            if now - self.last_new > 20 and self._reopen("there is no Reconnect button"):
                return "reopen"
            if now - self.last_new > 60:
                return "no Reconnect button in the box: %s" % box["text"]
            self.safety.sleep(.5)
        elif now - self.at >= (2, 10, 20, 40, 60)[min(self.rejoins, 4)]:
            if self.rejoins >= RECONNECTS + 2 * self.reopened and self._reopen("Reconnect did not help %d times" % self.rejoins):
                return "reopen"
            self.rejoins += 1
            self.log.info("menu: %s (try %d)", box["text"], self.rejoins)
            self._click("Reconnect", box["button"], 2, sure=True)
        else:
            self.safety.sleep(.5)
        return None

    def _reopen(self, why):
        """Should the game be closed and opened again?"""
        if not rejoin.possible():
            return False
        if not rejoin.online():
            self.log.info("menu: %s, but the internet is gone, so it goes on waiting", why)
            return False
        if capture.IS_WINDOWS and not capture.roblox_in_front(self.inp.capture.hwnd):
            raise RobloxNotInFront()        # you are doing something else right now
        self.log.warning("menu: %s -> closing Roblox and opening the game again", why)
        self.reopened += 1
        return True

    def on_end(self, frame):
        if time.monotonic() - self.at > 6:  # the way to the lobby takes a few seconds
            self._click("LEAVE", vision.end_point(frame, vision.LEAVE_POINT), .5, sure=True)
            self.expect = "loading"
        else:
            self.safety.sleep(.3)

    def on_dialog(self, frame):
        """YES only to leave the mission, NO to everything else (tutorial, trade server, ...)."""
        y = dialog(frame)
        words = self._read(frame, [.36, .38, .28, y - .02 - .38])
        self.log.info("menu: question: %s", " ".join(words))
        yes = not self.in_menu and any(_like(k, w) for k in ("LEAVE", "LOBBY", "MENU") for w in words if len(w) > 3)
        self._click("YES" if yes else "NO", (.5473 if yes else .4527, y))

    def on_slots(self, frame):
        what = "SLOT " + self.cfg["mission"].get("rejoin_slot", "A")
        x, y = self.slot
        if self.clicks.get("SELECT under " + what, 0) == 2 and what not in self.clicks:     # nothing happens: maybe the card first
            self._click(what, (x, y - .13), .8)
        self._click("SELECT under " + what, (x, y), 2)

    def _private(self, frame):
        """On the title screen: a code for a private server first. The code only counts after a click into
        its field and one out of it, then the choice LOBBY / TRADE comes by itself (the player, 2026-12-31). True = go on with
        PLAY: we were there already, or it does not work."""
        tried = self.server
        if tried.get("done"):
            return True
        if time.monotonic() < tried.get("until", 0):        # the code was just entered: LOBBY / TRADE should come now
            return self.safety.sleep(.2)
        found = private.button(frame)
        if found and tried.get("GENERATE") and private.code_there(frame, found):
            if tried.get("entered", 0) >= 2:
                self.log.info("menu: private server: LOBBY / TRADE does not come by itself, so PLAY")
                tried["done"] = True
                return False
            self.log.info("menu: private server: the code is there")
            log.save_frame(frame, "private_server", ext="jpg", keep=4)
            self._click("the code", private.field(frame, found), .5)
            if self.hidden:
                return False
            self._click("out of the code", private.EMPTY, .3)
            if self.hidden:     # the next time around both clicks are made again
                return False
            tried["entered"] = tried.get("entered", 0) + 1
            tried["until"] = self.last_new = time.monotonic()
            tried["until"] += 8
            self.expect = "server"
            return False
        what = "GENERATE" if found else "CODES"
        if tried.get(what, 0) >= 3:
            self.log.warning("menu: private server: %s", "no code appeared" if found else "the panel VIP SERVERS does not open")
            log.save_frame(frame, "fail_private_server", ext="jpg", keep=4)
            tried["done"] = True
            self._click("an empty spot", private.EMPTY, .8)
            return False
        self._click(what, found[:2] if found else private.TITLE_CODES, 0)
        if self.hidden:         # a notification covers it: nothing was pressed
            return False
        tried[what] = tried.get(what, 0) + 1
        end, last = time.monotonic() + (8 if found else 3), None
        while time.monotonic() < end:       # the fire in the background never stands still, so only the panel is looked at
            self.safety.sleep(.1)
            now = self.inp.capture.grab()
            at = private.button(now) if now is not None else None
            if at and (not found or private.code_there(now, at)):
                if last and max(abs(a - b) for a, b in zip(at, last)) < .002:
                    break
                last = at
            else:
                last = None
        self.last_new = time.monotonic()
        return False

    def on_title(self, frame):
        if self.cfg["mission"].get("private_server", False) and not self._private(frame):
            return
        self._click("PLAY on the title screen", TITLE_PLAY)

    def on_server(self, frame):
        self.server["done"] = True
        self._click("LOBBY", LOBBY_CARD, 4)

    def _play_spot(self, *spots):
        """The first of these places on PLAY that nothing covers."""
        return next((p for p in spots if not self.inp.covered(*p)), spots[0])

    def on_lobby(self, frame):
        self.mode_set, self.rejoining = None, False
        light = _light(frame, PLAY_AREA)
        self._click("PLAY", self._play_spot(PLAY, *PLAY_SPOTS), until=lambda f: _light(f, PLAY_AREA) < .75 * light)      # behind the open panel it is darker
        self.expect = "cards"

    def on_daily(self, frame):
        """The Daily Rewards lie over the lobby: close them, then PLAY is there."""
        self._click("X of the Daily Rewards", close_button(frame), until=lambda f: close_button(f) is None)

    def on_notice(self, frame):
        """"This modifier cannot be disabled!" It goes away by itself."""
        self.modifiers.refused()
        self.safety.sleep(.4)

    def on_tab(self, frame):
        """The tabs are there, but PLAY could not be read (2026-12-29: 27 clicks on GEAR UP, which was open already). After
        joining and after LEAVE the lobby always opens on GEAR UP, so PLAY is pressed at its place, seen or not. Mostly a
        notification of Windows covers it, so at its left end first."""
        self.mode_set = None
        light = _light(frame, TABS_AREA)
        first = self.clicks.get("PLAY, not seen", 0) % 3 < 2       # the middle too, in case the end takes no click
        spot = self._play_spot(*(PLAY_SPOTS if first else (PLAY, *PLAY_SPOTS)))
        self._click("PLAY, not seen", spot, until=lambda f: _light(f, TABS_AREA) < .75 * light)    # behind the open panel they are darker
        self.expect = "cards"

    def on_roblox(self, frame):
        self.inp.tap("esc")
        self.safety.sleep(1)

    def on_cards(self, frame):
        if self.raid:
            self._click("RAIDS", RAIDS, until=self._other_page())
        else:
            self._click("MISSIONS", MISSIONS, until=self._other_page())

    def on_modifiers(self, frame):
        if self.modifiers.step(frame):
            self._click("BACK", MODIFIERS, until=self._other_page("modifiers"))

    def _unread(self, what):
        """Something could not be read: look again a few times. True = still not, give up on it."""
        self.unread += 1
        if self.unread <= 8:
            self.safety.sleep(.2)
            return False
        self.log.info("menu: can't read the %s", what)
        self.unread = 0
        return True

    def on_raid(self, frame):
        """The same page as for a mission, only without OBJECTIVES."""
        if not self.raid:
            return self._click("BACK", (PAGES["raid"][0], ROW))
        self.mode_set = self.cfg["mission"]["map"]
        self._choose(frame, CREATE_RAID)

    def on_difficulty(self, frame):
        if self.raid:
            return self._click("BACK", (PAGES["difficulty"][0], ROW))
        self._choose(frame, CREATE)

    def _choose(self, frame, create):
        m = self.cfg["mission"]
        shown, level = self._titles(frame, ("map", MAP_NAME, self._map_names()), ("level", LEVEL_NAME, DIFFICULTIES))
        if shown != m["map"]:
            if shown or self._unread("map"):
                self.mode_set = None
                self._click("map " + m["map"], self._map_point(frame), until=changed(MAP_NAME, frame))
            return
        if self.mode_set != m["map"] and self.mode_seen.get((m["map"], m["mode"]), 0) < 2:
            return self._click("OBJECTIVES", OBJECTIVES, until=self._other_page("difficulty"))
        want = m.get("difficulty", "")
        if want in DIFFICULTIES:
            shown = level
            if shown is None:
                if self._unread("difficulty"):
                    self._click("difficulty: one down", ARROWS[-1], .6, until=changed(LEVEL_NAME, frame))
                return
            if shown != want:
                way = 1 if DIFFICULTIES.index(shown) < DIFFICULTIES.index(want) else -1
                return self._click("difficulty is %s, %s" % (shown, "up" if way > 0 else "down"), ARROWS[way], .6,
                                   until=changed(LEVEL_NAME, frame))
        rewards_on = lambda f: vision._gold(f, REWARDS_ON).astype(bool).mean() >= .5
        if m.get("menu_rewards", True) and not rewards_on(frame) and self.clicks.get("REWARDS", 0) < 2:
            return self._click("REWARDS", REWARDS, .8, until=rewards_on)
        self.modifiers.begin()      # a new room
        self._click("CREATE (%s, %s, %s)" % (m["map"], m["mode"], want or "difficulty as it is"), create, 1.5,
                    until=self._other_page(self.seen))

    def _map_point(self, frame):
        """Where to click for the map: the one with its name over it, else its usual place in the list."""
        want = self.cfg["mission"]["map"]
        places = list(self.maps.values())
        there = self._titles(frame, *(("spot", [x - .065, y - .068, .13, .036], tuple(self.maps)) for x, y in places))
        return next((p for p, name in zip(places, there) if name == want), None) or self.maps.get(want) or places[0]

    def on_mode(self, frame):
        """The game modes of this map: the chosen one is bright, the others are grey."""
        m = self.cfg["mission"]
        spots = [[x - .056, .4, .112, .04] for x in CARDS]
        names = self._titles(frame, *(("mode", s, (m["mode"], "SKIRMISH", "ESCORT", "BREACH", "RANDOM")) for s in spots))
        light = [float(np.percentile(vision.crop(frame, s).max(axis=2), 99)) for s in spots]
        if m["mode"] in names:
            at = names.index(m["mode"])
        elif not self._unread("game modes"):
            return
        else:
            at = {"SKIRMISH": 0, "RANDOM": 2}.get(m["mode"], 1)
        if light[at] > 215 and light[at] >= max(light) - 5 and sorted(light)[1] < light[at] - 25:
            self.mode_set = m["map"]
            if not any(what.startswith("game mode") for what in self.clicks):
                self.mode_seen[m["map"], m["mode"]] = self.mode_seen.get((m["map"], m["mode"]), 0) + 1
            return self._click("%s is chosen, BACK" % m["mode"], MODE_BACK, until=self._other_page("mode"))
        self._click("game mode " + m["mode"], (CARDS[at], .6), until=changed([.24, .4, .35, .04], frame))

    def on_room(self, frame):
        m = self.cfg["mission"]
        if self.started:  # pressed already, it fades out
            if time.monotonic() - self.at > 3:
                self._click("START", START, .5)
            else:
                self.safety.sleep(.3)
            return
        shown, level = self._titles(frame, ("room map", [.3, .275, .4, .055], self._map_names()),
                                    ("room level", [.4, .345, .2, .045], DIFFICULTIES))
        if None in (shown, level) and not self._unread("room"):
            return
        want = m.get("difficulty", "")
        if shown not in (None, m["map"]) or want in DIFFICULTIES and level not in (None, want):
            self.log.warning("menu: this is %s %s, not what we want -> out again", shown, level)
            self.mode_set = None
            self._forget()
            return self._click("LEAVE this room", LEAVE_ROOM)
        if modifiers.wanted(self.cfg) is not None and not self.modifiers.done:
            if self.modifiers.opened and time.monotonic() - self.at < 4:   # it needs a moment to open
                return self.safety.sleep(.2)
            if self.modifiers.opened < 4:
                self.modifiers.opened += 1
                return self._click("MODIFIERS", MODIFIERS, until=self._other_page("room"))
            self.log.warning("menu: the list of modifiers does not open -> going on without")
            self.modifiers.done = True
        self.made = modifiers.chosen(self.cfg)
        self._click("START (%s, %s)" % (shown or "?", level or "?"), START, .5)
        self.started = True
