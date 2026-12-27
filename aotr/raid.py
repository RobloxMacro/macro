"""The fight of a raid against big titans, one after the other (Female Titan, recording of 2026-12-27 15:38):
skip the cutscene -> moves 3, 4 and 5 on the gear -> turn to the red skull that the game draws on the boss -> boost to it ->
1 = titan form -> the moves 1 and 2 whenever they are ready, move 3 only when the boss is down to 60 %, and in between punch as
fast as it goes. After the next cutscene 4 (out of the titan form) and 1 (into it again), so that its time starts anew. After
the last boss the two chests: OPEN, OPEN, FINISH. Then the runner presses RETRY like after a mission.
It looks at every picture what is there and does not count seconds, so it finds its way again when something goes wrong."""
import math
import threading
import time

import cv2

from . import boss, log, vision
from .calibrate import focal
from .combat import Combat
from .inputs import RobloxNotInFront
from .safety import EmergencyStop

KNOWN = .6          # a form has to be seen this long before it is believed: flashes and chests look like bars for a moment
PRESS_EVERY = .12   # a move is pressed this often until its slot shows the cooldown ...
PRESS_FOR = 1.8     # ... but not longer than this (3 s for the transformation, which takes a while to begin)
CHEST_TRIES = 3     # clicks on the same OPEN


class Puncher:
    """Clicks the left mouse button on its own, so that it stays fast while the pictures are looked at."""

    def __init__(self, inp, safety, down=.02, up=.025):
        self.inp, self.safety, self.down, self.up = inp, safety, down, up
        self._on = threading.Event()
        self._idle = threading.Event()
        self._idle.set()
        self._thread = None
        self.count = 0

    def on(self):
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        self._on.set()

    def off(self):
        """Returns when the button is up."""
        self._on.clear()
        self._idle.wait(.2)

    def _run(self):
        while not self.safety.stop_event.is_set():
            if not self._on.wait(.25):
                continue
            self._idle.clear()
            try:
                while self._on.is_set():
                    self.inp.tap("mouse_left", hold=self.down)
                    self.count += 1
                    time.sleep(self.up)
            except (EmergencyStop, RobloxNotInFront):   # the main thread notices it too and says so
                self._on.clear()
            finally:
                self._idle.set()


class Raid(Combat):
    def __init__(self, cfg, inp, safety):
        self.puncher = Puncher(inp, safety)
        super().__init__(cfg, inp, safety)

    def reset(self):
        self.puncher.off()
        super().reset()
        c = self.c
        self._buffs = [str(k) for k in c.get("raid_first_moves", ["3", "4", "5"])]     # still to be pressed on the gear
        self.wave = 1
        self.looting = False        # the chests are there: the fight is over
        self._chest = {"clicks": {}, "at": -99.0, "since": None, "finish": 0}
        self._boss = None, -99.0    # health of the boss, and when it was read
        self._mark, self._hit_at = 1.0, -99.0   # his health when it last fell, and when that was
        self._fought = False        # the boss was there in this raid
        self._cutscene = False      # a cutscene is running or was just skipped
        self._form_seen = None      # another form than the believed one: (which, since when)
        self._skull = None          # (x, y, size) of the last picture it was on
        self._skull_at = -99.0
        self._scan = None           # looking around for it: {step, at}
        self._press = None          # the move that is being pressed: {key, since, at, tries, gone}
        self._rest = {}             # moves that did not go off: not again before that time
        self._move_done = -99.0     # when the last move went off
        self._out_due = False       # leave the titan form and transform again (once, after the first boss)
        self._again = False         # ... we are out of it: transform right here
        self._again_at = -99.0
        self._out_at = None         # when the move that leaves the titan form went off
        self._shift_at = None       # when the transformation began
        self._going = None          # on the way to the boss on the gear since then
        self._last_boost = -99.0
        self._last_turn = None      # (where the skull was, how far we turned) to see if the camera follows
        self._stubborn = 0          # turns in a row that did nothing
        self._lock_at = -99.0

    def _stop_moving(self):
        self.puncher.off()
        super()._stop_moving()

    def skip_cutscene(self, frame):
        now = time.monotonic()
        if not vision.skip_prompt(frame):
            return
        if self._fought:
            self._cutscene = True
        if now - self._skipped_at > .5:
            if now - self._skipped_at > 4:
                self.log.info("skipping the cutscene")
            self._skipped_at = now
            self.inp.tap(self.k.get("skip_cutscene", "e"), hold=.05)

    # -- one tick --------------------------------------------------------------
    def _tick(self, frame):
        now = time.monotonic()
        self.last_hud = hud = self.read_hud(frame)
        self.last_titans = 0
        health = boss.health(frame)
        hud["boss"] = health
        if health is None and self._chests(frame, now):
            return "chests"
        if health is not None:
            if health < self._mark - .004:
                self._hit_at = now
            if health < self._mark - .004 or health > self._mark:
                self._mark = health
            self._boss = health, now
            self.looting = False
        form = self._known_form(vision.player_form(frame, self.cfg), now)
        if form is None or not self._fought and health is None:
            self._stop_moving()
            self.safety.progress()
            self.skip_cutscene(frame)
            self._press = None
            self.safety.sleep(.05)
            return "no_hud"
        if not self._fought:
            self._fought = True
            self.log.info("the boss has %.0f %% health", 100 * health)
            if health < .97 or form == "titan":     # START in the middle of a raid
                self._buffs = []
        if self._cutscene and health is not None:
            self._next_boss(frame, health)
        return self._as_titan(frame, now) if form == "titan" else self._on_gear(frame, now)

    def _known_form(self, form, now):
        """The form we are in. Another one counts only when it stays: None = no bars (cutscene, black, explosion)."""
        if form is None:
            self._form_seen = None
            return None
        if form == self.form:
            self._form_seen = None
            return form
        if self._form_seen is None or self._form_seen[0] != form:
            self._form_seen = form, now
        if now - self._form_seen[1] < KNOWN:
            return self.form
        self.log.info("now %s", "in titan form" if form == "titan" else "back on the gear")
        self.form, self._form_seen = form, None
        self._stop_moving()
        self._press = self._scan = self._last_turn = None
        self._pitch = 0.0       # the game turned the camera meanwhile
        self._shifted = self._shifted or form == "titan"
        self._going = None
        if form == "titan":
            self._shift_at, self._again = None, False
        else:
            self._again, self._again_at = self._out_at is not None, now
            self._out_at, self._out_due = None, False
        return form

    def _next_boss(self, frame, health):
        """The bars are back after a cutscene."""
        self._cutscene = False
        self.wave += 1
        self._scan = self._last_turn = self._press = None
        self._pitch = 0.0
        self.log.info("next part of the raid (%d), the boss has %.0f %% health", self.wave, 100 * health)
        log.save_frame(frame, "raid_part%d" % self.wave, ext="jpg", keep=6)
        if not self.c.get("raid_transform_again_at", 2) or self.form != "titan":
            return
        name = self._name(frame)    # the second boss, also when START was pressed in the middle of the raid
        self._out_due = self.wave == self.c["raid_transform_again_at"] if name is None else name == "ATTACK"

    def _name(self, frame):
        """FEMALE or ATTACK (Eren, the second boss): whose bar it is, or None = not readable."""
        reader = self.kills.reader
        for words in reader.word_passes(frame, [.36, .012, .28, .04]) if reader else ():
            for name in ("FEMALE", "ATTACK"):
                if any(name in w or vision._close(name, w) for w, _, _ in words):
                    return name
        return None

    # -- moves -----------------------------------------------------------------
    def _ready(self, frame, key):
        return time.monotonic() >= self._rest.get(key, -99.0) and vision.skill_ready(frame, self.cfg, int(key))

    def _pressing(self, frame, now):
        """A move is being pressed: again and again until its slot is on cooldown. None = nothing to do, "on" = not yet,
        else the key that went off (or "" when it did not)."""
        p = self._press
        if p is None:
            return None
        if vision.skill_ready(frame, self.cfg, int(p["key"])):
            p["gone"] = 0
        else:
            p["gone"] += 1
            if p["gone"] >= 2 and not p["tries"]:       # it was on cooldown already
                self._press = None
                return ""
            if p["gone"] >= 2:
                self._press, self._move_done = None, now
                self._shots["skills"] += 1
                self.log.info("%s: move %s went off (pressed %d times), the boss has %s", "titan" if self.form == "titan" else "gear",
                              p["key"], p["tries"], "?" if self._boss[0] is None else "%.0f %%" % (100 * self._boss[0]))
                return p["key"]
            return "on"
        if now - p["since"] > (3 if p["key"] == self.k["shift_skill"] and self.form == "gear" else PRESS_FOR):
            self._press, self._rest[p["key"]] = None, now + 2
            self.log.info("  move %s does not go off", p["key"])
            return ""
        if now - p["at"] >= PRESS_EVERY:
            p["at"], p["tries"] = now, p["tries"] + 1
            self.inp.tap(p["key"], hold=.04)
        return "on"

    def _begin(self, key, now):
        self.puncher.off()
        self._press = {"key": key, "since": now, "at": -99.0, "tries": 0, "gone": 0}

    def _left(self, now):
        return self._boss[0] if now - self._boss[1] < 3 else None

    def _next_move(self, frame, now):
        """Which move of the titan form is due, or None."""
        if now - self._move_done < self.c.get("raid_move_gap", .8):
            return None
        for key in self.c.get("raid_moves", ["1", "2"]):
            if self._ready(frame, str(key)):
                return str(key)
        late, left = str(self.c.get("raid_late_move", "3")), self._left(now)
        if late and left is not None and left <= self.c.get("raid_late_at", .6) and self._ready(frame, late):
            return late
        return None

    # -- the skull ---------------------------------------------------------------
    def _look(self, frame, now):
        """The skull on this picture, else None. Also checks that the camera followed the last turn."""
        near = self._skull[:2] if self._skull and now - self._skull_at < .5 else None
        found = boss.skull(frame, near)
        if found is None:
            return None
        if self._last_turn:
            before, turned = self._last_turn
            moved = (before - found[0]) * frame.shape[1]
            self._stubborn = self._stubborn + 1 if moved / turned < .1 else 0
            self._last_turn = None
            self._not_following(5, now)
        self._skull, self._skull_at, self._scan = found, now, None
        self.last_titans = 1
        return found

    def _not_following(self, times, now):
        """The camera did not turn that many times in a row: shift lock is off."""
        if self._stubborn >= times and now - self._lock_at > 6:
            self.log.info("the camera does not follow the mouse -> pressing the shift lock key")
            self._lock_at, self._stubborn = now, 0
            self.inp.tap(self.k["lock"])

    def _face(self, frame, x, y, gain, slack, tilt=True):
        """Turn towards that point. slack = degrees that do not matter. Returns how far off it was, in degrees."""
        H, W = frame.shape[:2]
        f = focal(H)
        right, down = math.atan((x - .5) * W / f), math.atan((y - .5) * H / f) if tilt else 0.0
        off = math.degrees(max(abs(right), abs(down)))
        right = gain * right if abs(math.degrees(right)) > slack else 0.0
        down = gain * down if abs(math.degrees(down)) > slack else 0.0
        if right or down:
            self._turn(right, down, f)
            if abs(right * f) > 200:        # small turns get lost in what the boss does himself
                self._last_turn = x, right * f
        return off

    def _search(self, frame, now):
        """The skull is not on the screen: look all around, first a bit down, then further down, then level."""
        s = self._scan
        if s is None:
            self.puncher.off()
            self._stop_moving()
            self._last_turn = None
            s = self._scan = {"step": 0, "at": -99.0, "view": None}
            self._stubborn = 0
            self.log.info("looking for the skull of the boss")
        if now - s["at"] < .15:
            return "search"
        # the upper half of the picture, without our own character and the bars: did the last turn change it?
        view = cv2.GaussianBlur(cv2.resize(frame[170:700:4, 128:2040:4], (120, 34), interpolation=cv2.INTER_AREA), (3, 3), 0)
        if s["view"] is not None:
            self._stubborn = self._stubborn + 1 if float(cv2.absdiff(view, s["view"]).mean()) < 4 else 0
            self._not_following(6, now)
        s["view"] = view
        step, tilt = s["step"] % 21, 0
        if step % 7 == 0:       # a new height
            if step == 0:
                tilt = 18
            else:
                self._camera_down()
                tilt = -45 if step == 7 else -75
            self._turn(0, math.radians(tilt))
        else:
            self._turn(math.radians(-52), 0)    # to the left first: that is where the first boss stands
        s["step"], s["at"] = s["step"] + 1, time.monotonic()
        if s["step"] == 21:
            log.save_frame(frame, "raid_no_skull", ext="jpg", keep=10)
            self.log.info("  no skull anywhere, looking around once more")
        return "search"

    # -- on the gear -----------------------------------------------------------------
    def _on_gear(self, frame, now):
        self.puncher.off()
        shift = self.k["shift_skill"]
        said = self._pressing(frame, now)
        if said == "on":
            return "shift" if self._press["key"] == shift else "skill"
        if said == shift:
            self._shift_at, self._shift_tries = now, self._shift_tries + 1
        if said is not None:
            return "skill"
        if self._shift_at is not None:
            if now - self._shift_at < 14 or not vision.skill_ready(frame, self.cfg, int(shift)):
                if now - self._shift_at < 30:
                    self._stop_moving()
                    self.safety.sleep(.05)
                    return "shifting"
            self.log.info("no titan form after %.0f s -> once more", now - self._shift_at)
            self._shift_at = None
        if self._buffs:
            if now - self._move_done < self.c.get("raid_first_gap", 1.6):
                self.safety.sleep(.03)
                return "skill"
            key = self._buffs.pop(0)
            if self._ready(frame, key):
                self._begin(key, now)
            return "skill"
        if self._again:     # just out of the titan form: into it again right here
            if self._ready(frame, shift):
                self._begin(shift, now)
                return "shift"
            self._again = now - self._again_at < 3      # it is not ready yet: to the boss meanwhile
            if self._again:
                return "shift"
        return self._to_the_boss(frame, now)

    def _to_the_boss(self, frame, now):
        """Look at the skull, boost there, and transform right in front of him."""
        c, shift = self.c, self.k["shift_skill"]
        self._going = self._going or now
        late = now - self._going > c.get("raid_reach_seconds", 14)
        there = self._look(frame, now)
        if there is None and now - self._skull_at < .4:
            self.safety.sleep(.02)
            return "fly"
        if there and there[2] >= c.get("raid_close_gear", .63) or late:
            if self._ready(frame, shift):
                self.log.info("%s -> transforming", "in front of the boss" if there and not late else "not at the boss, but this takes too long")
                self._going = now
                self._begin(shift, now)
                return "shift"
        if there is None:
            return self._search(frame, now)
        x, y, size = there
        off = self._face(frame, x, y, .8, 1.0)
        if size >= c.get("raid_close_gear", .63):   # the titan form is not ready yet
            super()._stop_moving()
            self.puncher.on()
            return "wait"
        self._walk()
        if off < 5 and now - self._last_boost > 1.2 and vision.boost_ready(frame):
            self._last_boost = now
            self.log.info("boost to the boss")
            self.inp.tap(self.k["boost"], hold=.05)
            self.safety.sleep(c.get("double_tap_gap", .08))
            self.inp.tap(self.k["boost"], hold=.05)
            return "boost"
        return "fly"

    # -- as a titan ------------------------------------------------------------------
    def _as_titan(self, frame, now):
        c = self.c
        out = str(c.get("raid_out_move", "4"))
        said = self._pressing(frame, now)
        if said == "on":
            there = self._look(frame, now)
            if there:
                self._face(frame, there[0], there[1], .6, 5, tilt=False)
            return "titan_attack"
        if said == out and self._out_due:
            self._out_due, self._out_at = False, now
            self.log.info("leaving the titan form, to transform again")
        if self._out_at is not None:
            if now - self._out_at < 6:
                self._stop_moving()
                self.safety.sleep(.03)
                return "shifting"
            self.log.info("  still a titan -> going on like this")
            self._out_at = None
        if self._out_due and self._ready(frame, out):
            self._begin(out, now)
            return "titan_attack"

        there = self._look(frame, now)
        if there is None and now - self._skull_at > 1.0:
            return self._search(frame, now)
        if there:
            x, y, size = there
            self._face(frame, x, y, .6, 5, tilt=False)
            if y < .22 or y > .79:      # keep it in the picture, but the camera stays behind us
                self._turn(0, .5 * math.atan((y - .5) * frame.shape[0] / focal(frame.shape[0])))
        else:
            size = self._skull[2]
        # the skull tells only roughly how far away he is: as long as the punches do nothing, closer
        if size < c.get("raid_close_titan", .68) or size < .95 and now - self._hit_at > 2:
            self._walk()
        elif self.k["forward"] in self.inp.held:
            self.inp.up(self.k["forward"])
        if size >= c.get("raid_reach_titan", .6):
            near = size >= c.get("raid_close_titan", .68) or now - self._hit_at < 1.5
            key = self._next_move(frame, now) if near else None
            if key:
                self._begin(key, now)
                return "titan_attack"
            self.puncher.on()
            return "titan_attack"
        self.puncher.off()
        return "aim"

    # -- the chests ------------------------------------------------------------------
    def _chests(self, frame, now):
        """After the last boss: OPEN both, wait for what is inside, FINISH. True = we are at the chests."""
        seen, s = boss.chest_buttons(frame), self._chest
        if seen is None:
            s["since"] = None
            if self.looting:
                self.safety.progress()
                self.safety.sleep(.1)
            return self.looting
        s["since"] = s["since"] or now
        if not self.looting:
            if now - s["since"] < .3:       # not in a flash that only looks like it
                return False
            self.looting = True
            self._stop_moving()
            self.log.info("the raid is over: opening the chests")
            log.save_frame(frame, "raid_chests", ext="jpg", keep=6)
        self.safety.progress()
        opens, finish = seen
        if now - s["since"] < .4 or now - s["at"] < 1.2:       # the buttons still fade in, or the click needs a moment
            self.safety.sleep(.05)
            return True
        for x, y in opens:
            side = "left" if x < .5 else "right"
            if s["clicks"].get(side, 0) < CHEST_TRIES:
                s["clicks"][side] = s["clicks"].get(side, 0) + 1
                self._click("OPEN, the chest on the %s" % side, (x, y))
                return True
        if now - s["since"] > 1.2:
            s["finish"] += 1
            self._click("FINISH", finish)
        return True

    def _click(self, what, point):
        self.log.info("chests: %s", what)
        if self.inp.click_at(*point, sure=True) is False:
            self.log.info("shift lock holds the cursor in the middle -> switching it off for the click")
            self.inp.tap(self.k["lock"])
            self.safety.sleep(.3)
            self.inp.click_at(*point)
        self.safety.sleep(.1)
        self.inp.point_at(.5, .12)      # a button is dark while the cursor is on it
        self._chest["at"] = time.monotonic()
