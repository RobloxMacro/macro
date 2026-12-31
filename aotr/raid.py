"""The fight of a raid against big titans, one after the other (Female Titan, recording of 2026-12-27 15:38):
skip the cutscene -> moves 3 and 4 on the gear at once -> 3 s forward, wherever the boss is -> 1 = titan form -> half a second back, so that we don't stand on top of him -> move 5 once, the moves 1 and 2 whenever they are ready,
move 3 only when WE are down to 60 % health (it heals), and in between punch as fast as it goes. After the next cutscene 4 (out
of the titan form) and 1 (into it again), so that its time starts anew: the game only allows that with 60 % of the shift bar, and
in titan form the bar runs down by 1 % a second, so everything before it has to be quick. After the last boss the chests: OPEN,
FINISH. Then the runner presses RETRY like after a mission, and it looks the same when we die.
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
AHEAD = .8          # after a cutscene the boss stands in front of us: this long only forward before looking around
RING = 5            # looks for one time all around (the picture is about 100 degrees wide)
QUICK = .2          # ... but only this long when we changed it ourselves
GONE = .5           # the bars are away this long without a transformation: a cutscene
PRESS_EVERY = .06   # a move is pressed this often until its slot shows the cooldown ...
PRESS_FOR = 1.8     # ... but not longer than this (3 s for the transformation, which takes a while to begin)
CHEST_TRIES = {"left": 3, "right": 2}       # clicks on the same OPEN. The one on the right does nothing without a key
NEAR = 100          # the number under the crosshair with the boss right in front of us: 50 to 100 (recording of 2026-12-27)
FAR = 120           # ... from here on it is something behind him or the ground before him
SURE = .65          # a number has to fit this well. Of 73 such readings none was on the wrong side of NEAR and FAR
LATE_FOR = 4        # the healing move is pressed for up to this long: while the boss holds us down the game takes no move at all
LOW_FOR = 1.5       # the shift bar has to be too low for this long, not only in a flash


class Puncher:
    """Clicks the left mouse button (or presses another key) on its own, so that it stays fast while the pictures are looked at."""

    def __init__(self, inp, safety, down=.02, up=.025, key="mouse_left"):
        self.inp, self.safety, self.down, self.up, self.key = inp, safety, down, up, key
        self._on = threading.Event()
        self._idle = threading.Event()
        self._idle.set()
        self._thread = None
        self.count = 0

    @property
    def active(self):
        return self._on.is_set()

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
                    self.inp.tap(self.key, hold=self.down)
                    self.count += 1
                    time.sleep(self.up)
            except (EmergencyStop, RobloxNotInFront):   # the main thread notices it too and says so
                self._on.clear()
            finally:
                self._idle.set()


class Raid(Combat):
    def __init__(self, cfg, inp, safety):
        self.puncher = Puncher(inp, safety)
        self.skipper = Puncher(inp, safety, .025, .03, cfg["keys"].get("skip_cutscene", "e"))
        super().__init__(cfg, inp, safety)

    def reset(self):
        self.puncher.off()
        self.skipper.off()
        super().reset()
        c = self.c
        self._buffs = [str(k) for k in c.get("raid_first_moves", ["3", "4"])]     # still to be pressed on the gear
        self._buffs_at, self._buffed = None, set()      # since when, and which of them were pressed
        self._midway = False        # START was pressed in the middle of a raid
        self.fresh = False          # the raid was just loaded (set by the runner): then it can't be the middle of one
        self._once = []             # moves for once per transformation that are still to be pressed
        self._once_tries = 0        # how often one of them did not go off
        self._back = None           # just transformed: S is held since then
        self._tick_at, self._pace = None, .1    # when the last tick was, and how long one takes (a slow PC: .3 s and more)
        self._weak = 0              # pictures in a row with little health
        self._gone_at = None        # the bars are away since then
        self.wave = 1
        self.looting = False        # the chests are there: the fight is over
        self._chest = {"clicks": {}, "at": -99.0, "since": None, "finish": 0}
        self._boss = None, -99.0    # health of the boss, and when it was read
        self._number = None, -99.0      # the number under the crosshair, and when it was read
        self._far = 0               # looks in a row that said: he is out of reach
        self._far_at = None         # ... and since when
        self._told_far = -99.0
        self._mark, self._hit_at = 1.0, -99.0   # his health when it last fell, and when that was
        self._fought = False        # the boss was there in this raid
        self._cutscene = False      # a cutscene is running or was just skipped
        self._form_seen = None      # another form than the believed one: (which, since when)
        self._skull = None          # (x, y, size) of the last picture it was on
        self._sign = None           # what told where he is: "skull" or "marker"
        self._ahead_until = -99.0   # just after a cutscene: he is in front of us
        self._advance_at = None     # forward since then, before the first transformation
        self._advanced = False      # ... that is done
        self._skull_at = -99.0
        self._scan = None           # looking around for it: {step, at}
        self._press = None          # the move that is being pressed: {key, since, at, tries, gone}
        self._rest = {}             # moves that did not go off: not again before that time
        self._move_done = -99.0     # when the last move went off
        self.hopeless = None        # why this raid is not worth going on with: the runner joins the game anew then
        self._bar_low = None        # the shift bar is too low since then, None = it was high enough or not seen as a titan yet
        self._bar_fine = False      # ... it was high enough in this raid
        self._out_due = None        # leave the titan form and transform again (once, after the first boss): due since then
        self._again = False         # ... we are out of it: transform right here
        self._again_at = -99.0
        self._out_at = None         # when the move that leaves the titan form went off
        self._shift_at = None       # when the transformation began
        self._going = None          # on the way to the boss on the gear since then
        self._last_boost = -99.0
        self._last_turn = None      # (where the skull was, how far we turned) to see if the camera follows
        self._stubborn = 0          # turns in a row that did nothing
        self._lock_at = -99.0

    def away(self):
        """How many seconds the bars are gone: a cutscene, an explosion, or we are not in the raid any more."""
        return time.monotonic() - self._gone_at if self._gone_at else 0

    def _stop_moving(self):
        self.puncher.off()
        if self.k["back_swerve"] in self.inp.held:
            self.inp.up(self.k["back_swerve"])
        super()._stop_moving()

    def skip_cutscene(self, frame, blind=False):
        """Presses E all the time, many times a second, until the bars are there. blind = also before SKIP is on the screen: it
        only fades in more than a second after the cutscene began."""
        now, prompt = time.monotonic(), vision.skip_prompt(frame)
        if not (prompt or blind) or vision.hud_visible(frame):
            self.skipper.off()
            return
        if prompt and self._fought:
            self._cutscene = True
        if prompt and now - self._skipped_at > 4:
            self.log.info("skipping the cutscene")
        if prompt:
            self._skipped_at = now
        self.skipper.on()

    @property
    def opening(self):
        """The moves right at the beginning are not done yet: nothing else may come before them."""
        return bool(self._buffs) and self.form == "gear"

    # -- one tick --------------------------------------------------------------
    def _tick(self, frame):
        now = time.monotonic()
        if self._tick_at:
            self._pace += .1 * (min(1.0, now - self._tick_at) - self._pace)
        self._tick_at = now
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
            self._gone_at = self._gone_at or now
            away = now - self._gone_at
            changing = self._shift_at is not None or self._out_at is not None or \
                self._press is not None and self.form == "gear"     # the explosion hides the bars too
            if self._fought and not changing and away > GONE:
                self._cutscene = True
            # not on the page with the chests, and not in a flash of a moment
            self.skip_cutscene(frame, self._fought and not changing and away > .1 and self._chest["since"] is None)
            if away > GONE:
                self._press = None
            self.safety.sleep(.05)
            return "no_hud"
        self.skipper.off()
        self._gone_at = None
        if not self._fought:
            self._fought = True
            self.log.info("the boss has %.0f %% health", 100 * health)
            # START in the middle of a raid. Not in a new one: its bar still fills up while it fades in and was read as 87 to
            # 93 % (3 of 193 raids on 2026-12-28), then the first moves were left out and the shift bar ran short
            if health < .97 and not self.fresh or form == "titan":
                self._buffs, self._midway = [], True
        if self._cutscene and health is not None:
            self._next_boss(frame, health)
        if form == "titan":
            self._watch_bar(now)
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
        if now - self._form_seen[1] < (KNOWN if self._shift_at is None and self._out_at is None else QUICK):
            return self.form
        self.log.info("now %s", "in titan form" if form == "titan" else "back on the gear")
        self.form, self._form_seen = form, None
        self._stop_moving()
        self._press = self._scan = self._last_turn = None
        self._pitch = 0.0       # the game turned the camera meanwhile
        self._shifted = self._shifted or form == "titan"
        self._going = None
        if form == "titan":
            if self._shift_at is not None:
                self._back = now
            self._shift_at, self._again, self._weak = None, False, 0
            self._once, self._once_tries = [str(k) for k in self.c.get("raid_once_moves", ["5"])], 0
        else:
            self._again, self._again_at = self._out_at is not None, now
            self._out_at = self._out_due = None
        return form

    def _next_boss(self, frame, health):
        """The bars are back after a cutscene."""
        self._cutscene = False
        self.wave += 1
        self._ahead_until = time.monotonic() + AHEAD
        self._scan = self._last_turn = self._press = None
        self._pitch = 0.0
        self.log.info("next part of the raid (%d), the boss has %.0f %% health", self.wave, 100 * health)
        log.save_frame(frame, "raid_part%d" % self.wave, ext="jpg", keep=6)
        if not self.c.get("raid_transform_again_at", 2) or self.form != "titan":
            return
        name = self._name(frame) if self._midway else None      # reading takes a second that the shift bar does not have
        if self.wave == self.c["raid_transform_again_at"] if name is None else name == "ATTACK":
            self._out_due = time.monotonic()

    def _name(self, frame):
        """FEMALE or ATTACK (Eren, the second boss): whose bar it is, or None = not readable."""
        reader = self.kills.reader
        for words in reader.word_passes(frame, [.36, .012, .28, .04]) if reader else ():
            for name in ("FEMALE", "ATTACK"):
                if any(name in w or vision._close(name, w) for w, _, _ in words):
                    return name
        return None

    def _watch_bar(self, now):
        """With less than raid_rejoin_below of the shift bar already at the first boss there is no second transformation: then
        the raid is started anew (the player, 2026-12-27: if and only if it is below 60 % and on the first wave)."""
        least, bar = self.c.get("raid_rejoin_below", .6), self.last_hud.get("shift")
        if not least or self.wave != 1 or self._midway or bar is None or bar < .05:      # 0 is read in a flash
            return
        if bar >= least:
            self._bar_fine, self._bar_low = True, None
        elif self._bar_fine:
            self._bar_low = self._bar_low or now
            if now - self._bar_low >= LOW_FOR and not self.hopeless:
                self.hopeless = "the shift bar is at %.0f %% and it is still the first wave" % (100 * bar)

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
                self.log.info("%s: move %s went off (pressed %d times), the boss has %s, we have %s", "titan" if self.form == "titan" else "gear",
                              p["key"], p["tries"], *("?" if v is None else "%.0f %%" % (100 * v) for v in (self._boss[0], self.last_hud.get("health"))))
                return p["key"]
            return "on"
        late = self.form == "titan" and p["key"] == self._late()
        if now - p["since"] > (3 if p["key"] == self.k["shift_skill"] and self.form == "gear" else LATE_FOR if late else PRESS_FOR):
            self._press, self._rest[p["key"]] = None, now + (.5 if late else 2)
            if late:
                log.save_frame(frame, "raid_no_heal", ext="jpg", keep=12)
            self.log.info("  move %s does not go off", p["key"])
            if p["key"] in self._once:
                self._once_tries += 1
                if self._once_tries >= 3:       # something is wrong with it, and nobody punches meanwhile
                    self._once.remove(p["key"])
                    self._once_tries = 0
            return ""
        if now - p["at"] >= PRESS_EVERY:
            p["at"], p["tries"] = now, p["tries"] + 1
            self.inp.tap(p["key"], hold=.03)
        return "on"

    def _begin(self, key, now):
        self.puncher.off()
        self._press = {"key": key, "since": now, "at": -99.0, "tries": 0, "gone": 0}

    def _late(self):
        """The move for when we have little health left: it heals."""
        return str(self.c.get("raid_late_move", "3"))

    def _heal_now(self, frame, now):
        """Little health: the healing move comes before the one that is being pressed. On 2026-12-28 another move took the first
        moment in which the game listened again, or we died before it was tried once more (5 of 9 lost raids)."""
        late, p = self._late(), self._press
        if late and self._weak >= 3 and p and not p["gone"] and p["key"] not in (late, str(self.c.get("raid_out_move", "4"))) \
                and self._ready(frame, late):
            self._begin(late, now)

    def _next_move(self, frame, now, near=True):
        """Which move of the titan form is due, or None. The first two kinds don't need the boss right in front of us."""
        late = self._late()
        if late and self._weak >= 3 and self._ready(frame, late):
            return late
        if now - self._move_done < self.c.get("raid_move_gap", .8):
            return None
        for key in self._once + ([str(k) for k in self.c.get("raid_moves", ["1", "2"])] if near else []):
            if self._ready(frame, key):
                return key
        return None

    # -- the skull ---------------------------------------------------------------
    def _look(self, frame, now):
        """(x, y, size) of the boss on this picture, else None: his skull, or the white diamond above him when the skull is
        hidden (behind our own bars, his arm, a flash). Also checks that the camera followed the last turn."""
        near = self._skull[:2] if self._skull and self._sign == "skull" and now - self._skull_at < .5 else None
        found, sign = boss.skull(frame, near), "skull"
        if found is None:
            found, sign = boss.marker(frame, self._scan is not None or not self._skull or self._skull[2] < .75), "marker"
            if found is None:
                return None
            x, y, width = found
            # as big as the skull would be. He is below the diamond: when that is low, he is below the picture
            found = x, .5 if y < .55 else .9, min(1.0, .45 + .0045 * width)
        if sign != self._sign:
            self._sign, self._last_turn = sign, None
        if self._scan:
            self.log.info("  found the boss by the %s after %.1f s", sign, now - self._scan["since"])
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
        """The boss is not on the screen: look all around, first a bit down, then further down, then level. To the side first
        where he was last."""
        s = self._scan
        if s is None:
            self.puncher.off()
            self._stop_moving()
            self._last_turn = None
            s = self._scan = {"step": 0, "at": -99.0, "view": None, "since": now, "side": 1 if self._skull and self._skull[0] > .5 else -1}
            log.save_frame(frame, "raid_lost", ext="jpg", keep=12)
            self._stubborn = 0
            self.log.info("looking for the skull of the boss")
        waited = now - s["at"]
        if waited < .1:
            return "search"
        # the upper half of the picture, without our own character and the bars: did the last turn change it?
        view = cv2.GaussianBlur(cv2.resize(frame[170:700:4, 128:2040:4], (120, 34), interpolation=cv2.INTER_AREA), (3, 3), 0)
        if s["view"] is not None:
            same = float(cv2.absdiff(view, s["view"]).mean()) < 4
            if same and waited < .35:       # on a slow PC the game has not turned yet: this is still the old picture
                return "search"
            self._stubborn = self._stubborn + 1 if same else 0
            self._not_following(6, now)
        s["view"] = view
        step = s["step"] % (3 * RING)
        if step % RING == 0:    # a new height, counted from as far down as it goes: after a fight nobody knows where we look
            self._camera_down()
            self.safety.sleep(.04)      # the game has to see both turns, not only their sum
            self._turn(0, math.radians((22, 50, 0)[step // RING]) - self._pitch)
        else:
            self._turn(math.radians(s["side"] * 360 / RING), 0)
        s["step"], s["at"] = s["step"] + 1, time.monotonic()
        if s["step"] == 3 * RING:
            log.save_frame(frame, "raid_no_skull", ext="jpg", keep=10)
            self.log.info("  no skull anywhere, looking around once more")
        return "search"

    # -- on the gear -----------------------------------------------------------------
    def _first_moves(self, frame, now):
        """All of them again and again, the first one that the game takes goes first. Done when each is on cooldown."""
        self._buffs_at = self._buffs_at or now
        for key in list(self._buffs):
            if vision.skill_ready(frame, self.cfg, int(key)):
                if now - self._buffs_at < self.c.get("raid_first_seconds", 5):
                    self.inp.tap(key, hold=.025)
                    self._buffed.add(key)
                    continue
                self.log.info("  move %s does not go off", key)
            elif key in self._buffed:
                self.log.info("gear: move %s went off, %.1f s after the start", key, now - self._buffs_at)
                self._shots["skills"] += 1
            self._buffs.remove(key)
            self._move_done = now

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
            self._first_moves(frame, now)
            return "skill"
        if self._again:     # just out of the titan form: into it again right here
            if self._ready(frame, shift):
                self._begin(shift, now)
                return "shift"
            self._again = now - self._again_at < 3      # it is not ready yet: to the boss meanwhile
            if self._again:
                return "shift"
        return self._to_the_boss(frame, now)

    def _advance(self, frame, now):
        """The first transformation: forward for a while and then right there. The boss comes to us, and looking for him in the
        fog took longer than that. False = that is over."""
        if self._midway or self._shifted or not self.c.get("raid_start_seconds", 3):
            self._advanced = True
            return False
        if self._advance_at is None:
            self._advance_at = now
            self.log.info("forward, then transforming")
        gone = now - self._advance_at
        if gone < self.c.get("raid_start_seconds", 3):
            self._walk()
            self.safety.sleep(.02)
            return True
        if self._ready(frame, self.k["shift_skill"]):
            self._stop_moving()
            self.log.info("transforming, %.1f s forward", gone)
            self._advanced = True
            self._begin(self.k["shift_skill"], now)
            return True
        self._advanced = gone > self.c.get("raid_start_seconds", 3) + 3    # the slot is not free: to the boss meanwhile
        return not self._advanced

    def _to_the_boss(self, frame, now):
        """Look at the skull, boost there, and transform right in front of him."""
        c, shift = self.c, self.k["shift_skill"]
        if not self._advanced and self._advance(frame, now):
            return "walk"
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

    # -- how far away he is ------------------------------------------------------------
    def _measure(self, frame, now):
        """The game writes under the crosshair how far away the thing there is, our own body not counted."""
        number, sure = vision.crosshair_distance(frame)
        if number is not None and sure >= SURE:
            self._number = number, now

    def _in_reach(self, there, now):
        """Is the boss close enough for a punch? From two things: the number under the crosshair, and how big his skull is.
        The number alone is not enough, because he can stand next to the crosshair. The skull alone neither: it grows a moment
        later than he comes, and from .7 to .8 he can be right there or a few steps away."""
        x, y, size = there
        number = self._number[0] if now - self._number[1] < .3 else None
        if number is not None and number <= NEAR:
            return True
        if number is not None and number > FAR and size < .85 and abs(x - .5) < .06 and y < .45:
            return False        # he stands above the crosshair, and what is under it is already further away than an arm
        return size >= self.c.get("raid_punch_size", .7) or size >= self.c.get("raid_reach_titan", .6) and now - self._hit_at < .8

    # -- as a titan ------------------------------------------------------------------
    def _as_titan(self, frame, now):
        c = self.c
        out = str(c.get("raid_out_move", "4"))
        if not out:         # no key chosen for it in the window: he stays a titan
            self._out_due = None
        health = self.last_hud.get("health")
        self._weak = self._weak + 1 if health is not None and health <= c.get("raid_late_at", .6) else 0
        if self._back is not None:      # not on top of him: first a bit away, and nothing else
            if self.k["back_swerve"] not in self.inp.held:
                self.inp.down(self.k["back_swerve"])
                self._back = time.monotonic()
            left = self._back + self.c.get("raid_back_seconds", .5) - time.monotonic()
            if left > self._pace:
                self.safety.sleep(.02)
                return "back"
            self.safety.sleep(max(0, left))     # the next picture would be too late to let go in time
            self._back = None
            self._stop_moving()
            now = time.monotonic()
        self._heal_now(frame, now)
        said = self._pressing(frame, now)
        if said == "on":
            there = self._look(frame, now)
            if there:
                self._face(frame, there[0], there[1], .6, 5, tilt=False)
            return "titan_attack"
        if said in self._once:
            self._once.remove(said)
        if said == out and self._out_due:
            self._out_due, self._out_at = None, now
            bar = self.last_hud.get("shift")
            self.log.info("leaving the titan form with %s of the shift bar, to transform again", "?" if bar is None else "%.0f %%" % (100 * bar))
        if self._out_at is not None:
            if now - self._out_at < 6:
                self._stop_moving()
                self.safety.sleep(.03)
                return "shifting"
            self.log.info("  still a titan -> going on like this")
            self._out_at = None
        if self._out_due:
            bar, least = self.last_hud.get("shift"), c.get("raid_again_least", .65)
            if bar is not None and bar >= least:
                if self._ready(frame, out):
                    self._begin(out, now)
                    return "titan_attack"
                if now - self._out_due > 8:
                    self._out_due = None
            elif now - self._out_due > 1:       # the bars may still fade in
                self.log.info("the shift bar has %s, transforming again needs %.0f %% -> staying a titan",
                              "?" if bar is None else "%.0f %%" % (100 * bar), 100 * least)
                self._out_due = None
        there = self._look(frame, now)
        if there is None and now < self._ahead_until and self._skull_at < self._ahead_until - AHEAD:
            self.puncher.off()
            self._walk()
            return "walk"
        # he is hidden for a moment again and again. Two or three pictures without him, however slow they come
        if there is None and now - self._skull_at > max(1.0, 3 * self._pace):
            return self._search(frame, now)
        if there:
            x, y, size = there
            self._face(frame, x, y, .6, 5, tilt=False)
            if y < .22 or y > .79:      # keep it in the picture, but the camera stays behind us
                self._turn(0, .5 * math.atan((y - .5) * frame.shape[0] / focal(frame.shape[0])))
        else:
            size = self._skull[2]
        if there:       # one look can be wrong, two in a row are not
            self._measure(frame, now)
            self._far = 0 if self._in_reach(there, now) else self._far + 1
            self._far_at = self._far_at or now if self._far else None
        far = self._far >= 2 or self._far == 1 and not self.puncher.active
        if far and size >= c.get("raid_punch_size", .7) and now - self._far_at > 4:
            far = False         # that long on the way to him and his skull is big: he is here after all
        # the skull tells only roughly how far away he is: as long as the punches do nothing, closer
        if far or size < c.get("raid_close_titan", .68) or size < .95 and now - self._hit_at > 2:
            self._walk()
        elif self.k["forward"] in self.inp.held:
            self.inp.up(self.k["forward"])
        if size >= c.get("raid_reach_titan", .6):
            near = not far and (size >= c.get("raid_close_titan", .68) or now - self._hit_at < 1.5)
            key = self._next_move(frame, now, near)
            if key:
                self._begin(key, now)
                return "titan_attack"
            if not far:
                self.puncher.on()
                return "titan_attack"
            if now - self._told_far > 10:
                self._told_far = now
                self.log.info("the boss is out of reach (skull %.2f, number %s) -> closer, no punches", size,
                              "?" if now - self._number[1] >= .3 else "%.0f" % self._number[0])
        self.puncher.off()
        return "aim"

    # -- the chests ------------------------------------------------------------------
    def _chests(self, frame, now):
        """After the last boss: OPEN, wait for what is inside, FINISH. The chest on the right costs a key, so it is only opened
        when that is wanted. True = we are at the chests."""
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
            self.skipper.off()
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
            if side == "right" and not self.c.get("raid_key_chest", True):
                continue
            if s["clicks"].get(side, 0) < CHEST_TRIES[side]:
                s["clicks"][side] = s["clicks"].get(side, 0) + 1
                self._click("OPEN, the chest on the %s" % side, (x, y))
                return True
            if side == "right" and not s["finish"]:
                self.log.info("the chest on the right does not open (no key left?) -> only the first one")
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
