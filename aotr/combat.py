"""The fight, one short tick at a time (a tick never waits long, so the aim keeps following the titan).

Copied from how the game is played by hand (recordings of 2026-12-21). Outskirts Skirmish: fly across the
map so that the titans follow, fight them in one pile, transform at a full bar, stomp the crowd.
Shiganshina Breach (since 2026-12-22 the same way, compass "gate"): two boosts to the foot of the wall at the gate, wait there
until the titans outside come, two boosts up and over it, then the same fight until they are dead, cutscene, then on the roof of the headquarters transform at
once, jump off towards the titans and stomp until all five waves are dead.
The older way to fight (hover false), from one titan to the next:
  on the gear:   launch into the sky -> pick one titan and stay on it -> grapple there with W held
                 -> dive at it, fire while the distance number is in range -> backflip away before it can hit
  after the cutscene (HQ bar on screen): shift (skill 1) -> titan form: walk at them, hit, titan skills

Behind a wall: the outline of a titan shines through walls, but the number under the crosshair is the distance
to the first thing in the way. A titan that looks far away (small) with a tiny number = there is a wall."""
import math
import random
import time

import numpy as np

from . import compass, config, gate, ground, log, numbers, vision
from .calibrate import UP_DOWN, focal
from .height import Height
from .kills import Kills
from .numbers import BEHIND
from .puncher import Puncher
from .spear import Spear, flight

UP_LIMIT = math.radians(80)  # Roblox stops the camera here, looking up or down
LOOK_LEAST, LOOK_MOST = math.radians(20), math.radians(60)
SIDE = math.radians(25)


SOONER = [1.3]     # Shiganshina: how long after the last spear had exploded the next ones left, when M1 was pressed before that

class Combat:
    def __init__(self, cfg, inp, safety):
        self.cfg, self.inp, self.safety = cfg, inp, safety
        self.c = cfg["combat"]
        self.k = cfg["keys"]
        self.log = log.get()
        self.last_hud = {}
        self.last_titans = 0
        self.last_action = ""
        self._f = focal(1440)
        self._ratio = 16 / 9
        self.kills = Kills()        # the runner gives it the text reader
        self.skipper = Puncher(inp, safety, .025, .03, self.k.get("skip_cutscene", "e"))
        self.reset()

    def reset(self):
        """New mission: back to the first part (clear the titans, keep the shift for later)."""
        self.skipper.off()
        self.phase = "CLEAR"
        self.form = "gear"
        self._hq_hits = 0
        self._told_saving = False
        self.shift_pressed_at = -99.0
        self.no_target_turns = 0
        self._pitch = 0.0           # where the camera looks: radians, + = down
        self._launch_next = not self.c.get("hover", False)  # a mission starts with a launch (not on open maps)
        self._gas_ok = True         # the gas bar is grey while the boost / backflip recharges
        self._boosted_at = -99.0
        self._dist_sure = 0.0
        self._low = 0               # pictures in a row that say we are too low
        self._hops = 0              # flips in a row that did not get us up
        self._up = Height()         # how high we are and how fast we fall
        self._ground_said = -99.0, 9999.0  # last certain white number: (time, number)
        self._ground = 0            # pictures in a row that say we stand on the ground
        self._ground_since = None   # since when they do
        self._rising = None         # (until when, degrees up): boosting up out of the fight, the camera has to stay up
        self._beat = None           # open map: what we just used and wait for: {key, at, quiet, popped}
        self._spear = Spear(self.c.get("spear_near", 30), self.c.get("near_seconds", .25))  # our own spear: the left number at the crosshair
        self._idle = 0              # backflips in a row without a spear or a skill in between
        self._rate = 30.0           # pictures a second while following the numbers
        self._empty = 0             # spears and skills in a row with no titan below us and no damage
        self._fails = 0             # times in a row a skill did not go off
        self._pull_since = None     # the hook is held since then
        self._closer = {}           # a skill that did not go off: from how far away it is tried now
        self._opening = True        # open map: the first thing after the two backflips is one spear
        self._close_at = -99.0      # last press of the close skill (2)
        self._combo_at = {"combat_skills": 0, "titan_skills": 0}  # which slot of each combo comes next
        self._place = 0             # the place in the gear combo of the skill whose turn it is
        self._pressed = None        # last skill: {which, at, key, time, tries}
        self._try = None            # last boost / flip: (when, for how long the gas bar stays grey after it)
        self._no_effect = 0         # boosts / flips in a row that did nothing
        self._grab = None           # a titan holds us: {since, keys, pics, pic_at, flip_at}
        self._odd_form = None       # titan form seen without the shift key, since then
        self._odd_gear = None       # the gear seen in titan form: since when, and that picture
        self._blank_since = None    # the fight HUD is gone since then (cutscene, dead, black screen)
        self._seen_hud = False
        self._sure = 0              # pictures in a row with the crosshair on our close titan
        self._seen_at = -99.0       # last time the crosshair was on a close titan
        self._shots = {"spears": 0, "skills": 0, "backflips": 0, "walls": 0}
        self._yaw = 0.0             # where the camera looks left/right: radians since the mission started
        self._lock = None           # the one titan we go for: {yaw, pitch, size, seen, since}
        self._skip = []             # directions to leave alone for a while: (yaw, until)
        self._dist = None           # last good distance number, and when it was read
        self._dist_at = -99.0
        self._wall_seen = 0         # pictures in a row with a wall between us and the titan
        self._wall_hits = 0         # pictures in a row with something close in front of us
        self._wall_tries = 0
        self._flipped_at = -99.0
        self._spot = [0.0, 0.0]     # see _moved
        self._pulled_at = self._last_hop = -99.0
        vision.MARKS[0] = False
        self._flared = {}           # orders and flares: slot -> how often it was used in this mission
        self._flaring = None        # one was just pressed: {key, at, tries}
        self._flare_rest = -99.0
        self._spaced, self._gas_was, self._told_grey = -99.0, True, False   # SPACE held on the way down
        self._flare_busy = -99.0    # until then an order keeps us busy: no spear goes off
        self._from_below = False    # just boosted up from the ground: too low to attack yet
        self._inside = False        # Shiganshina: are we back in the town, behind the wall?
        self._cross = None          # on the way over the wall to the last titans, see _cross_on
        self._crossed_at = self._here_at = -99.0
        self._arrived_at = -99.0
        self._other = []            # when only titans on the other side of the wall were seen
        self._far_heap = []         # after the boost over the wall: (time, yaw) of titans that are all further ahead
        self._fired_at = -99.0
        self._skill_at = -99.0
        self._near_at = -99.0       # last time we were right above the titans
        self._blast_at = -99.0      # last time damage numbers were on the screen
        self._launched_at = -99.0
        self._above = []            # (time, how far above the titan's head, measured with the number), newest last
        self._flips = 0             # backflips since the last shot
        self._open_shots = []       # (time, distance) of shots that did no damage so far
        self._misses = 0            # times in a row that a few shots did nothing
        self._hold_fire = -99.0
        self._range = self.c.get("spear_max_distance", 300)  # fire only when the number is at most this
        self._gather = None         # gathering: {stage, leg, flown, ...}, see _gather_on()
        self._gathered = False      # done for this mission
        self._gathered_at = -99.0
        self._full_since = None     # since when the shift bar is full
        self._shifting = None       # when we pressed shift; hands off until the titan stands there
        self._shift_started = False # the slot went on cooldown: the transformation really began
        self._cooling = 0           # pictures in a row with the shift slot on cooldown
        self._shift_due = False     # bar full and slot ready: nothing else is used, stay in the air and press shift
        self._shift_tries = 0
        self._bar = 0.0, -99.0      # last shift bar that could be read, and when
        self._shift_presses = 0     # how often shift was pressed for this transformation
        self._quiet_until = -99.0   # the last spear has not exploded yet: nothing else goes off before that
        self._shift_rest = -99.0    # it does not work right now: fight on until then
        self._shifted = False       # the shift can be used once per mission
        self._move_at = -99.0       # last titan move
        self._feet_at = -99.0       # last time a titan stood around our titan's feet
        self._titan_since = None    # since when we are in titan form
        self._crowd = (0, -99.0)    # most titans around our titan so far, and when that was
        self._titan_moves = 0       # moves used in titan form
        self._combo_begun = False   # the first of them was used in this mission
        self._stack_reset()
        self._used = {}             # when each of them was used last
        self._dark, self._on = {}, set()    # moves that are used only once: seen on cooldown, so they are on
        self._titan_seen = -99.0    # last picture in titan form
        self._crowds = []           # how many stood there in the last few pictures: one odd picture does not count
        self._hunt = None           # going to a titan that is left far away: {since, turns, yaw, seen}
        self._goal = None           # the one we were going to: (direction, when seen, killed so far)
        self._looked = 0, None, -99.0   # how far around we had looked when we had to stop, the best we saw, and when
        self._nowhere = 0           # boosts ahead because there was nobody anywhere
        self._yaw_seen = self._pitch_seen = 0.0     # where the camera looked on the picture a far titan was looked for in
        self._gear_ticks = -99.0, -99.0     # the last time the fight on the gear was going on, and since when without a break
        self._rounds = 0        # Colossal: how often he looked all around and saw nobody
        self._avoid = None      # Colossal: the way to one that he never got nearer to, (yaw, until when)
        self._fixed = []        # and where on the screen it was: something that stays there wherever we look is no titan
        self._tagged = 0            # Shiganshina: how often marks over titans were seen from above
        self._aim_until = -99.0     # the camera is on one of them, not straight down
        self._aside = None          # (yaw, how far, seen, since when) of one that stands aside
        self._hunt_again = -99.0    # looking around for them again not before that
        self._near_rounds = 0       # how often one was near without anybody getting killed
        self._below_at = -99.0      # after the titan form: when we last saw a titan below us (or had no time to look yet)
        self._below_seen = -99.0    # the same, but really seen
        self._below_look = -99.0
        self._look_until = -99.0    # inside the wall: so long we are high enough to look around
        self._below_none = 0        # clear pictures in a row with nobody below us
        self._grown = 0.0, 0.0      # shift bar: as full as it was so far, and the last reading
        self._fetched = 0           # how often we went for more titans before the titan form
        self._hit_at = None         # when it last grew: something was hit. None = nothing yet
        self._gas_gone = None       # since when the gas bar is empty
        self._gas_told = False
        self._gas = 1.0
        self._hq_at = None          # Shiganshina: since when we stand at the headquarters
        self._diving = False        # Shiganshina: on the way down to them for a skill of close range
        self._used_last = None      # the last spear ("m1") or skill, for the order spear, skill, spear
        self._facing_sure = True    # nobody but us turned the camera since the start of the mission
        self._placed = self._place_tried = -99.0    # when the ground below last told us where we are, and when we last looked, see _find_place
        self._check = None          # making sure that the stack is dead before we leave it, see _make_sure
        self._stack_overs = 0       # boosts to one that stood a bit aside of the stack meanwhile
        self._visits = 0            # how often we went over to the other side of the wall for the last ones
        self._late = None           # Shiganshina: a spear that may still have left during the backflip
        self._jumped = False        # ... and jumped off its roof after pressing shift
        self._skipped_at = -99.0    # last time a cutscene was skipped
        self._blank_due = False     # what has to be done after a pause without bars is still to do
        self._back_at = None        # the bars came back after a long pause: cutscene over, or we died
        self._lock_seen = None      # when the crosshair stood in the middle the last time
        self._lock_not = 0          # pictures in a row in which it surely did not
        self._lock_not_since = 0.0
        self._locked_seen = 0
        self.respawned = False      # it was that: the runner prepares the start once more
        self.faced = False          # the mountains showed the right direction before the first boost (set by the runner)
        self.kills.reset()
        self._explore = None        # nothing in sight: flying to another part of the map until then
        self._explored = 0
        self._climb = None          # going up a wall: {since, sky, dist, moved_at}
        self._wall_since = None     # the number hangs at a small value: (since when, the number)
        self._looked_at = -99.0     # last search for a bigger group
        self._leg_since = None      # flying: when this hook was fired
        self._leg_hook = self.k["left_hook"]
        self._trip_since = None     # flying: since when, and how big the target was then
        self._trip_size = 0.0
        vision._short_bank()        # takes a moment, so not in the middle of the fight

    # -- reading ---------------------------------------------------------------
    def update_phase(self, frame):
        """Breach has two parts. First you clear the titans outside and inside the wall; then a cutscene
        plays and the HEADQUARTERS bar (green, top centre) appears. That bar marks the second part."""
        if self.phase == "CLEAR":
            share = vision.color_share(frame, self.cfg["regions"]["hq_bar"], self.cfg["bars"]["hq_bar"])
            self._hq_hits = self._hq_hits + 1 if share >= self.cfg["bars"]["hq_bar"]["min_share"] else 0
            # with the injury that makes everything dark around the middle the bar can't be seen, but the goal says it, too. (2026-12-31
            # 20:02: it went on looking for titans of the first part and never transformed)
            if self._hq_hits >= 2 or self._gate and self.kills.hq:
                self.phase = "DEFEND"
                self._gather, self._gathered, self._hunt, self._back_at = None, True, None, None
                self.kills.defend()
                self.log.info("HQ bar is up (cutscene done) -> second part, shifting allowed")
        return self.phase

    @property
    def _gate(self):
        """Shiganshina: the titans stand outside a high wall, and the second part is at the headquarters."""
        return self.c.get("compass") == "gate"

    def skip_cutscene(self, frame, blind=False):
        """Shiganshina has a cutscene at the start and one after all titans of the first part are dead. Presses E all the time,
        many times a second (the player, 2026-12-31), until the bars are there. blind = also before SKIP is on the screen."""
        if not self._gate:
            return
        now, prompt = time.monotonic(), vision.skip_prompt(frame)
        # our own glow in the cutscene looks like the bars, and no E was pressed for 1.4 s (2026-12-31 16:36): SKIP counts more
        if not prompt and (not blind or vision.hud_visible(frame)):
            self.skipper.off()
            return
        if prompt and now - self._skipped_at > 4:
            self.log.info("skipping the cutscene")
        if prompt:
            self._skipped_at = now
        self.skipper.on()

    def _died(self, gone, frame):
        """The bars were gone for a while during the first part. Is there no headquarters bar afterwards either, then it was
        no cutscene: we died. In the run of 2026-12-31 18:11 we got up again at the same place, between the same titans and with
        shift lock still on (at the start of a mission it is off). So up and away at once and on with the fight there."""
        now = time.monotonic()
        if gone > 2.5 and self.phase == "CLEAR" and self._gathered:
            self._back_at, self._locked_seen = now, 0
        if self._back_at is None or self.phase != "CLEAR":
            return False
        self._locked_seen += (vision.crosshair_in_middle(frame) or 0) > .45
        many = self.kills.left is not None and self.kills.left > 2      # then it can't have been the cutscene
        if self._locked_seen >= 2 and (many or now - self._back_at > .7):
            self._facing_sure = False
            self.log.info("died, but back up at the same place -> up and away, then on with the fight")
            self._back_at = None
            self._hunt = self._beat = self._try = self._grab = self._aside = self._cross = None
            self._no_effect = self._hops = self._ground = 0
            self._ground_since = None
            self._spear.clear()
            self._let_go_hooks()
            self._camera_down()     # now we know again where it looks
            self._below_at = self._gathered_at = now
            self._gas_ok = True
            self._boost_up("on the ground: looking up and boosting", self.c.get("escape_degrees", 65))
            return True
        if now - self._back_at > .7:
            self._try, self._grab, self._no_effect = None, None, 0      # nobody holds us any more
            self.log.info("back at the start (died?) -> over the wall once more")
            self._back_at, self.respawned, self._cross, self._inside = None, True, None, False
            self._gather, self._gathered, self._hunt, self._beat = None, False, None, None
        self.safety.sleep(.05)
        return True

    def _lost_lock(self, frame):
        """Shift lock went off: then the camera stays where it is, and looking up and boosting only pushes us into the ground
        (2026-12-31 18:11). The crosshair is not in the middle any more, for 3 s without a break = press the key once."""
        now, fit = time.monotonic(), vision.crosshair_in_middle(frame)
        if fit is not None and fit > .45:
            self._lock_seen, self._lock_not = now, 0
        elif fit is None or fit > .28 or self._lock_seen is None or self._shifting is not None:
            self._lock_not = 0
        else:
            self._lock_not += 1
            self._lock_not_since = now if self._lock_not == 1 else self._lock_not_since
        if self._lock_not < 8 or now - self._lock_not_since < 3:
            return False
        self.log.info("the crosshair is not in the middle: shift lock is off -> switching it on")
        self._lock_not = 0
        self._stop_moving()
        self.inp.tap(self.k["lock"])
        self.safety.sleep(.2)
        self._camera_down()
        return True

    def shift_allowed(self):
        return self.c.get("shift_when", "after_cutscene") != "after_cutscene" or self.phase == "DEFEND"

    def read_hud(self, frame):
        b, r = self.cfg["bars"], self.cfg["regions"]
        hud = {name: vision.bar_fill(frame, r[name + "_bar"], b[name + "_bar"]) for name in ("health", "middle", "gas")}
        now, bar = time.monotonic(), vision.shift_fill(frame)
        if bar is not None:
            self._bar = bar, now
        hud["shift"] = self._bar[0] if now - self._bar[1] < 2 else None  # numbers and flashes cover it for a moment
        hud["spears"] = vision.ammo_fraction(frame, self.cfg)
        return hud

    # -- one tick --------------------------------------------------------------
    def tick(self, frame):
        self.last_action = self._tick(frame)
        return self.last_action

    def _believe(self, form, frame):
        """Titan form only after we pressed the shift key. A half drawn picture without the gold frames looked like it
        once (2026-12-22 00:12). If you shifted yourself: believed after 3 s.
        And the gear only after a second of it: the fire of a Colossal move looked like its gold frames for up to .6 s, in every
        third mission on one PC, and the combo waited and began once more (2026-12-25)."""
        now = time.monotonic()
        if self.form == "titan" and form == "gear":
            self._odd_gear = self._odd_gear or (now, frame.copy())
            return form if now - self._odd_gear[0] > 1 else "titan"
        if self._odd_gear and form == self.form == "titan":
            self.log.info("  the fire looked like the gear for a moment (%.1f s) -> still the titan", now - self._odd_gear[0])
            log.save_frame(self._odd_gear[1], "screen_fire", ext="jpg", keep=3)
        self._odd_gear = None
        early = self._shifting is not None and now - self._shifting < 14    # it takes 16 s and more: this is only the explosion
        if form != "titan" or self.form == "titan" or self._shifting is not None and not early:
            self._odd_form = None
            return form
        self._odd_form = self._odd_form or now
        if self._shifted or early:  # it was over already; the gear bars only hide for a moment (02:16 to 02:18: 17 times)
            return form if now - self._odd_form > 1.5 else self.form
        return form if now - self._odd_form > 3 else None

    def _tick(self, frame):
        self.last_hud = hud = self.read_hud(frame)
        self.update_phase(frame)
        form = self._believe(vision.player_form(frame, self.cfg), frame)
        if form is None:  # no fight HUD: cutscene, black screen or the end panel - hands off
            self._stop_moving()
            self.last_titans = 0
            self.safety.progress()
            if self._blank_since is None:
                self._blank_since = time.monotonic()
            # after the first part: from the black picture on. Not in the explosion of the transformation
            self.skip_cutscene(frame, self.phase == "CLEAR" and self._gathered and time.monotonic() - self._blank_since > .3)
            self.safety.sleep(0.1)
            return "no_hud"
        self.skipper.off()
        gone = time.monotonic() - self._blank_since if self._blank_since is not None else 0
        blank = self._seen_hud and gone > .6
        if gone > 2.5 and self._shifting is not None and form == "gear" \
                and vision.skill_ready(frame, self.cfg, int(self.k["shift_skill"])):
            self.log.info("back on the gear without a titan form (died?) -> once more")
            self._shifting, self._shift_started, self._cooling = None, False, 0
        self._blank_since, self._seen_hud = None, True
        if self._gate:
            self._blank_due = self._blank_due or blank
            if blank and self._gathered and self.phase == "CLEAR":
                self.kills.again()      # "Defend HQ" there now?
            if self._died(gone, frame):
                return "wait"
            if form == "gear" and self._lost_lock(frame):
                return "wait"
            blank, self._blank_due = self._blank_due, False
        if form != self.form:
            self.log.info("now %s", "in titan form" if form == "titan" else "back on the gear")
            self.form = form
            self._titan_since, self._crowd, self._titan_moves = time.monotonic(), (0, time.monotonic()), 0
            if time.monotonic() - self._titan_seen > 8:     # else it was only not recognised for a moment
                self._used, self._dark, self._on = {}, {}, set()
            self._crowds, self._hunt = [], None
            self._stack_reset()
            if self.kills.left is not None:
                self.log.info("  %d of %d titans killed so far", self.kills.done, self.kills.all)
            self._below_at = time.monotonic()
            self._stop_moving()
            self._combo_at["titan_skills"], self._pressed = 0, None
            self._try = self._grab = None
            blank = True
            self._beat = None
        if self.c.get("hover", False):
            fresh = self._gate and self.phase == "CLEAR" and time.monotonic() - self._skipped_at < 6
            self.kills.look(frame, .2 if fresh else 1.0 if self._gate or self._shifted or self._shifting is not None else 3.0)
        if blank:  # the game moved the camera itself meanwhile (cutscene, transformation, respawn)
            self._up.clear()
            self._spear.clear()
            self._beat = None
            if self._gate:
                self._pitch = -UP_LIMIT     # it can look anywhere now
            self._camera_down()
            if form == "titan":
                self._look_at_pitch(math.radians(52))

        if form == "titan":
            self._shifted, self._shifting = True, None
        elif self._shifting is not None:
            if self._wait_for_titan(frame):
                return "shifting"
        elif self._try_shift(frame, hud):
            return "shift"
        if vision.washed_out(frame, self.cfg):
            if form == "gear" and self.c.get("hover", False) and self._gathered:
                self._track_height(time.monotonic())
                if self._landing():  # blind, but we know how we fall
                    return self._flip_up("falling too low in the flash")
            self.safety.sleep(0.05)  # flash / explosion: wait for a readable picture
            return "washed_out"

        if form == "gear" and self._launch_next:
            return self._launch()

        if form == "titan":
            return self._titan_form(frame)
        self._read_distance(frame)
        self._gas_ok = vision.boost_ready(frame) and not self._out_of_gas(frame)
        if self.k["boost"] in self.inp.held and self._first_part() and not self._gas_ok and self._gas_was and not self._out_of_gas(frame):
            if not self._told_grey:
                self._told_grey = True
                self.log.info("  the gas bar is grey while SPACE is held")
            self._gas_ok = True     # only because we hold SPACE, the backflip before was long ago
        if form == "gear":
            did = self._grabbed(frame) or self._after_close_skill(frame)
            if did:
                return did
        if form == "gear" and self._open_shots:
            did = self._check_damage(frame)
            if did:
                return did
        if form == "gear" and self._climb:
            return self._climb_on()
        spears = hud["spears"] or 0
        if form == "gear" and self.c.get("hover", False):
            return self._open_field(frame, hud, spears)
        if form == "gear" and self._must_flip():
            did = self._close_skill(frame, spears)
            if did:
                return did
            did = self._backflip("%.0f from the titan" % self._dist)
            if did:
                return did
        if form == "gear" and self._want_gather():
            return self._gather_on(frame)
        t = self._pick(frame)
        if form == "gear" and self._hitting_wall():
            return self._start_climb()
        if t is None:
            self._sure = 0
            return self._lost(frame)
        self.no_target_turns = 0
        size = t.box[3]
        did = self._stay_above(t)
        if did:
            return did
        close = size >= self.c.get("close_size", 0.06)
        on_target = self._on_target(t)
        if close:
            self._aim(frame, t.cx, t.cy)
        else:
            self._steer(frame, t)

        # Fire only when sure: this one clearly outlined titan under the crosshair several pictures in a row
        self._sure = self._sure + 1 if close and on_target else 0
        if self._sure:
            self._seen_at = time.monotonic()
        sure = self._sure >= self.c.get("sure_pictures", 2)

        one = self._lock["one"]
        wall = on_target and self._behind_wall(one)
        self._wall_seen = self._wall_seen + 1 if wall else 0
        if wall:
            if self._wall_seen >= 2 and self._dist < self.c.get("wall_near", 80):
                return self._start_climb()
            return self._fly(size)  # wall still far off: keep flying, but don't fire
        now = time.monotonic()
        if close and sure and self._in_range() and now > self._hold_fire and \
                len(self._open_shots) < self.c.get("shots_per_try", 4):
            if now - self._fired_at > 1.5:  # first shot of a dive: keep the evidence
                self.log.info("firing at a titan: distance %.0f, height %.0f %% of the screen, outline %.2f",
                              self._dist, 100 * size, t.line)
                log.save_frame(frame, "shot", ext="jpg", keep=60)
            self._wall_tries = 0
            did = self._attack(frame, hud)
            if did:
                self._fired_at = time.monotonic()
                self._open_shots.append((self._fired_at, self._dist))
                self._flips = 0
                return did
        return self._fly(size)

    # -- the one target --------------------------------------------------------
    def _direction(self, x, y, f=None):
        """(yaw, pitch) in the world of a point on the screen, also right when looking steeply down."""
        f = f or focal(1440)
        u, v = (x - .5) * 1440 * self._ratio / f, (y - .5) * 1440 / f
        c, s = math.cos(self._pitch), math.sin(self._pitch)
        down, ahead = v * c + s, c - v * s
        return self._yaw + math.atan2(u, ahead), math.atan2(down, math.hypot(u, ahead))

    @staticmethod
    def _apart(a, b):
        """Angle between two directions."""
        cosine = math.sin(a[1]) * math.sin(b[1]) + math.cos(a[1]) * math.cos(b[1]) * math.cos(a[0] - b[0])
        return math.acos(max(-1.0, min(1.0, cosine)))

    def _same(self, titans, k, now):
        """The titan of these that is the one we are locked on (updates the lock), or None."""
        best, best_off = None, None
        for t in titans:
            off = self._apart(self._direction(t.cx, t.cy), (k["yaw"], k["pitch"]))
            # we move, so allow more drift the longer it was hidden and the closer (bigger) it is;
            # after a launch or a backflip we look at it from somewhere else
            room = math.radians(35 if k.get("moved") else self.c.get("lock_degrees", 7) * (1 + 1.5 * (now - k["seen"])))
            least, most = (.2, 6) if k.get("moved") else (.35, 3)
            ratio = t.box[3] / k["size"]
            # smoke can leave only a piece of a heap visible; when the heap is back, the piece is inside its outline
            piece = ratio >= most and off < .4 * min(t.box[2] * 2560, t.box[3] * 1440) / self._f
            if (piece or off < room + .5 * k["size"] and least < ratio < most) and (best is None or off < best_off):
                best, best_off = t, off
        if best is not None:
            yaw, pitch = self._direction(best.cx, best.cy)
            k.update(yaw=yaw, pitch=pitch, size=best.box[3], one=self._one(best, titans), seen=now, moved=False)
        return best

    @staticmethod
    def _one(t, titans):
        """Height on the screen of ONE titan: a clump is taller than each titan in it."""
        return t.box[3] / math.sqrt(max(vision.volume(t, titans), 1.5 if t.clump else 1))

    def _pick(self, frame):
        """The titan we are on, or a new one when it is dead or out of sight for lock_lost_seconds.
        While it is only hidden for a moment this returns None and _lost() keeps the course."""
        now = time.monotonic()
        self._ratio = frame.shape[1] / frame.shape[0]
        self._skip = [(y, until) for y, until in self._skip if until > now]
        k = self._lock
        if k and now - k["seen"] < 0.4 and not k.get("moved") and k["size"] < .2 and now - self._looked_at < 2:
            # we were just turning to it, so it is near the middle: looking only there is about 3 times as fast
            t = self._same(vision.find_titans(frame, self.cfg, (.5, .5, .2, .27)), k, now)
            if t is not None:
                return t
        titans = vision.find_titans(frame, self.cfg)
        self.last_titans = len(titans)
        self._looked_at = now
        if k:
            t = self._same(titans, k, now)
            if t is not None:
                if not self._bigger_group(t, titans, k, now):
                    return t
            elif now - k["seen"] < self.c.get("lock_lost_seconds", 1.2):
                return None
            self._lock = None
        fresh = [t for t in titans if all(abs(self._direction(t.cx, t.cy)[0] - y) > math.radians(12) for y, _ in self._skip)]
        t, group = vision.best_group(fresh or titans)
        if t is None:
            return None
        near = [o for o in titans if abs(o.cx - t.cx) < .12 and abs(o.cy - t.cy) < .18]
        t = max(near, key=lambda o: o.box[3])
        yaw, pitch = self._direction(t.cx, t.cy)
        self._lock = dict(yaw=yaw, pitch=pitch, size=t.box[3], one=self._one(t, titans), seen=now, since=now)
        self._wall_tries = self._explored = 0
        self._explore = None
        self.log.info("new target: %d together, height %.1f %% of the screen", group, 100 * t.box[3])
        return t

    def _bigger_group(self, t, titans, k, now):
        """Still far from our titan and there is a much bigger group somewhere else? Then we go there instead.
        At most every switch_seconds, so it doesn't keep changing its mind."""
        if self.form != "gear" or k["size"] >= self.c.get("close_size", .06) or \
                now - k["since"] < self.c.get("switch_seconds", 4):
            return False
        best, n = vision.best_group(titans)
        here = vision.group_volume(t, titans)
        if n >= 2 * here + 1 and (abs(best.cx - t.cx) > .12 or abs(best.cy - t.cy) > .18):
            self.log.info("bigger group: %d together instead of %.0f", n, here)
            return True
        return False

    def _lost(self, frame):
        """The target is hidden for a moment: keep going its way. Really gone: look around."""
        k = self._lock
        if k:
            return self._fly(k["size"])
        if self._explore is not None:
            if time.monotonic() < self._explore:
                return "explore" if self._fly() == "fly" else "launch"
            self._explore = None
        return self._no_target(frame)

    # -- the distance number ---------------------------------------------------
    def _read_distance(self, frame):
        now = time.monotonic()
        if self.c.get("hover", False) and self._pitch > math.radians(60):
            return self._follow_numbers(frame, now)
        d, sure = vision.crosshair_distance(frame)
        # a single digit is easily "seen" in random light spots, so it has to be clearer
        if d is not None and sure >= self.c.get("number_certainty", 0.33) + (.2 if d < 10 else 0):
            self._dist, self._dist_at, self._dist_sure = d, now, sure
        elif now - self._dist_at > 0.4:
            self._dist = None

    def _follow_numbers(self, frame, now):
        """Looking down on open maps: both numbers followed over many pictures (numbers.py). A distance only counts when
        it is certain, everything else is thrown away. The spear number says how high we are, too."""
        both = self._spear.look(frame, now, self._up.v if self._up.h is not None else 0.0)
        ground = both.ground
        said = []
        if self._spear.known is not None and self._spear.known[0] == now:
            said.append(self._spear.n + BEHIND)
        if ground.at == now and ground.good >= 2:
            said.append(ground.n)
            self._ground_said = now, ground.n
        if said:  # the spear can stick far to the side while we are nearly down, so the smaller one
            self._dist, self._dist_at, self._dist_sure = min(said), now, 1.0
        elif both.far_at == now and now - self._dist_at > .4:
            self._dist, self._dist_at, self._dist_sure = float("inf"), now, 1.0
        elif now - self._dist_at > 0.4:
            self._dist = None

    def _in_range(self):
        return self._dist is not None and self._dist <= self._range

    def _check_damage(self, frame):
        """Did the last shots hurt anything? Yellow numbers = yes. A few shots without any = there is a wall in
        between or we were too far away: stop firing, go up, and next time only fire from closer."""
        now = time.monotonic()
        if vision.damage_numbers(frame, self.cfg):
            self._blast_at = now
            far = max(d for _, d in self._open_shots)
            self._range = min(self.c.get("spear_max_distance", 300), max(self._range, 1.2 * far))
            self._open_shots, self._misses = [], 0
            return None
        if now - self._open_shots[-1][0] < self.c.get("damage_wait_seconds", 1.8):
            return None
        shots, self._open_shots = self._open_shots, []
        if len(shots) < 2:
            return None
        self._misses += 1
        self._range = max(self.c.get("spear_min_distance", 130), .75 * min(self._range, shots[-1][1]))
        self._hold_fire = now + 1.5
        self.log.info("%d shots at %.0f did no damage (wall or too far) -> firing only from %.0f now",
                      len(shots), shots[-1][1], self._range)
        if self._misses >= 2 and self._lock:
            self.log.info("shots do nothing there -> trying other titans")
            self._skip.append((self._lock["yaw"], now + 10))
            self._lock, self._misses = None, 0
        return None if self.c.get("hover", False) or self._high() or self._climb else self._launch()

    def _behind_wall(self, size):
        """Height on the screen x distance is about 15 to 36 for a titan in the open (measured on the player's
        recordings) and was 2 to 6 for titans behind walls."""
        return self._dist is not None and size * self._dist < self.c.get("wall_factor", 8)

    def _hitting_wall(self):
        """Something is right in front of us that is not the titan: the number is small and much smaller than
        how far away the titan looks, or it hangs at the same small value while we try to fly on."""
        d, now, k = self._dist, time.monotonic(), self._lock
        # in the fire and smoke of an explosion the number can't be read well
        if d is None or d >= self.c.get("wall_near", 80) or now - self._blast_at < 1:
            self._wall_since, self._wall_hits = None, 0
            return False
        if self._wall_since is None or abs(d - self._wall_since[1]) > 8:
            self._wall_since = (now, d)
        flying = self._leg_since is not None
        if flying and now - self._wall_since[0] > self.c.get("wall_stuck_seconds", 1.5):
            return True
        facing = k and self._apart((self._yaw, self._pitch), (k["yaw"], k["pitch"])) < math.radians(15)
        far = self.c.get("titan_height", 40) / max(k["one"] * 1440 / self._f, .005) if k else 0
        self._wall_hits = self._wall_hits + 1 if facing and flying and d < .4 * far else 0
        return self._wall_hits >= 3

    def _start_climb(self):
        """Look up along the wall and grapple up it. _climb_on() goes on with it in the next ticks."""
        now = time.monotonic()
        if not self.c.get("map_has_walls", False):  # a tree, a rock or a titan: just get up and away from it
            self._wall_since, self._wall_seen, self._wall_hits = None, 0, 0
            if now - self._launched_at < 2:
                return self._fly()
            self._shots["walls"] += 1
            self.log.info("something in the way (%.0f away) -> up", self._dist)
            return self._launch(back=True)
        self._wall_tries += 1
        self._wall_seen = self._wall_hits = self._sure = 0
        self._wall_since = None
        self._shots["walls"] += 1
        self.log.info("hitting a wall (%.0f away) -> climbing over it", self._dist)
        if self._wall_tries > 3 and self._lock:
            self.log.info("still behind the wall -> trying other titans")
            self._skip.append((self._lock["yaw"], now + 10))
            self._lock, self._wall_tries = None, 0
        self._let_go_hooks()
        self._look_at_pitch(-math.radians(self.c.get("climb_degrees", 60)))
        self._climb = dict(since=now, sky=0, dist=self._dist, moved_at=now)
        self._fly()
        self.safety.sleep(0.15)
        return "wall"

    def _climb_on(self):
        """Up the wall until there is only sky under the crosshair (N/A), then launch over the top."""
        c, d, now = self._climb, self._dist, time.monotonic()
        up = now - c["since"]
        c["sky"] = c["sky"] + 1 if d is None or d > 600 else 0
        if d is not None and abs(d - c["dist"]) > 8:
            c["dist"], c["moved_at"] = d, now
        stuck = now - c["moved_at"] > 2 and up > 2
        if (c["sky"] >= 2 and up > .3) or stuck or up > self.c.get("climb_seconds", 8):
            self._climb = None
            self.log.info("wall: %s after %.1f s", "stuck under something" if stuck else "at the top", up)
            return self._launch(back=stuck and c["sky"] < 2)
        self._trip_since = now
        self._fly()
        return "wall"

    # -- staying above the titans ----------------------------------------------
    def _where(self, t):
        """(how far away over the ground, how far we are above its head) for a titan on the screen, in the units
        of the distance number. The number itself when the crosshair is on it, else worked out from its size."""
        tall = self.c.get("titan_height", 40)
        x, y, w, h = t.box
        pitch = self._direction(t.cx, t.cy)[1]
        one = self._lock["one"] if self._lock else h
        if self._dist is not None and self._dist < 1300 and self._on_target(t) and not self._behind_wall(one):
            far = self._dist
        else:
            angle = self._apart(self._direction(t.cx, y), self._direction(t.cx, y + h)) * one / h
            # seen from above a titan looks shorter: less of its height, more of its shoulders
            far = tall * (math.cos(pitch) + .4 * abs(math.sin(pitch))) / max(angle, .005)
        return far * math.cos(pitch), far * math.sin(pitch) - tall / 2

    def _stay_above(self, t):
        """Near a titan we have to be above its head. Two pictures in a row must say that we are too low:
        backflip. Still below its head after that, or flying at one from below: launch into the sky."""
        now = time.monotonic()
        away, above = self._where(t)
        with_number = self._dist is not None and self._dist < 1300 and self._on_target(t)
        before = self._above[-1] if self._above else None
        self._above = self._above[-4:] + [(now, above, with_number)]
        if away > self.c.get("danger_distance", 250) or self._high():
            return None
        if before is None or before[2] != with_number or not .03 < now - before[0] < .6:
            return None  # one picture alone can be wrong
        # how far we drop until the flip works. One wrong picture must never look like a huge fall.
        speed = max(-150.0, min(150.0, (above - before[1]) / (now - before[0])))
        height = max(above, before[1])
        if height < 0 and now - self._launched_at > 3 and (now - self._flipped_at < 3 or away > 150) and speed < 60:
            self.log.info("below the head of the titan (%.0f away) -> up", away)
            return self._launch()
        if height + min(0, speed) * self.c.get("flip_ahead_seconds", 0.3) >= self.c.get("min_height_above_titan", 40):
            return None
        if speed > 20 and above > 0:
            return None  # low, but already on the way up
        return self._backflip("%.0f above the titan's head, %.0f away, speed %.0f" % (above, away, speed))

    def _high(self):
        """Far above whatever is under the crosshair: no reason to go up any more."""
        return (self._dist is not None and self._pitch > math.radians(20)
                and self._dist * math.sin(self._pitch) > self.c.get("high_enough", 180))

    def _on_ground(self):
        return (self._dist is not None and self._pitch > math.radians(5)
                and self._dist * math.sin(self._pitch) < 20)

    # -- backflip --------------------------------------------------------------
    def _must_flip(self):
        """Diving at a titan and now close to it: get away before it hits us (and before our own spear does)."""
        now = time.monotonic()
        if self._dist is None or now - self._flipped_at < self.c.get("flip_pause_seconds", 1.5):
            return False
        limit = self.c.get("flip_distance", 110)
        if now - self._fired_at > 1.5:  # nothing fired yet in this dive: go a bit closer first
            limit *= 0.6
            if now - self._seen_at > 1.0:
                return False
        k = self._lock
        return k is not None and now - k["seen"] < 1 and not self._behind_wall(k["one"]) and self._dist <= limit

    def _close_skill(self, frame, spears):
        """The move that has to be used right above the titans (kills up to 9 around us). While it is
        ready we dive a bit further than usual instead of flipping away. None = not now, so flip."""
        key = self._next_close(frame)
        if key is None or spears > self.c.get("close_skill_spears", 1.0):
            return None
        if self._dist > self.c.get("close_skill_distance", 85):
            return self._fly()
        self.log.info("skill %s right above them: %.0f away", key, self._dist)
        self._press_next(frame, "combat_skills")
        self._fired_at = self._near_at = self._close_at = time.monotonic()
        self._open_shots, self._flips = [], 0
        return "attack"

    def _after_close_skill(self, frame):
        """Skill 2 plays a short animation with a camera of its own (the player's recording) and leaves us in the middle
        of the titans. Hands off until it is over, then flip up at once, whatever the picture says."""
        p, since = self._pressed, time.monotonic() - self._close_at
        if self.c.get("hover", False) or p is None or self._close_at <= self._flipped_at or since > 4:
            return None
        if since > .3 and vision.skill_ready(frame, self.cfg, int(p["key"])):
            return None  # it did not go off: the combo presses it again
        self._open_shots = []
        if since < self.c.get("close_skill_seconds", 1.0) or not self._gas_ok and since < 2.5:
            self.safety.sleep(0.03)
            return "attack"
        return self._backflip("up again after skill %s" % p["key"])

    def _backflip(self, why):
        """Look straight down, S twice, then W again and look back at the titan. At most flips_without_shot in a
        row: after that we have to come down and shoot first (or wait flip_rest_seconds), else we only climb."""
        now = time.monotonic()
        if now - self._flipped_at > self.c.get("flip_rest_seconds", 8):
            self._flips = 0
        if now - self._flipped_at < self.c.get("flip_pause_seconds", 1.5) or \
                self._flips >= self.c.get("flips_without_shot", 2):
            return None
        self._flips += 1
        self._flipped_at = now
        self.log.info("backflip %d: %s", self._flips, why)
        self._shots["backflips"] += 1
        self._let_go_hooks()
        if self.k["forward"] in self.inp.held:
            self.inp.up(self.k["forward"])
        self._camera_down()
        for _ in range(2):
            self.inp.tap(self.k["back_swerve"], hold=0.04)
            self.safety.sleep(self.c.get("double_tap_gap", 0.08) * .75)
        self._watch_gas(1.1)
        self._walk()
        self.safety.sleep(self.c.get("flip_seconds", 0.3))
        # from up here the titan is further down than before the flip
        down = math.radians(self.c.get("flip_look_back_degrees", 35))
        if self._lock:
            down = min(math.radians(75), max(down, self._lock["pitch"]))
            self._lock.update(seen=time.monotonic(), pitch=down, moved=True)  # same target after the flip
        self._look_at_pitch(down)
        self._sure = 0
        self._above = []
        self._trip_since = None
        return "backflip"

    def _on_target(self, t, above=0.0):
        """The crosshair (middle of the screen) is on this titan (or at most `above` over it) and its white outline
        is unmistakable."""
        x, y, w, h = t.box
        mx, my = w * .1, h * .1
        return (t.line >= self.c.get("sure_outline", 0.9)
                and x - mx <= .5 <= x + w + mx and y - my - above <= .5 <= y + h + my)

    # -- shift -----------------------------------------------------------------
    def _try_shift(self, frame, hud):
        """Shift when the bar is at shift_at_fraction. It works once per mission and the explosion hits
        everything around, so with titans further away we first fly to them (at most shift_wait_seconds).
        On open maps: see _keep_pressing_shift."""
        now, bar = time.monotonic(), hud["shift"] or 0
        self._shift_due = False
        self._watch_bar(now, bar)
        flying = self.c.get("hover", False) and self._gathered
        if self._gate and self.phase == "DEFEND" and not self._shifted and self._hq_at is None:
            self._hq_at, self._spot = now, [0.0, 0.0]
            self._look_at_pitch(math.radians(8))    # straight ahead, to see where the titans are
        arrived = self._hq_at is not None and not self._shifted and now - self._hq_at < self.c.get("hq_press_seconds", 4)
        if arrived and hud["shift"] is None and now - self._hq_at < 1.5:
            self.safety.sleep(.05)
            return True     # the bars are still fading in
        # a kill fills about 5 %, and the bar stands at 89.5 when the game says 90
        if self._shifted or bar < min(1.0, self.c["shift_at_fraction"]) - (.02 if flying else .01):
            self._full_since = None
            return False
        if not self.shift_allowed():
            if not self._told_saving:
                self.log.info("shift bar %.0f %% - saving the shift for after the cutscene", 100 * bar)
                self._told_saving = True
            return False
        if self._full_since is None:
            self._full_since, self._shift_tries, self._shift_presses, self._cooling = now, 0, 0, 0
            if self._gather:
                self._end_gather("the shift bar is full")
        if flying:
            return self._keep_pressing_shift(frame, now, bar)
        k = self._lock
        there = now - self._near_at < 4 or \
            k is not None and now - k["seen"] < 1 and k["one"] >= self.c.get("shift_near_size", .06)
        if not there and now - self._full_since < self.c.get("shift_wait_seconds", 6):
            return False
        if now - self.shift_pressed_at < 3 or not vision.skill_ready(frame, self.cfg, int(self.k["shift_skill"])):
            return False
        self._stop_moving()
        self._shift_tries += 1
        if self._shift_tries == 1:
            self.log.info("shift bar %.0f %% -> transforming", 100 * bar)
        else:
            self.log.info("  the transformation did not start -> pressing %s again (%d)", self.k["shift_skill"], self._shift_tries)
        self.inp.tap(self.k["shift_skill"])
        self.shift_pressed_at = self._shifting = now
        self._cooling, self._shift_started = 0, False
        self.safety.sleep(0.4)
        return True

    def _keep_pressing_shift(self, frame, now, bar):
        """Open map: from shift_at_fraction on press 1 every shift_every_seconds, whatever else is going on, until slot 1 is
        on cooldown. A single press often does nothing: when we are too high (nothing from 360 up, it worked at 330 and
        lower), while a spear still sticks somewhere, or a moment too early. Meanwhile the fight goes on around it:
        _open_field first uses nothing else and stays low, after two backflips without success it goes on with the combo."""
        if not vision.washed_out(frame, self.cfg):
            self._cooling = 0 if vision.skill_ready(frame, self.cfg, int(self.k["shift_skill"])) else self._cooling + 1
        if self._cooling >= 3:  # no matter who pressed it (2026-12-22 01:22: the player did)
            pressed = now - self.shift_pressed_at < 5
            self.log.info("  it started after %d presses (slot %s is on cooldown) -> waiting for the titan form",
                          self._shift_presses, self.k["shift_skill"])
            self._shifting, self._shift_started = self.shift_pressed_at if pressed else now, True
            self._beat = None
            return self._wait_for_titan(frame)
        # At 88.3 % the game did not take it for 27 s (2026-12-22 23:45): below that keep fighting while pressing it
        self._shift_due = now >= self._shift_rest and bar >= min(1.0, self.c["shift_at_fraction"]) - .012
        if now - self.shift_pressed_at >= self.c.get("shift_every_seconds", .3):
            self._shift_presses += 1
            if self._shift_presses == 1:
                self.log.info("shift bar %.0f %% -> pressing %s until it starts", 100 * bar, self.k["shift_skill"])
                log.save_frame(frame, "shift", ext="jpg", keep=20)
            elif self._shift_presses % 10 == 0:
                self.log.info("  pressed %s %d times (bar %.0f %%, %s high)", self.k["shift_skill"], self._shift_presses, 100 * bar,
                              "?" if self._up.h is None else "%.0f" % self._up.h)
            self.inp.tap(self.k["shift_skill"], hold=.03)
            self.shift_pressed_at = now
        if self._hq_at is not None and now - self._hq_at < self.c.get("hq_only_shift_seconds", 12):
            self.safety.sleep(.03)
            return True     # on the roof of the headquarters 1 works at once, so stay there until it did
        return False

    def _stay_low(self, now):
        """The bar is ready: use nothing else, fall until we are low, then backflip. Not over and over from high up, that
        only takes us higher, and 1 does nothing up there."""
        since = now - self._flipped_at
        if self._up.h is None or now - self._up.read_at > 4:
            falls = since > 2.6     # no idea how high
        else:
            falls = since > 1 and self._up.v < 0 and self._up.at(.1) < self.c.get("shift_flip_height", 170)
        if not falls:
            return self._wait()
        did = self._flip_up("up, to transform")
        if did != "hover":
            self._shift_tries += 1
            if self._shift_tries >= 2:
                self._shift_tries, self._shift_rest = 0, now + 7
                self.log.info("  not yet -> going on with the combo, still pressing %s", self.k["shift_skill"])
        return did

    def _wait_for_titan(self, frame):
        """The transformation (glow, explosion, smoke) takes 15 to 25 s, with the gear still on screen. It has really begun
        when the slot goes on cooldown, 1 to 1.5 s after the press: then hands off until the titan stands there (in the
        fire the slot can't be read, so once seen is enough). False = it did not start, or it takes far too long: go on
        fighting."""
        now = time.monotonic()
        waited = now - self._shifting
        if not self._shift_started and not vision.washed_out(frame, self.cfg):
            ready = vision.skill_ready(frame, self.cfg, int(self.k["shift_skill"]))
            self._cooling = 0 if ready else self._cooling + 1
            if self._cooling >= 2:
                self._shift_started = True
                self.log.info("  it started (slot %s is on cooldown after %.1f s) -> waiting for the titan form",
                              self.k["shift_skill"], waited)
        if waited > self.c.get("transform_seconds", 40) or not self._shift_started and waited > 2:
            self.log.info("no titan form after %.0f s -> going on with the gear", waited)
            self._shifting, self._cooling = None, 0
            return False
        self._stop_moving()
        if self._shift_started and self._hq_at is not None and not self._jumped:
            self._jumped = True
            self._leave_the_roof(frame)
        self.safety.progress()
        self.safety.sleep(0.1)
        return True

    def _leave_the_roof(self, frame):
        """The Colossal appears about 4 s after pressing 1, wherever we are then. In all five recordings the player jumped
        off the castle in the meantime, towards the titans."""
        seen = self._titans_around(frame)
        if seen:
            far = lambda a, b: abs(math.atan2(math.sin(a - b), math.cos(a - b)))
            self._turn_to(max((sum(o[2] for o in seen if far(o[0], t[0]) < math.radians(25)), -far(t[0], self._yaw), t[0]) for t in seen)[2])
        self._boost("off the roof of the headquarters, towards the titans", self.c.get("roof_degrees", 45))

    # -- titan form ------------------------------------------------------------
    def _titan_form(self, frame):
        """The Colossal titan: camera steeply down, stand still until most of the titans are stacked at the feet
        (_combo_due), then the first move. After that the moves of the combo titan_skills one after the other, each as soon as the game
        takes it, until all titans are gone. (Until 2026-12-22 it counted the titans around the feet and waited for a
        crowd: in the smoke it saw 0 and waited up to 11 s between two moves, or stomped at once with nobody there.)"""
        now = time.monotonic()
        titans = vision.find_titans(frame, self.cfg)
        self.last_titans = len(titans)
        self._ratio = frame.shape[1] / frame.shape[0]
        self._lock = None
        self._titan_seen = now
        self._used_by_hand(frame, now)
        near = math.radians(self.c.get("titan_near_degrees", 38))  # this far below the horizon = around our feet
        feet = [t for t in titans if self._direction(t.cx, t.cy)[1] > near]
        self._crowds = (self._crowds + [sum(vision.volume(t, titans) for t in feet)])[-5:]
        crowd = sorted(self._crowds)[len(self._crowds) // 2]
        if feet:
            self._feet_at = now
        if crowd > self._crowd[0]:
            self._crowd = (crowd, now)
        if self._gate and not self._titan_moves and self._titan_move(frame, now, crowd):
            return "titan_attack"
        due = self._titan_moves > 0 or self._combo_due(frame, now, titans, crowd)    # before the camera turns any further
        if self._hunt or self._far_off(now, titans):
            # The moves go on while it looks for the last ones and walks to them (until 2026-12-22 they stopped here for
            # good when no titan was recognised). On the way to one that it sees it saves them a little, until he is in reach.
            going = self._hunt and self._hunt["yaw"] is not None and self._hunt["down"] < math.radians(self.c.get("titan_hit_degrees", 18))
            wait = self.c.get("titan_going_seconds", 12) if going else 0
            if self._titan_move(frame, now, crowd, wait):
                return "titan_attack"
            return self._walk_to_the_last(frame, now)
        t, _ = vision.best_group(feet or titans)
        n = self._next(frame, "titan_skills")
        ahead = n is not None and n[1] in self.k.get("ahead_skills", ["3", "4"])  # only hits what is in front of us
        facing = True
        if t is not None:
            self.no_target_turns = 0
            yaw, pitch = self._direction(t.cx, t.cy)
            low, high = math.radians(self.c.get("titan_look_min", 45)), math.radians(self.c.get("titan_look_max", 60))
            turn, tilt = yaw - self._yaw, max(low, min(high, pitch)) - self._pitch
            # with a crowd all around there is nothing to turn to; only a lone one off to the side
            turn = math.atan2(math.sin(turn), math.cos(turn))
            facing = abs(turn) < math.radians(20)
            turn = 0 if crowd >= 4 and abs(turn) < math.radians(40) and not ahead else turn
            if max(abs(turn), abs(tilt)) > math.radians(3):
                self._turn(.7 * turn, .7 * tilt, focal(frame.shape[0]))
        if not due:
            self._stop_moving()
            if t is None and now - self._crowd[1] > 2:  # nobody on this side: look the other way
                self._crowd = (self._crowd[0], now)
                self._look_around(frame, 48)
            self.safety.sleep(0.1)
            return "titan_wait"
        # The moves reach far and smoke hides the titans, so don't wait until one is seen at the feet. Only when the last
        # few are in sight but far away, walk there for a while first.
        reach = math.radians(self.c.get("titan_reach_degrees", 28))
        far = titans and self.kills.left is not None and self.kills.left <= self.c.get("hunt_left", 8) \
            and all(self._direction(o.cx, o.cy)[1] <= reach for o in titans)
        if not far and (facing or not ahead) and self._titan_move(frame, now, crowd):
            return "titan_attack"
        if far and self._titan_move(frame, now, crowd, self.c.get("titan_walk_seconds", 8)):
            return "titan_attack"
        if now - self._feet_at < self.c.get("keep_hitting_seconds", 0.8):
            if feet and max(self._direction(o.cx, o.cy)[1] for o in feet) < math.radians(self.c.get("titan_walk_degrees", 55)):
                self._walk()  # none of them right at the feet: a few steps closer
            else:
                self._stop_moving()
            if n is None:
                self._clicks(self.c.get("titan_clicks", 2))
            return "titan_attack"
        if t is not None:
            self._walk()
            return "aim"
        return self._no_target(frame)

    def _stack_reset(self):
        """What _combo_due remembers, new with every titan form."""
        self._due = False           # the first move may start
        self._weak = 0              # readings in a row with too little health
        self._sights = []           # how many titans were in sight in the last few pictures, wherever they stand
        self._marks = []            # how many of their marks were around the feet the last few times
        self._stack = 0             # most titans around the feet so far, seen in several pictures
        self._marks_at = self._stack_said = -99.0

    def _combo_due(self, frame, now, titans, crowd):
        """Colossal, before the first move: start the combo now? As soon as most of the titans that are left stand around the
        feet, or the health is low, whichever comes first. (The night of 2026-12-22 waited for half of them as well: 46 of 71
        times they were there after 6.7 to 13.1 s.) What counts is the most so far: standing in one heap they hide each other.
        Not in the first titan_stack_least seconds: the slots come up, the camera turns down and nobody is there yet.
        And not for ever: titan_stack_seconds at most, and only titan_first_seconds when they can't be counted here, when just
        a few are left or when the combo was already running (the titan form was not recognised for a moment)."""
        if self._due:
            return True
        waited, left = now - self._titan_since, self.kills.left
        health = self._health(frame)
        if health is not None:
            self._weak = self._weak + 1 if health < self.c.get("titan_stack_health", .4) else 0
        self._sights = (self._sights + [sum(vision.volume(t, titans) for t in titans)])[-5:]
        seen, how = sorted(self._sights)[len(self._sights) // 2], ""
        if waited > 1.5 and len(self._crowds) >= 5:     # the first pictures are older than the turn of the camera
            self._stack = max(self._stack, crowd)
        if not seen and waited > 1.5:
            # One PC counted 0 in all of 372 titan forms: it seems that with low graphics settings the game draws no titans
            # that far below, only the white diamond over each of them.
            how = " (by their marks)"
            if now - self._marks_at > .5:
                near, self._marks_at = math.radians(self.c.get("titan_near_degrees", 38)), now
                self._marks = (self._marks + [sum(self._direction(x, y)[1] > near for x, y in vision.titan_marks(frame))])[-3:]
                if len(self._marks) >= 3:
                    self._stack = max(self._stack, sorted(self._marks)[1])
        share = self.c.get("titan_stack_share", .5)
        enough = max(3, share * left) if left is not None else max(8, share * seen)
        few = left is not None and left <= self.c.get("hunt_left", 8)
        longest = self.c.get("titan_first_seconds", 10)
        if seen >= 5 and not few and not self._combo_begun:
            longest = max(longest, self.c.get("titan_stack_seconds", 15))
        why = None
        if waited >= self.c.get("titan_stack_least", 3):
            if self._weak >= 5:     # about a second
                why = "low health"
            elif self._stack >= enough:
                why = "stacked"
            elif waited >= longest:
                why = "waited long enough"
        said = "%.0f of %s titans at the feet%s, %.0f in sight, health %s" % (
            self._stack, "?" if left is None else left, how, seen, "?" if health is None else "%.0f %%" % (100 * health))
        if why:
            self._due = True
            self.log.info("Colossal: the combo starts after %.1f s, %s: %s", waited, why, said)
            log.save_frame(frame, "screen_titan", ext="jpg", keep=3)    # these go first into Send logs
        elif now - self._stack_said >= 2.5:
            self._stack_said = now
            self.log.info("  waiting until the titans are stacked: %s", said)
        return self._due

    def _health(self, frame):
        """How full the health bar is, 0..1, or None when something covers it. hud["health"] leaves out the ends and the dark
        spots of the bar, so a full one is 87 to 97 % there. This one looks for the place where the red ends and the grey begins
        (all saved pictures: a full bar 99.6 to 100 %, the lowest one 3 %)."""
        H, W = frame.shape[:2]
        bar = np.median(frame[round(.7885 * H):round(.7965 * H) + 1, round(.3445 * W):round(.6555 * W)], axis=0).astype(np.int16)
        red = bar[:, 2] - bar[:, 1] >= 15       # filled: 24 and more, empty: 6 at most
        edge = int(np.argmax(np.concatenate([[0], np.cumsum(np.where(red, 1, -1))])))
        fits = (red[:edge].sum() + (~red[edge:]).sum()) / len(red)
        dark = (bar.max(axis=1) <= 110).mean()  # the whole bar is dark, fire and flashes over it are not
        return edge / len(red) if fits > .9 and dark > .9 and edge > .02 * len(red) else None

    def _titan_move(self, frame, now, crowd, wait=0):
        """The next move of the combo, over and over: as soon as one is ready and the last one is over (and at least wait
        seconds after it). True = pressed one."""
        # While a move plays the game ignores the keys. So press until the slot really goes on cooldown, instead of
        # once every titan_move_gap (that cost up to 3 s after the stomp).
        again, since = self._not_yet(frame, now), now - self._move_at
        quick = self._gate      # Shiganshina: the waves are there already when we stand, so no waiting at all
        if not again and self._titan_moves and since < max(wait, .4 if quick else self.c.get("titan_move_gap", 3.5)):
            return False
        if quick and now - self._titan_since < self.c.get("titan_quick_seconds", 3):
            n = self._next(frame, "titan_skills")
            if n is not None and n[1] not in self._once() and crowd < 2:
                near = math.radians(self.c.get("titan_hit_degrees", 18))
                crowd = sum(self._direction(x, y)[1] > near for x, y in vision.titan_tags(frame))
                if crowd < 2:
                    return False    # a stomp with nobody around: a moment later
        blind = False
        if not self._press_next(frame, "titan_skills"):
            # None of them looks ready. They come back about 30 to 40 s after they were used, so when that is over press
            # them anyway: should the slots be hard to read on some screen, the moves still go on.
            blind = since > self.c.get("titan_blind_seconds", 12) and self._press_oldest(now)
            if not blind:
                return False
        self._move_at = time.monotonic()
        self._used[self._pressed["key"]] = self._move_at
        if not again:
            self.log.info("Colossal: %s %s with about %.0f titans around the feet%s%s",
                          "first move" if self._titan_moves == 0 else "move", self._pressed["key"], crowd,
                          "" if self.kills.left is None else ", %d left" % self.kills.left,
                          " (it doesn't look ready, tried anyway)" if blind else "")
            self._titan_moves += 1
            self._combo_begun = True
        return True

    def _once(self):
        """Titan moves that are used only once per titan form: Heatwave (1) keeps burning after its cooldown is over, and
        pressing it again switches it off (the player, 2026-12-31 18:03). Not when there is nothing else in the combo."""
        combo, once = self.k.get("titan_skills") or [], self.k.get("titan_once", ["1"])
        return once if any(k not in once for k in combo) else []

    def _used_by_hand(self, frame, now):
        """Move 1 pressed by the player: that counts as well, or we would switch it off again."""
        for key in self._once():
            dark = key not in self._on and now - self._titan_since > 1 and not vision.skill_ready(frame, self.cfg, int(key))
            self._dark[key] = self._dark.get(key, 0) + 1 if dark else 0
            if dark and key in self._used:
                self._on.add(key)       # it went off. The cooldown can be over soon: kills make it shorter
            elif self._dark[key] >= 3:
                self._on.add(key)
                self._used[key] = now
                self.log.info("  titan move %s is on already", key)

    def _press_oldest(self, now):
        """Press the Colossal move that was used the longest time ago, when it must be ready again by now."""
        combo = self.k.get("titan_skills") or []
        again = [i for i, k in enumerate(combo) if k not in self._once()]
        if not again:
            return False
        at = min(again, key=lambda i: self._used.get(combo[i], -99.0))
        if now - self._used.get(combo[at], -99.0) < self.c.get("titan_cooldown_seconds", 42):
            return False
        self.inp.tap(combo[at])
        self._pressed = dict(which="titan_skills", at=at, key=combo[at], time=time.monotonic(), tries=99)
        self._combo_at["titan_skills"] = at + 1
        return True

    def _not_yet(self, frame, now):
        """The last Colossal move was pressed, but its slot is still ready: it did not go off."""
        p = self._pressed
        return p is not None and p["which"] == "titan_skills" and self._titan_moves > 0 and .4 < now - p["time"] < 5 \
            and p["tries"] < 20 and p["key"] not in self._on and vision.skill_ready(frame, self.cfg, int(p["key"]))

    # -- the last titans -------------------------------------------------------
    def _far_titan(self, frame, titan=False):
        """(yaw, pitch, height on the screen) of a titan to go to, looking about level, or None. Near ones by their
        outline, far ones by the white diamond the game draws over them, which is visible through hills too.
        titan = in titan form: also in the middle of the screen, because the one he walks to is right there."""
        tags = [] if not self._gate else [self._direction(x, y) for x, y in vision.titan_tags(frame)] if titan else \
            [t for t in self._tags_around(frame) if not self._behind_the_wall(*t)]     # those over there: see _to_the_other_side
        seen = [(*t, 0.0) for t in tags] or [(*self._direction(t.cx, t.cy), t.box[3]) for t in vision.find_titans(frame, self.cfg)
                if not (.4 < t.cx < .6 and .44 < t.cy or .43 < t.cx < .57 and .38 < t.cy and t.box[3] < .1)]  # our own back
        if self._gate and not titan:
            seen = [t for t in seen if not self._behind_the_wall(t[0], t[1])]
        h = self._hunt
        off = lambda t: abs(math.atan2(math.sin(t[0] - h["yaw"]), math.cos(t[0] - h["yaw"])))
        if not seen or titan and h["yaw"] is not None and min(map(off, seen)) >= math.radians(30):
            seen = [(*self._direction(x, y), 0.0) for x, y in vision.titan_marks(frame, titan)]
        if titan and (self._avoid or self._fixed):
            turn = lambda a: abs(math.degrees(math.atan2(math.sin(a), math.cos(a))))
            bad = self._avoid[0] if self._avoid and time.monotonic() < self._avoid[1] else None
            seen = [t for t in seen if not (bad is not None and turn(t[0] - bad) < 15) and not any(
                turn(t[0] - self._yaw - x) < 1.5 and turn(t[1] - self._pitch - y) < 1.5 for x, y in self._fixed)]
        if h and h["yaw"] is not None:  # stay with the same one
            seen = [t for t in seen if off(t) < math.radians(30)]
            return min(seen, key=off) if seen else None
        return max(seen, key=lambda t: (t[2], t[1])) if seen else None  # the nearest

    def _far_off(self, now, titans):
        """Titan form: only a few left and none of them in sight."""
        left = self.kills.left
        return self.c.get("hover", False) and self.c.get("hunt", True) and self._titan_moves >= 2 and not titans and left is not None \
            and 0 < left <= self.c.get("hunt_left", 8) and now - max(self._feet_at, self._move_at) > 3

    def _look_for_it(self, frame, now, begin, titan=False):
        """Look about level and turn around until a titan is found, then keep looking at it. Returns it, or None =
        not yet (this picture is used up)."""
        level = math.radians(self.c.get("hunt_degrees", 12))
        h = self._hunt
        if not titan and self._first_part() and (h is None or h.get("steep")) and self._up.h is not None and self._up.h > (250 if h is None else 120):
            level = math.radians(self.c.get("hunt_steep_degrees", 40))      # from up here that shows the ones at our feet and those far away
        if h is None:
            self.log.info("%s: %s titans left, none in sight -> looking for them", begin, self.kills.left or "some")
            log.save_frame(frame, "hunt", ext="jpg", keep=40)
            self._stop_moving()
            # the way back up cuts a look around short, so go on where the last one ended instead of starting over
            turns, best = self._looked[:2] if now - self._looked[2] < 10 else (0, None)
            h = self._hunt = dict(since=now, turns=turns, best=best, yaw=None, seen=now, down=0.0, steep=True)
            if self._goal and now - self._goal[1] < 12 and self._goal[2] == self.kills.done:
                h["yaw"] = self._goal[0]    # on to the same one, not back and forth between two
                self._turn_to(h["yaw"])
        if abs(self._pitch - level) > math.radians(2):
            self._look_at_pitch(level)
            self.safety.sleep(.15)
            return None
        self._yaw_seen, self._pitch_seen = self._yaw, self._pitch
        t = self._far_titan(frame, titan)
        around = self._all_around() or titan and self.kills.left == 1   # the only one: no nearer one to look for
        if t is not None and h["yaw"] is None and t[1] < math.radians(self.c.get("hunt_sure_degrees", 9)) and not around:
            # far away: maybe there is a nearer one in another direction (it flew back and forth between two)
            if h["best"] is None or t[1] > h["best"][1]:
                h["best"] = t
            t = None
        if h["best"] is not None and around and (t is None or titan and t[1] < h["best"][1]):
            t, h["best"] = h["best"], None
        if t is None:
            # Colossal: the crosshair, his own head and the smoke hide the one he walks to for some seconds, so go on that way
            hidden = titan and self._goal and self._goal[2] == self.kills.done
            if h["yaw"] is not None and now - h["seen"] < (self.c.get("titan_lost_seconds", 4) if hidden else 1.0):
                self.safety.sleep(.05)
                return None
            h["yaw"] = None
            h["turns"] += 1
            self._stop_moving()
            self._turn(math.radians(self.c.get("hunt_turn_degrees", 60)), 0)
            self.safety.sleep(.15)
            return None
        if h["yaw"] is None:
            self.log.info("  there is one, %.0f degrees to the right and %.0f down%s", math.degrees(t[0] - self._yaw),
                          math.degrees(t[1]), "" if t[2] else " (only its mark)")
            log.save_frame(frame, "hunt", ext="jpg", keep=40)
            h["gain"] = t[1], now       # how far down it was seen at most, and when that grew the last time
        h.update(yaw=t[0], down=t[1], seen=now, turns=0, best=None)
        self._goal = t[0], now, self.kills.done
        self._turn_to(t[0])
        return t

    def _all_around(self):
        """Looked in every direction since we came here."""
        return self._hunt["turns"] * self.c.get("hunt_turn_degrees", 60) >= 350

    def _walk_to_the_last(self, frame, now):
        """Colossal: walk to the titan that is left, then fight as usual."""
        if self._hunt and now < self._hunt.get("aside", 0):
            self._walk()
            self.safety.sleep(.05)
            return "hunt"
        t = self._look_for_it(frame, now, "Colossal", True)
        h = self._hunt
        if t is None:
            if self._all_around() and h["best"] is None:    # nobody: some steps ahead and look again
                h["turns"] = 0
                self._rounds += 1       # in a growing square, not on and on against the same rock or the end of the map
                if self._rounds in (3, 5, 8, 11, 15):
                    self._turn(math.radians(90), 0)
                self._walk()
                h["aside"] = now + 2.5
            return "hunt"
        if t[1] > math.radians(self.c.get("titan_near_degrees", 38)):
            self._hunt, self._feet_at = None, now
            self._stop_moving()
            self._look_at_pitch(math.radians(52))
            self.safety.sleep(.1)
            return "hunt"
        if t[1] > h["gain"][0] + math.radians(2.5):
            h["gain"] = t[1], now
        elif now - h["gain"][1] > self.c.get("titan_stuck_seconds", 20):
            # 2026-12-29: in 4 of 5 missions that took too long he walked the same way for more than a minute, until the titan
            # form was over. Something is in the way, or it is no titan: some steps to the side, then look for one elsewhere
            self.log.info("  not getting any nearer to it -> to the side, and looking elsewhere")
            log.save_frame(frame, "hunt_stuck", ext="jpg", keep=20)
            self._avoid = t[0], now + 25
            self._fixed.append((t[0] - self._yaw_seen, t[1] - self._pitch_seen))
            self._goal = None
            h.update(yaw=None, best=None, turns=0, aside=now + self.c.get("titan_aside_seconds", 4))
            self._turn(math.radians(90), 0)
        self._walk()
        self.safety.sleep(.05)
        return "hunt"

    def _last_ones(self):
        """On the gear after the titan form: only a few titans are left, and they may stand anywhere. In Shiganshina all of
        the first part has to be killed on the gear, so there it is like that at the end of it."""
        return (self._shifted or self._gate and self._gathered and self._gate_thin() or self._fetching()) and self.c.get("hunt", True) and self.kills.left != 0

    def _gate_thin(self):
        """Shiganshina, first part: few are left, or nothing was hit for a while. Until then it is the fight of Outskirts, always
        the next spear or skill. (2026-12-31 17:40: after one spear it flew off to look for titans in the fog, with 25 of
        them right below, and landed between them.)"""
        k = self.kills
        if self._hq_at is not None or k.left is not None and k.left <= self.c.get("hunt_left", 8):
            return True
        now = time.monotonic()
        last = max(self._gathered_at, k.changed_at or 0, self._hit_at or 0)
        return now - last > self.c.get("gate_quiet_seconds", 12)

    def _watch_bar(self, now, bar):
        """Before the titan form: when did the shift bar grow the last time? Every hit fills it a little. One odd reading
        does not count, so it has to stand there twice."""
        most, last = self._grown
        if min(bar, last) > most + .015:
            most, self._hit_at = min(bar, last), now
        self._grown = most, bar

    def _fetching(self):
        """Before the titan form, and nothing was hit for fetch_quiet_seconds: perhaps nobody is left below us although the
        bar is not full (2026-12-23 15:50: 16 killed, 73 %, then two skills and two spears on the empty ground). So look
        first, and when nobody is there go to the next titans. Only once the first ones had time to come."""
        now = time.monotonic()
        return self.c.get("fetch_more", False) and self._gathered and self._hit_at is not None and not self._gate \
            and not self._shifted and self._shifting is None and not self._shift_due and self._gas > self.c.get("hunt_gas", .12) \
            and now - self._hit_at > self.c.get("fetch_quiet_seconds", 1.2) \
            and self._fetched < self.c.get("fetch_times", 3) and (self._fetched or now - self._gathered_at > self.c.get("fetch_after_seconds", 12))

    def _fetch(self, frame, now):
        """The way to them: high enough look around once, then boost to the side with the most titans (twice when
        they are far away) and end it like the gathering at the start, camera down and backflips, so that they come
        together below us. None = not now."""
        h, up = self._hunt, now - max(self._flipped_at, self._boosted_at)
        level = math.radians(self.c.get("hunt_degrees", 12))
        if h is None:
            if self._beat is not None or self._shift_due or self._below_none < 3 or now < self._hunt_again:
                return None
            if up > 1.6 and not (self._confirmed(now) and self._up.at(1.3) > 130):
                return None     # too low to look around: after the next backflip
            self.log.info("nobody left below us and the shift bar only at %.0f %% -> looking for more titans", 100 * self._grown[0])
            log.save_frame(frame, "fetch", ext="jpg", keep=40)
            self._stop_moving()
            self._let_go_hooks()
            self._hunt = dict(since=now, seen=[], views=0, boosts=0, most=0, turns=0, best=None)
            self._look_at_pitch(level)
            self.safety.sleep(.15)
            return "hunt"
        if self._shift_due:     # the last ones filled it after all
            return self._end_hunt(now, 0)
        if not h["most"]:
            f = focal(frame.shape[0])
            titans = [t for t in vision.find_titans(frame, self.cfg)
                      if not (.4 < t.cx < .6 and .44 < t.cy or .43 < t.cx < .57 and .38 < t.cy and t.box[3] < .1)]   # our own back
            h["seen"] += [(*self._direction(t.cx, t.cy, f), vision.volume(t, titans)) for t in titans]
            # far ones are too small for the outline finder, but some have the white diamond over them
            h["seen"] += [(*self._direction(x, y, f), 1.0) for x, y in vision.titan_marks(frame)
                          if all(abs(x - t.cx) > .03 or not -.02 < t.cy - y < .08 for t in titans)]
            h["views"] += 1
            if h["views"] < 4 and up < 3:
                self._turn(math.radians(90), 0)
                self.safety.sleep(.15)
                return "hunt"
            off = lambda t, yaw: abs(math.degrees(math.atan2(math.sin(t[0] - yaw), math.cos(t[0] - yaw))))
            count = lambda yaw: sum(t[2] * (1 if off(t, yaw) < 25 else .5) for t in h["seen"] if off(t, yaw) < 50)
            if h["seen"]:
                to = max(h["seen"], key=lambda t: count(t[0]))
                down = max(math.degrees(t[1]) for t in h["seen"] if off(t, to[0]) < 25)
                h["most"] = 1 if down > self.c.get("hunt_close_degrees", 20) else self.c.get("fetch_boosts", 3)
                self._turn_to(to[0])
                self.log.info("  most of them, about %.0f, are %.0f degrees to the right of the way we started, the nearest %.0f down",
                              count(to[0]), math.degrees(math.atan2(math.sin(to[0]), math.cos(to[0]))), down)
            else:
                h["most"] = self.c.get("fetch_boosts", 3)       # most of them stand on the right side of the map
                self._turn_to(math.radians((60, -90, 180)[self._fetched % 3]))
                self.log.info("  nobody to be seen from here -> to the %s", ("right", "left", "back")[self._fetched % 3])
        since = now - self._boosted_at
        if h["boosts"] < h["most"]:
            if not h["boosts"] or since > self.c.get("boost_every_seconds", 2.5) and self._gas_ok or since > 5:
                h["boosts"] += 1
                return self._boost("  boost %d of %d to them" % (h["boosts"], h["most"]), self.c.get("route_degrees") or self.c.get("hunt_boost_degrees", 25))
        elif since > self.c.get("after_last_boost_seconds", 1.0):
            self._fetched += 1
            self._hunt, self._hunt_again, self._below_none = None, now + self.c.get("fetch_wait_seconds", 8), 0
            self._up.clear()
            self._spear.clear()
            self._stop_moving()
            self._look_at_pitch(UP_LIMIT)
            self._idle = self._empty = 0
            if self._full_since is None:    # else 1 is being pressed already, that needs the fight
                self._gathered, self._gather = False, dict(stage="flips", flips=0, boosts=h["boosts"], since=h["since"], since_flips=now)
            return "gather"
        self._walk()
        self.safety.sleep(.03)
        return "hunt"

    def _look_below(self, frame, now):
        """After the titan form: is there anybody below us at all? Looked at a few times a second, straight down."""
        if now - self._below_look < (.4 if self._check is None and not self._stack_first() else self.c.get("stack_look_seconds", .1)) or self._pitch < math.radians(70) or self._up.h is not None and self._up.at(.2) < 100:
            return  # it takes a moment, not now when we have to backflip any time
        self._below_look = now
        if self._gate and self._hq_at is None:
            return self._look_below_gate(frame, now)
        if vision.heap_below(frame, self.cfg) is not None or any(
                .2 < t.cx < .8 and t.box[3] >= (.07 if .43 < t.cx < .57 and .45 < t.cy < .65 else .03)  # .07: our own back
                for t in vision.find_titans(frame, self.cfg)) or not self._shifted and vision.skin_below(frame):
            self._below_at = self._below_seen = now
            self._near_rounds = self._below_none = 0
        elif self._confirmed(now) and self._up.h < self.c.get("fetch_look_height", 330):
            self._below_none += 1       # from higher up a small heap is too pale to be sure (4 pictures from 400 and more)

    def _tags_around(self, frame):
        """[(yaw, pitch)] of the marks over the titans, while we fly (the game then shows a wider picture)."""
        f = 720 / math.tan(math.radians(gate.FLYING / 2))
        return [self._direction(x, y, f) for x, y in vision.titan_tags(frame)]

    def _away(self, pitch):
        """How far away on the ground is what we see that far below the horizon?"""
        high = self._up.at(0) if self._up.h is not None else 400
        return max(50, high) / math.tan(max(.05, min(pitch, math.radians(89.9))))

    def _look_below_gate(self, frame, now):
        """Shiganshina outside the wall: the marks over the titans say who is below us and who stands aside. Skin and
        outlines are only for when there are no marks at all: in the fog our own wings and the damage numbers looked like
        titans and the last ones, a bit aside, were not seen (run of 2026-12-31 17:46)."""
        tags = self._tags_around(frame)
        if tags:
            self._tagged += 1
            here = [t for t in tags if not self._behind_the_wall(*t)]
            if here and self._stack_first() and now - self._placed > 1.5 and now - self._place_tried > 1 and math.cos(max(here, key=lambda t: t[1])[0]) < -.5 \
                    and self._find_place(frame, now):       # on the side of the wall: in front of it, or behind it?
                here = [t for t in here if not self._behind_the_wall(*t)]
            if not here:
                self._other = [t for t in self._other if now - t < 3] + [now]
                if self._check is not None:
                    self._check["clear"] += 1
                return
            self._other, self._here_at = [], now
            yaw, pitch = max(here, key=lambda t: t[1])
            away = self._away(pitch)
            if away > self._below_reach():
                self._aside = yaw, away, now, self._aside[3] if self._aside and now - self._aside[2] < 3 else now
                if self._check is not None:
                    if self._near_stack(away):
                        self._check.update(clear=0, flips=0)
                    else:
                        self._check["clear"] += 1
                return
            self._aside = None
        elif self._tagged >= 3 and (self._first_part() or self._up.h is not None and self._up.at(0) < 400) \
                or not (vision.skin_below(frame) or vision.heap_below(frame, self.cfg) is not None):
            if self._check is not None and not vision.washed_out(frame, self.cfg):
                self._check["clear"] += 1
            return
        if self._check is not None and self._check["flips"]:
            self.log.info("  there is still one below us -> on with the fight")
        self._check = None
        self._below_at = self._below_seen = now
        self._near_rounds = self._below_none = 0

    # -- which side of the wall ------------------------------------------------
    def _past_wall(self, x, z):
        """How far outside of the wall a place is (minus = in the town). After the boost and the backflip we are about
        wall_behind outside of it, and it bends back to both sides."""
        return z + self.c.get("wall_behind", 130) + min(x * x / 2500, 400)

    def _behind_the_wall(self, yaw, pitch):
        """Is what we see there on the other side of the wall? The marks shine through it. Right at the wall we can't be sure:
        then it counts as our side, and _no_use finds out."""
        if self._hq_at is not None or not self._gathered or self._sure_inside():
            return False
        far = self._away(pitch)
        unsure = self.c.get("wall_unsure", 80)
        if not self._inside and time.monotonic() - self._placed < 3:    # the ground has just told where we are
            unsure = self.c.get("wall_unsure_placed", 20)
            far *= max(.5, 1 - 45 / max(100, self._up.at(0) if self._up.h is not None else 400))    # the mark is not on the ground
        there = self._past_wall(self._spot[0] + far * math.sin(yaw), self._spot[1] + far * math.cos(yaw))
        return there > unsure if self._inside else there < -unsure

    def _cross_due(self, now):
        """The last ones are on the other side: seen there for a while, or we hit nothing here although their marks are close."""
        if self._cross or not self._gate or self._hq_at is not None or not self._gathered or self._beat is not None \
                or self._gas < self.c.get("hunt_gas", .12) or now - self._crossed_at < 8 or not self._last_ones() \
                or self._spear.flying(now) or self._spear.there(now):
            return None
        if self._stack_first():
            return "the stack is dead for sure, so the rest must be" if self._sure_dead() else None
        if self._sure_inside():
            return None
        if len(self._other) >= 4 and self._other[-1] - self._other[0] > .8 and now - self._other[-1] < 1:
            return "the last ones are"
        if self._empty >= self.c.get("cross_empty_uses", 4) and self._tagged >= 3 and now - self._crossed_at > 40 \
                and abs(self._past_wall(*self._spot)) < 450:
            return "nothing hits them here, so they must be"
        return None

    def _stack_first(self):
        """Who is not in the stack stands inside the wall (the player, 2026-12-31 21:36; the minute before it looked for the last one
        outside for a minute). So no looking around out here: when nobody is below us any more, over the wall. Only once: if nobody is
        found in there either, both sides count."""
        return self._first_part() and not self._inside and not self._visits and self.kills.left is not None \
            and 0 < self.kills.left <= self.c.get("hunt_left", 8)

    def _near_stack(self, away):
        """One outside of the wall, only a bit aside: it still belongs to the stack (not more than twice, our idea of the place is rough)."""
        return self._stack_first() and away < self.c.get("stack_room", 400) and self._stack_overs < 2

    def _sure_dead(self):
        c = self._check
        return c is not None and c["clear"] >= self.c.get("stack_clear_looks", 5) and time.monotonic() - c["since"] > self.c.get("stack_clear_seconds", .7) \
            and (self._up.h is None or self._up.at(0) < 850)        # from higher up the marks get too small

    def _make_sure(self, now):
        """No mark below us any more: is the stack really dead? Two titans were still there when we left it (2026-12-31 21:52:43). So
        backflip twice and look straight down all the time meanwhile (the player, 2026-12-31 21:55). Any mark = on with the fight."""
        if not self._stack_first() or self._beat is not None or self._spear.flying(now) or self._spear.there(now) or self._late is not None:
            self._check = None
            return None
        c = self._check
        if c is None:
            if not self._nobody_below(now, .6):
                return None
            self._check = c = dict(flips=0, clear=0, before=0, after=0, flip=self._flipped_at, since=now)
            self.log.info("  no mark below us any more -> a few more looks")
        if self._flipped_at != c["flip"]:
            c.update(flip=self._flipped_at, flips=c["flips"] + 1, before=c["clear"])
        # the marks are drawn over everything, so several clear looks in a row are enough: two backflips as well took 15 s on
        # 2027-01-01 13:42:28, and the player leaves a second after the last one is dead. Only not fall between them meanwhile
        low = self._up.v < 0 and self._up.at(.1) < self.c.get("stack_low", 220) if self._confirmed(now) else now - self._flipped_at > 3
        if self._gas_ok and now - self._flipped_at > 1 and low:
            self._let_go_hooks()
            return self._flip_up("nobody below us")
        self._let_go_hooks()
        return self._wait()

    def _only_shift(self, hud, now):
        """From the second cutscene on nothing but the key that transforms, until it has started (the player, 2026-12-31 21:56): a
        spear thrown as soon as the bars were back held it up for 2.5 s (21:53:24)."""
        if not self._gate or self._shifted:
            return False
        if self._hq_at is None:
            return self._gathered and self._skipped_at > self._gathered_at and now - self._skipped_at < 6
        return now - self._hq_at < self.c.get("hq_only_shift_seconds", 12) and (
            hud["shift"] is None or hud["shift"] >= min(1.0, self.c["shift_at_fraction"]) - .02)

    def _sure_inside(self):
        """Just gone over into the town for the last ones: they are in here with us, whatever our rough idea of the place says."""
        return self._inside and self._visits == 1 and self._first_part() and time.monotonic() - self._crossed_at < self.c.get("inside_first_seconds", 45)

    def _to_the_other_side(self, why, now, inside=None):
        """The way the player wants it (2026-12-31 18:29): boost up until we are above the wall, then straight over it, and look
        for them from there."""
        self.log.info("%s titans left, %s %s the wall -> up and over it", self.kills.left or "some", why,
                      "inside" if inside or inside is None and not self._inside else "outside")
        self._visits += 1
        self._hunt = self._beat = self._aside = self._goal = self._check = None
        self._other, self._empty, self._idle = [], 0, 0
        self._spear.clear()
        self._let_go_hooks()
        self._stop_moving()
        self._cross = dict(inside=not self._inside if inside is None else inside, since=now, step="up", ups=0, flats=0, highs=[],
                           far=None, high=None)
        return "cross"

    def _cross_on(self, frame, now):
        c, since = self._cross, now - self._boosted_at
        if self.kills.left == 0 or self._hq_at is not None or now - c["since"] > 30:
            self._cross, self._crossed_at = None, now
            self._camera_down()
            return None
        moving = c["ups"] or c["flats"]
        ready = self._gas_ok and (since > 2.2 if moving else now - max(self._flipped_at, self._boosted_at) > 1.2) \
            or since > 5 and now - self._flipped_at > 3
        way = c.get("way", math.pi) if c["inside"] else 0.0
        out = self._past_wall(*self._spot) * (1 if c["inside"] else -1)     # how far it is to the wall (minus = over it)
        if c["step"] == "up":
            if c["ups"] and since < self.c.get("boost_hold_seconds", 1.0) + .1:     # it pushes us to where we look
                self._walk()
            elif self._pitch < UP_LIMIT - .02:
                self._stop_moving()
                self._camera_down()
                c.update(highs=[], down=now)
            else:
                if c["inside"] and now - c.setdefault("down", now) > .15 and c.get("looked_at") != c["ups"] and now - c.get("place_at", -9.0) > .15:
                    c["place_at"] = now
                    seen = self._find_place(frame, now)
                    if seen or now - c["down"] > 3:
                        c["looked_at"] = c["ups"]       # once for each boost
                    if seen:
                        way, out = self._to_the_hole(), seen[1]
                        c.update(way=way, placed=True)
                        c["highs"] = (c["highs"] + [seen[0]] * 2)[-3:]
                        c.setdefault("pts", []).append((now, seen[0]))
                        self.log.info("  the ground shows: %.0f outside of the wall, the hole is %.0f degrees to the %s, %.0f high", out,
                                      abs(math.degrees(way)), "right" if way > 0 else "left", seen[0])
                        # turn to the hole, but keep looking down and check it on the ground before the boost: half a turn came out 46
                        # degrees too far on 2027-01-01 14:04, and it boosted at once, past the hole
                        if out < -60:       # that boost took us over the wall already (2027-01-01 15:11:28: it flew back to the wall from there)
                            self.log.info("  we are over the wall already -> straight down")
                            c.update(step="over", low=now, sure=True)
                            self._up.clear()
                            return "cross"
                        off = math.degrees(math.atan2(math.sin(way - self._yaw), math.cos(way - self._yaw)))
                        now = time.monotonic()
                        if abs(off) < 5 or c.get("turns", 0) >= 4:
                            if not c.get("aimed"):
                                self.log.info("  the hole is straight ahead now (%.0f degrees off)", abs(off))
                            c["aimed"] = True
                        else:
                            self._turn_to(way)
                            now = time.monotonic()
                            c.update(turns=c.get("turns", 0) + 1, looked_at=None, place_at=now + .1, aimed=False)
                high = self._sure_height(frame) if now - c.setdefault("down", now) > .15 else None
                if high is None and self._dist == float("inf") and self._dist_sure > .6 and now - self._dist_at < .1:
                    high = 1300     # nothing within reach below us
                if high is not None:
                    c["highs"] = (c["highs"] + [high])[-3:]
                    if high < 1300:
                        c.setdefault("pts", []).append((now, high))
                h = sorted(c["highs"])
                h = h[len(h) // 2] if len(h) >= 2 else None
                wall = self.c.get("wall_height", 460) + self.c.get("cross_above", 120)
                # give the ground a second look or two before a boost up that we may not need
                # and then first look where the hole is, and check that we look at it
                searching = c["inside"] and not c.get("aimed") and self.c.get("ground_map", True) \
                    and now - c["down"] < (3 if h is not None and h > wall else 1.2)
                if ready and now - c["down"] > .4 and not searching:
                    if h is not None and h > self.c.get("cross_highest", 1150) and now - c["down"] < 5:
                        pass        # so high up that we would not see them from there: fall first
                    elif (h is not None and h > wall or h is None and c["ups"] >= 2) and self._facing_sure and not c.get("blind"):
                        # the camera was turned by us alone, so the wall is right behind us (or in front, seen from the town): no measuring,
                        # that took 1.5 s and 300 of our height, and close to the wall it was not to be seen anyway
                        c.update(step="over", high=h, sure=True)
                        least = self.c.get("cross_least", 350)      # rather a bit too far into the town than on the wall
                        if out < least and not c.get("placed"):
                            self._spot[1] += (least - out) * (1 if c["inside"] else -1)
                        self._turn_to(way)
                        if c.get("aimed"):
                            self._look_at_pitch(-math.radians(self._over_up(self._high_now(c, time.monotonic()), c["far"])))
                            c.update(step="view", view_at=time.monotonic())
                            return "cross"
                        return self._across(c, "%s high, looking above the hole in the wall" % ("?" if h is None else "%.0f" % h))
                    elif h is not None and h > wall or h is None and c["ups"] >= 2:
                        c.update(step="see", high=h, looks=0)
                        self._turn_to(way)
                        self.log.info("  %s high, above the wall now: how far away is it?", "?" if h is None else "%.0f" % h)
                        return "cross"
                    elif c["ups"] >= 6:
                        self._cross, self._crossed_at = None, now
                        return None
                    else:
                        c["ups"] += 1
                        c["highs"] = []
                        # not into the wall when we are right beside it
                        self._turn_to(way if out > 300 else way + math.pi)
                        return self._boost("up above the wall: boost %d (%s high)" % (c["ups"], "?" if h is None else "%.0f" % h),
                                           self.c.get("cross_up_degrees", 75) if h is None or wall - h > 200 else 45)
        elif c["step"] == "view":       # the camera stands still above the hole before we go
            if now - c["view_at"] > self.c.get("hole_look_seconds", .25):
                c["step"] = "over"
                log.save_frame(frame, "hole", ext="jpg", keep=10)
                h = c["high"]
                return self._across(c, "%s high, looking above the hole in the wall" % ("?" if h is None else "%.0f" % h))
        elif c["step"] == "see":        # the wall itself says how far it is: our own idea of where we are was 500 wrong (19:00)
            # three looks that meet it when it is 300 to 480, 480 to 760 or 760 to 1200 away
            pitch = self._pitch
            self._stop_moving()
            if c.get("looked") != c["looks"]:
                high = max(560, self._high_now(c, now) or 800)
                self._look_at_pitch(min(UP_LIMIT, math.atan2(high - 460, (480, 760, 300)[c["looks"]])))
                c.update(ahead=[], at=now, looked=c["looks"])
            elif now - c["at"] > .12:
                self._read_ahead(frame, c["ahead"], now)
                far = self._wall_in(c["ahead"], self._high_now(c, now), pitch) if len(c["ahead"]) >= 3 or now - c["at"] > .4 else None
                if far is not None and far < 1300:
                    c["far"], c["far_at"] = far, now
                if far is not None and far < 1300:
                    c.update(step="sides", sides=[], ahead=[], at=now)
                    self._turn_to(way - SIDE)
                elif c["looks"] >= 2 and (far is not None or now - c["at"] > .4):
                    c.update(step="over", blind=c.get("blind", 0) + 1)
                    return self._across(c, "the wall is ? away")
                elif far is not None or now - c["at"] > .4:
                    c["looks"] += 1
        elif c["step"] == "sides":      # is it as far on the left as on the right? Else we don't look straight at it
            if now - c["at"] > .12:
                self._read_ahead(frame, c["ahead"], now)
                far = self._wall_in(c["ahead"], self._high_now(c, now), self._pitch)
                if far is not None or now - c["at"] > .3:
                    c["sides"].append(far if far is not None and far < 1300 else None)
                    if len(c["sides"]) == 1:
                        self._turn_to(way + SIDE)
                        c.update(ahead=[], at=now)
                        return "cross"
                    self._face_the_wall(c)
                    self._turn_to(way)
                    c["step"] = "over"
                    c["far_at"] = now
                    self._spot = [0.0, (c["far"] if c["inside"] else -c["far"]) - self.c.get("wall_behind", 130)]
                    return self._across(c, "the wall is %.0f away" % c["far"])
        elif c["far"] is None and 0 < c.get("blind", 0) < 4 and c["inside"] and not self._inside \
                and (self._high_now(c, now) or 700) > 560:
            # not to be seen: more than 1300 away, or we look past it. One boost, then look again, or we fly in any direction
            # (the camera turns during some skills)
            if since > self.c.get("boost_hold_seconds", 1.0) + .1:
                self._stop_moving()
                if ready:
                    c.pop("down", None)     # first how high we are now: without that the distance comes out wrong
                    c.update(step="up", highs=[], pts=[], looks=0, looked=None, clear=None, view_now=None)
            else:
                self._walk()
        elif c["far"] is not None or c.get("clear"):
            did = self._cross_by_sight(frame, c, now, way, ready)
            if did:
                return did
        else:
            if since > self.c.get("boost_hold_seconds", 1.0) + .1 and "low" not in c and not c.get("sure") and self._watch_the_wall(frame, c, now) is not None:
                self.safety.sleep(.02)
                return "cross"
            if c.get("placed"):
                did = self._on_the_way(frame, c, now, way, since, ready)
                if did:
                    return did
            elif out > -(self.c.get("cross_past", 150) if not c.get("sure") else 40) and c["flats"] < 3:
                if ready:
                    return self._across(c, "not far enough yet")
            elif since > self.c.get("cross_glide_seconds", 2.4) and "low" not in c:     # how high are we here?
                c["low"] = now
                self._stop_moving()
                self._up.clear()
                self._camera_down()
            elif "low" in c and self._low_enough(c, now):
                return self._crossed(frame, c, now)
            if "low" not in c:
                self._walk()
        self.safety.sleep(.03)
        return "cross"

    def _on_the_way(self, frame, c, now, way, since, ready):
        """Over the wall, when the ground has told where we were: the boost has pushed us for a second, then look down. Still the ground
        outside below us = one more boost the same way when we are still in front of the wall, else straight down, without gliding."""
        if "low" in c:
            if now - self._place_tried > .5 and not (self._up.h is not None and self._up.h < 350):   # where do we come down?
                seen = self._find_place(frame, now)
                if seen:
                    self._up.step(now, seen[0])
                now = time.monotonic()
            if self._low_enough(c, now):
                self._let_go_hooks()
                return self._crossed(frame, c, now)
            if self._up.h is None or self._up.h > self.c.get("cross_look_height", 600) + 50:
                self._pull(walk=False)
            self.safety.sleep(.01)
            return "cross"
        if since <= self.c.get("boost_hold_seconds", 1.0) + .1:
            return None
        self._walk()
        if self._pitch < UP_LIMIT - .02:
            self._camera_down()
            c.update(turned=now, out=None)
            return "cross"
        if now - c["turned"] > .12 and now - self._place_tried > .1:
            high, seen = self._sure_height(frame), self._find_place(frame, now)
            if seen:
                c["out"], c["out_at"] = seen[1], now
                high = seen[0]
            if high is not None and high < 1300:
                c["pts"] = c.get("pts", []) + [(now, high)]
        # about so far from the wall now: seen a moment ago, or from where we were and how far a boost takes us
        if c.get("out") is not None:
            left = c["out"] - self._boosted_so_far(time.monotonic() - self._boosted_at) + self._boosted_so_far(c["out_at"] - self._boosted_at)
        else:
            left = self._past_wall(*self._spot) + 500 - self._boosted_so_far(since)     # _moved has counted the whole boost already
        # the way the player does it (recording of 2027-01-01 13:52, second 55): above the hole look down and grapple down at once, so that we
        # land 200 behind it, where the last ones stand. We still fly on for a moment: how far depends on how fast we are
        speed = self.c.get("wall_boost_speed", 290) * math.exp(-since / 4)
        deep = max(0, min(200, self.c.get("hole_land", 200) - 1.3 * speed))
        high = self._high_now(c, now)
        if high is not None and high < 700:     # not onto the top of the wall
            deep = max(deep, 90)
        if left > -deep and since < 6:
            if not ready or left < 250 or c["flats"] >= 4:
                return None         # W is held, that takes us over it
            self._turn_to(way)
            fresh = c.get("pts") and now - c["pts"][-1][0] < .7
            if fresh and self._high_now(c, now) < self.c.get("wall_height", 460) + 40:     # we would fly into it
                c.update(step="up", ups=0, highs=[], pts=[], looked_at=None)
                c.pop("down", None)
                return None
            return self._across(c, "the wall is still %.0f away" % left)
        c["low"] = now
        self.log.info("  above the hole after %.1f s (%.0f %s) -> straight down", since, abs(left), "before it" if left > 0 else "behind it")
        self._stop_moving()
        self._up.clear()
        return "cross"

    def _face_the_wall(self, c):
        """The game turns the camera during some skills, and nothing told us: in the run of 2026-12-31 19:00 we crossed the wall
        at 45 degrees and came down in front of it. Three distances to it say where straight ahead really is."""
        left, right = (None if d is None else c["far"] / d for d in c["sides"])
        cos, sin = math.cos(SIDE), math.sin(SIDE)
        if left and right:
            off = (right - left) / (right + left) * cos / sin
        elif left or right:
            off = ((right or left) - cos) / sin * (1 if right else -1)
        else:
            return
        off = math.atan(max(-1.5, min(1.5, off)))
        if abs(off) > math.radians(10):
            self.log.info("  the camera was turned %.0f degrees to the %s -> set right", abs(math.degrees(off)), "left" if off > 0 else "right")
            self._yaw -= off
            c["far"] *= math.cos(off)

    def _boosted_so_far(self, seconds):
        """How far a flat boost has carried us after that time: it starts fast and loses a quarter of it every second."""
        return 4 * self.c.get("wall_boost_speed", 290) * (1 - math.exp(-max(0, seconds) / 4))

    @staticmethod
    def _high_now(c, now):
        """We fall fast on the way: how high are we, going on from the heights that were read last?"""
        pts = [p for p in c.get("pts", ()) if now - p[0] < 3.5]
        if not pts:
            return c["high"]
        t, h = pts[-1]
        before = [p for p in pts if .06 < t - p[0] < 1.2]
        v = -100.0
        if before:
            t0, h0 = before[0]
            v = max(-420.0, min(350.0, (h - h0) / (t - t0) - 98 * (t - t0)))
        return max(0.0, h + v * (now - t) - 98 * (now - t) ** 2)

    def _low_enough(self, c, now):
        return self._up.h is not None and self._up.h < self.c.get("cross_look_height", 600) and now - c["low"] > .25 \
            or now - c["low"] > (3.5 if self._up.h is not None or self._dist == float("inf") else 1.2)

    def _crossed(self, frame, c, now):
        self._cross, self._inside, self._crossed_at, self._arrived_at = None, c["inside"], now, now
        if self._up.h is None and c.get("pts") and now - c["pts"][-1][0] < 1.6:
            self._up.step(now, self._high_now(c, now))
        self._turn_to(0.0 if c["inside"] else math.pi)      # they came after us as far as they could: to the foot of the wall behind us
        self.log.info("  %s the wall now -> looking for them", "inside" if self._inside else "outside")
        log.save_frame(frame, "inside" if self._inside else "outside", ext="jpg", keep=40)
        self._looked, self._goal, self._hunt_again = (0, None, -99.0), None, now + (self.c.get("down_look_seconds", 1.2) if now - self._placed < 3 else .7) if self._inside else 0
        # inside: first straight down for a moment, is one below us or a bit aside? Only then look around
        self._below_at, self._near_rounds, self._nowhere = now - 99, 0, 0
        self._below_look = -99.0
        self._look_until = -99.0
        return "cross"

    def _watch_the_wall(self, frame, c, now):
        """On the way over it: in turns down (how high are we?) and ahead (is the wall still there, how far?)."""
        down = c.get("view") != "ahead"
        if c.get("view_now") != c.get("view", "down") or down and abs(self._pitch - UP_LIMIT) > .02:
            # ahead = at the middle of the wall, when it is 350 away
            self._look_at_pitch(UP_LIMIT if down else max(LOOK_LEAST, min(LOOK_MOST, math.atan2((self._high_now(c, now) or 700) - 250, 350))))
            c["view_now"] = c.get("view", "down")
            c.update(ahead=[], at=now)
            return c.get("clear") or c["far"]
        if now - c["at"] > .1:
            self._read_ahead(frame, c["ahead"], now)
        if len(c["ahead"]) >= 3 or now - c["at"] > .4:
            if down:
                clear = [(at, d * math.sin(UP_LIMIT)) for at, d in c["ahead"] if d < 1300]
                h = [d / math.sin(UP_LIMIT) for at, d in clear]
                if len(h) >= 2:
                    h = sorted(h)[len(h) // 2] * math.sin(UP_LIMIT)
                    c["now"] = now, h
                    if h > 300 or c["high"] is None:        # lower: that is the top of the wall
                        c["high"] = h
                        c.setdefault("pts", []).extend(p for p in clear if abs(p[1] - h) < 60)
            else:
                far = self._wall_in(c["ahead"], self._high_now(c, now), self._pitch)
                if far is not None and far < 1300:
                    c.update(far=far, far_at=now, clear=None)
                elif far is not None and not c.get("clear"):
                    c["clear"] = now
            c["view"] = "ahead" if down else "down"
        return c.get("clear") or c["far"]

    def _cross_by_sight(self, frame, c, now, way, ready):
        """Over the wall, now that we have seen how far away it is."""
        since, speed = now - self._boosted_at, self.c.get("wall_speed", 150)
        if "low" in c:
            return self._crossed(frame, c, now) if self._low_enough(c, now) else None
        self._walk()
        if since <= self.c.get("boost_hold_seconds", 1.0) + .1:
            return None
        self._watch_the_wall(frame, c, now)
        left = c["far"] - self._boosted_so_far(since) + self._boosted_so_far(c["far_at"] - self._boosted_at) if c["far"] is not None else -999
        if c.get("clear"):      # it is not in front of us any more, so at most this far
            # right below us we can't see it: the higher we are, the further that reaches
            blind = max(60, (c["high"] or 700) - self.c.get("wall_height", 460)) + 60 - speed * (now - c["clear"])
            left = blind if c["far"] is None else min(left, blind)
        if c["far"] is not None and not c.get("clear") and left > 250 and ready and c["flats"] < 4:
            self._turn_to(way)
            low = self._high_now(c, now)
            if low is not None and low < self.c.get("wall_height", 460) + 40:      # we would fly into it
                c.update(step="up", ups=0, highs=[], looked=None, looks=0, far=None, pts=[])
                return None
            return self._across(c, "the wall is still %.0f away" % left)
        high = c["now"][1] if "now" in c and now - c["now"][0] < .6 else None
        if high is not None and (c["far"] is not None or c["flats"] > 1) and left < -self.c.get("cross_in", 90) and high < self.c.get("cross_sight_height", 750):
            self._up.clear()
            self._up.step(now, high)
            return self._crossed(frame, c, now)     # low already: no time for another look down
        if c["far"] is None and c["flats"] < 2 and since < 4:      # never seen: it can only be further away
            if ready:
                self._turn_to(way)
                return self._across(c, "the wall was not to be seen")
            return None
        if left < -self.c.get("cross_in", 90) or since > 6:
            c["low"] = now
            self._stop_moving()
            self._up.clear()
            self._camera_down()
        return None

    def _across(self, c, why):
        c["flats"] += 1
        # the looks take a second and we fall 300 meanwhile: steeper when we are not clearly above it any more
        return self._boost("  %s -> straight over it" % why, self._over_up(self._high_now(c, time.monotonic()), c["far"]))

    def _heap_ahead(self, frame, now):
        """Just over the wall, and nothing hit yet: are the titans all further away? Then one more boost to them. Without
        this we would wait there until they come, or throw everything next to them."""
        if self._still() or self._gathered_at < now - 10 or self.kills.done or self._beat is not None or not self._gas_ok \
                or now - max(self._boosted_at, self._flipped_at) < 1.2 or len(self._far_heap) > 90 or self._spear.flying(now) or self._spear.there(now):
            return None
        tags = self._tags_around(frame)
        if not tags:
            return None
        yaw, pitch = max(tags, key=lambda t: t[1])
        far = self._away(pitch)
        if self._up.h is None or far < self.c.get("heap_far", 330):
            self._far_heap = []
            return None
        self._far_heap.append(now)
        if len(self._far_heap) < 4 or now - self._far_heap[0] < .5:
            return None
        self._far_heap = [0] * 99       # once
        self._turn_to(yaw)
        return self._boost_up("the titans are %.0f away -> one boost over to them" % far, 30)

    def _aim_at_it(self, frame, now):
        """Shiganshina, only a few left: the crosshair on the mark of the nearest one until the spear has left (about a second
        after the click). The camera can't look straight down, so without this the spear lands well ahead of one that stands
        right below or behind us."""
        if not self._gate or self._hq_at is not None or self._tagged < 3 or not self._gate_thin():
            return
        # inside the wall all the way around: we look 80 degrees down at most, so the spear lands 40 to 80 ahead of us, and the grapple takes us
        # ahead too. One right below us is behind us then, and every spear missed it. Turned around it stands where the spear lands
        most = self.c.get("aim_turn_inside", 180) if self._inside and self._first_part() else self.c.get("aim_turn_most", 60)
        if self._still():       # the camera stays still out here, except for a little turn to the very last ones
            most = self.c.get("aim_turn_still", 30)
            if self.kills.left is None or self.kills.left > 4:
                return
        tags = self._tags_around(frame)
        if not tags:
            return
        yaw, pitch = max(tags, key=lambda t: t[1])
        if pitch < math.radians(self.c.get("aim_lowest_degrees", 55)):
            return
        self._aim_until = now + .5
        turn = math.atan2(math.sin(yaw - self._yaw), math.cos(yaw - self._yaw))
        if self._apart((yaw, pitch), (self._yaw, self._pitch)) > math.radians(2) and abs(turn) < math.radians(most):
            self._turn(turn, min(pitch, UP_LIMIT) - self._pitch)

    def _over_to_it(self, now):
        """One stands aside and does not come below us by itself: one boost that ends about over it."""
        a = self._aside
        wait, nobody = (.3, 1.0) if self._inside and self._first_part() else (self.c.get("tag_wait_seconds", 2), 1.5)
        if self._still():       # it comes to us by itself, mostly
            wait = self.c.get("aside_wait", 4)
        if a is None or self._stack_first() and not self._near_stack(a[1]) or now - a[2] > 1.0 or now - a[3] < wait or not self._nobody_below(now, nobody) \
                or self._beat is not None or self._hunt is not None or self._shift_due or not self._gas_ok \
                or self._gas < self.c.get("hunt_gas", .12) or now - self._boosted_at < 2.5 or self._spear.flying(now) or self._spear.there(now):
            return None
        yaw, away = a[:2]
        did = self._outside_after_all(yaw, away, now)
        if did:
            return did
        self._aside = self._check = None
        self._stack_overs += self._stack_first()
        self._turn_to(yaw)
        # a boost 45 degrees up takes us about 300 away (Outskirts and the headquarters; here it was measured)
        up = self._boost_to(away - 30) if self._first_part() else \
            min(75, max(self.c.get("hunt_boost_degrees", 40), math.degrees(math.acos(min(1, away / self.c.get("tag_boost_far", 420))))))
        self._hunt = dict(since=now, turns=0, best=None, yaw=None, seen=now, down=0.0, boosts=99)
        self._let_go_hooks()
        self.log.info("%s titans left, one stands %.0f aside", self.kills.left or "some", away)
        return self._boost("  one boost over to it", up)

    def _outside_after_all(self, yaw, away, now):
        """Inside, and the mark we see belongs to one that stands on the other side of the wall: the marks shine through it. Then back over
        it at once. Until 1.2.46 it flew away from the wall twice first, so that the titan follows: on 2027-01-01 16:29 that cost 30 s for
        one that stood outside, and 16:37 for one that stood inside at the wall. That one it now goes straight to: facing the wall, every
        backflip takes us away from it, and the titan comes after us."""
        if not (self._inside and self._first_part()) or now - self._placed > 6 or now - self._crossed_at < 3 or self._visits > 2:
            return None
        behind = self._past_wall(self._spot[0] + away * math.sin(yaw), self._spot[1] + away * math.cos(yaw))
        if behind < self.c.get("outside_sure", 120):
            return None
        self.log.info("  its mark shines through the wall, it stands about %.0f outside", behind)
        return self._to_the_other_side("the last one is", now, False)

    def _below_reach(self):
        """Up to how far aside one counts as below us. Inside the wall the camera turns to the last ones, so that is where the spear still
        gets them from up here: the grapple to the spear takes us there as well, a boost to one so near took 7 s."""
        near = self.c.get("tag_near", 130)
        if not (self._inside and self._first_part()):
            return near
        high = self._up.at(0) if self._up.h is not None else 400
        return max(near, min(self.c.get("inside_near_most", 280), self.c.get("inside_near", .65) * high))

    def _boost_to(self, away):
        """How steep a boost has to be that ends over something that far away. Measured on 2027-01-01: one takes us about 680 (it flew over
        titans 411, 304 and 248 away, and was 248, 178 and 150 behind them)."""
        return min(76, max(self.c.get("hunt_boost_degrees", 40), math.degrees(math.acos(min(1, away / self.c.get("boost_reach", 680))))))

    def _mark_away(self, pitch):
        """Like _away, but the mark hangs about 60 above the ground."""
        high = self._up.at(0) if self._up.h is not None else 400
        return max(60, high - 60) / math.tan(max(math.radians(5), min(pitch, math.radians(89))))

    def _nobody_below(self, now, seconds):
        return self._last_ones() and now - self._below_at > seconds

    def _hunt_due(self, now):
        """Nobody below us for a while: look around for the ones that are left."""
        if self._still() and now - self._below_at < self.c.get("still_seconds", 15):
            return False
        return self._beat is None and not self._shift_due and not self._stack_first() and now > self._hunt_again and self._nobody_below(
            now, 1.6 if self._gate and self._tagged >= 3 and self._hq_at is None else self.c.get("hunt_empty_seconds", 3)) \
            and self._gas > self.c.get("hunt_gas", .12)

    def _end_hunt(self, now, wait):
        """Back to looking straight down, where we see how high we are and backflip in time."""
        boosted = self._hunt["boosts"] if self._hunt else 0
        self._looked = (self._hunt["turns"], self._hunt["best"], now) if self._hunt else (0, None, -99.0)
        self._hunt, self._hunt_again = None, now + wait
        self._stop_moving()
        self._idle = self._empty = 0
        if boosted:     # we are somewhere else now
            self._up.clear()
            self._spear.clear()
        self._camera_down()
        return "hunt"

    def _fly_to_the_last(self, frame, now):
        """Go to the titans that are left (2026-12-22, 116 runs: without watching the height we landed between them and
        died, and boosting on and on we flew over them until the gas was empty). So: look around only right after a
        backflip, while we are high up. One is near = stay up here, it comes to us by itself. All far away = up to
        hunt_boosts boosts in a row, then look down again and backflip before we land. None = nothing to do yet."""
        up = now - max(self._flipped_at, self._boosted_at, self._arrived_at)
        high_up = self._inside and self._first_part() and self._high_enough_to_look(frame, now)
        if self._hunt is None and up > 1 and not high_up:
            return None     # wait for the next backflip
        if self._hunt is not None and self._hunt["boosts"] \
                and now - self._boosted_at < (self.c.get("inside_boost_seconds", 1.2) if self._inside and self._first_part() else 1.7):
            self._hunt["seen"] = now    # not looked for it meanwhile
            self._walk()
            self.safety.sleep(.03)
            return "hunt"
        if up > self.c.get("hunt_air_seconds", 3.2) and not high_up:
            return self._end_hunt(now, 0)
        t = self._look_for_it(frame, now, "on the gear")
        h = self._hunt
        h.setdefault("boosts", 0)
        if h["boosts"] >= self.c.get("hunt_boosts", 3):
            return self._end_hunt(now, 0)
        ahead, close = self.c.get("hunt_boost_degrees", 25), self.c.get("hunt_near_boost_degrees", 5)
        if self._gate and (t is not None or h["turns"] > 6):     # the wall can be in the way
            top = gate.top(frame, -math.degrees(self._pitch))
            ahead, close = self._steep(ahead, top), self._steep(close, top)
        if t is None:
            if not self._all_around():
                return "hunt"
            h["turns"] = 0
            if not self._gas_ok:
                return self._end_hunt(now, 0)
            town = self._gate and self._hq_at is None
            if town and self._inside and self._first_part() and now - self._here_at < self.c.get("here_look_seconds", 6):
                return self._end_hunt(now, 2)       # one was right below us just now: looking ahead we don't see it, so down again
            if town and self._inside:       # the middle of the town is where most of it can be seen from
                x, z = self._spot[0], self._spot[1] + self.c.get("wall_behind", 130) + self.c.get("town_middle", 600)
                if math.hypot(x, z) > 350:
                    h["boosts"] += 1
                    self._turn_to(math.atan2(-x, -z))
                    return self._boost("  nobody to be seen from here -> one boost to the middle of the town", ahead)
            if town and (self._inside or math.hypot(*self._spot) <= self.c.get("hunt_leash", 600)) and self._last_ones() and now - self._crossed_at > 8 and not self._sure_inside():
                if now - self._here_at < (self.c.get("here_seconds", 10) if self._inside and self._visits == 1 else 4):     # there was one, nearly below us: looking about level we don't see it
                    return self._end_hunt(now, 2)
                return self._to_the_other_side("nobody to be seen here, so they must be", now)
            h["boosts"] += 1
            if self._gate and not self._inside and math.hypot(*self._spot) > self.c.get("hunt_leash", 600):     # they stay near the gate
                self._turn_to(math.atan2(-self._spot[0], -self._spot[1]))
                return self._boost("  nobody to be seen from here -> back to where they were (%.0f away)" % math.hypot(*self._spot), ahead)
            self._nowhere += 1      # in a growing square around here, not further and further away
            if self._nowhere in (2, 3, 5, 7, 10, 13):
                self._turn(math.radians(90), 0)
            return self._boost("  nobody to be seen from here -> one boost ahead", ahead)
        near = (self._away(t[1]) < self.c.get("tag_close", 450) if self._gate and self._tagged >= 3 and not t[2] else
                t[1] > math.radians(self.c.get("hunt_close_degrees", 20))) or t[2] > self.c.get("hunt_close_size", .035)
        if self._inside and self._first_part() and not t[2] and self._away(t[1]) < self._below_reach():
            self.log.info("  it is %.0f from us, near enough for a spear from up here", self._away(t[1]))
            self._below_at = now
            return self._end_hunt(now, 1)
        if self._first_part():      # the nearer, the steeper: we flew far past the near ones
            ahead = close = max(ahead, self._boost_to(self._mark_away(t[1])))
        between = self._wall_between(frame, h, t, now)
        if between == "look":
            self.safety.sleep(.02)
            return "hunt"
        if between is not None:
            self.log.info("  the wall is in between, %.0f away", between)
            return self._to_the_other_side("it is", now, math.cos(self._yaw) < 0)
        if self._gas_ok and not t[2]:
            did = self._outside_after_all(self._yaw, self._mark_away(t[1]), now)
            if did:
                return did
        if near and self._gate and self._tagged >= 3 and self._hq_at is None:
            self._near_rounds = 1       # its mark shows where it is, so go there at once: waiting took 10 s and it did not come
        if near and not self._near_rounds:
            self.log.info("  it is near -> waiting for it up here")
            self._near_rounds = 1
            return self._end_hunt(now, self.c.get("hunt_wait_seconds", 10))
        if self._gas_ok:
            h["boosts"] += 1
            if near:    # it did not come: over to it, but not over it
                self._near_rounds, h["boosts"] = 0, 99
                return self._boost("  it is near, but does not come -> a flat boost to it", close)
            if self._inside and self._first_part() and self._mark_away(t[1]) < self.c.get("boost_reach", 680):
                h["boosts"] = 99    # this one ends over it, so look down then
            return self._boost("  boost towards it", ahead)
        self._walk()
        self.safety.sleep(.03)
        return "hunt"

    def _high_enough_to_look(self, frame, now):
        """Inside the wall: so high up that there is time to look around, also without a backflip just before. On 2027-01-01 it fell for
        6 s from 600 to 1,200 high, looking at the empty ground, and then took a boost away from the titan."""
        if self._hunt is None:
            if self._pitch < UP_LIMIT - .02:
                return now < self._look_until
            high = None
            if now - self._place_tried > .3:
                seen = self._find_place(frame, now)
                if seen:
                    high = seen[0]
                    self._up.step(now, high)
            if high is None and self._dist is not None and self._dist_sure > .6 and now - self._dist_at < .2:
                high = min(1300, self._dist * math.sin(self._pitch))
            # half a second is left at the end to look down again and for the backflip
            self._look_until = now + math.sqrt(max(0, high - 250) / 60) - .5 if high is not None else -99.0
            return now + .8 < self._look_until
        return now < self._look_until

    def _wall_between(self, frame, h, t, now):
        """The mark of a titan shines through the wall. So look over it, where the middle of the wall would be: is there
        something nearer than the titan? (2026-12-31 19:00 it boosted into it.) "look" = still looking, None = no wall."""
        if not self._first_part() or h.get("free") or self._up.h is None or t[2] \
                or self._inside and (now - self._crossed_at < 3 or math.cos(self._yaw) < .3):
            return None
        if "peek" not in h:
            high = self._up.at(0)       # the mark hangs about 60 above the ground
            away = max(60, high - 60) / math.tan(max(t[1], math.radians(5)))
            pitch = math.atan2(high - 250, away)
            h["peek"] = dict(at=now, seen=[], pitch=pitch, high=high, away=away)
            self._look_at_pitch(pitch)
            return "look"
        p = h["peek"]
        if now - p["at"] > .1:
            self._read_ahead(frame, p["seen"], now)
        if len(p["seen"]) < 3 and now - p["at"] < .45:
            return "look"
        h["free"] = True
        far = self._wall_in(p["seen"], p["high"], p["pitch"])
        return far if far is not None and far < p["away"] - 20 else None

    def _out_of_gas(self, frame):
        """The gas bar is empty for more than a second: boosts and backflips do nothing any more. That looks like being
        held by a titan, but it is not (2026-12-22 05:21, 0 % for minutes)."""
        now = time.monotonic()
        if self.c.get("hover", False):
            self._gas = vision.gas_left(frame)
        if self._gas > .03:
            if self._gas_gone is not None and now - self._gas_gone > 1:
                self.log.info("there is gas again")
            self._gas_gone = None
            return False
        if self._gas_gone is None:
            self._gas_gone = now
        elif now - self._gas_gone > 1 and not self._gas_told:
            self.log.info("no gas left: fighting from the ground with whatever is ready")
            self._gas_told = True
        return now - self._gas_gone > 1

    def _on_the_ground(self, frame, spears, now):
        """Without gas: look straight down and use whatever is ready on the titans that stand around us."""
        self._beat, self._hunt = None, None
        self._let_go_hooks()
        if self._pitch < math.radians(78):
            self._camera_down()
        key = self._what_next(frame, spears)
        if key is None or now - self._fired_at < self.c.get("ground_every_seconds", 1.6) * (2.5 if key == "m1" else 1):
            self._walk()    # slowly on, so that they come after us
            self.safety.sleep(.05)
            return "hover"
        self._stop_moving()
        return self._ground_use(frame, key)

    def _ground_use(self, frame, key):
        self.log.info("%s from the ground", "spear (M1)" if key == "m1" else "skill %s" % key)
        if key == "m1":
            self.inp.tap(self.k["slash"], hold=0.04)
            self._opening = False
        else:
            self._press_next(frame, "combat_skills")
        self._fired_at = time.monotonic()
        return "attack"

    # -- gathering -------------------------------------------------------------
    def _want_gather(self):
        """Once, at the start of a mission. Not any more when the shift bar is full."""
        if self._gathered or not self.c.get("gather", True) or self._full_since is not None:
            return False
        if self._gather is None:
            now = time.monotonic()
            self._gather = dict(stage="route", boosts=0, since=now)
            self.log.info("gathering: %s", "two boosts to the wall, backflips, then %d over it" % self.c.get("wall_across", 1) if self._gate else "%d boosts across the map so that the titans follow (%s)" % (
                len(self.c["gather_route"]), self.c.get("route", "own route")))
        return True

    def _gather_on(self, frame):
        """The way the player wants it: boosts across the map (gather_route), then look down and double backflip twice.
        The titans come after us meanwhile."""
        g, now = self._gather, time.monotonic()
        if self._gate:
            did = self._rise(now) or self._up_in_the_route(g, now)
            if did:
                return did
        return self._route(frame, g, now) if g["stage"] == "route" else self._flips_up(frame, g, now)

    def _up_in_the_route(self, g, now):
        """Shiganshina: on the ground a backflip does nothing and a flat boost goes nowhere (the player, 2026-12-31 18:12), so
        look up and boost. That brings us up like one backflip."""
        turning = g["stage"] == "flips" or g.get("step") in ("flips", "aim")
        if not turning or not self._standing(now) or not self._gas_ok or now - max(self._boosted_at, self._flipped_at) < 1 \
                or g.get("escapes", 0) >= 10:
            return None
        g["escapes"] = g.get("escapes", 0) + 1
        if g["stage"] == "route":
            g.pop("pull", None)
            g.update(step="flips", dropped=True, hops=min(self.c.get("wall_hops", 2) - 1, max(1, g.get("hops", 0))))
            self._turn_to(g.get("side", 0.0))
        elif g["flips"]:
            g["flips"] -= 1
        self._ground, self._ground_since = 0, None
        return self._boost_up("on the ground (%.0f high): looking up and boosting" % self._dist, self.c.get("escape_degrees", 65))

    def _end_gather(self, why):
        self.log.info("gathering done after %.0f s: %s", time.monotonic() - self._gather["since"], why)
        self._gathered, self._lock = True, None
        self._below_at = self._gathered_at = time.monotonic()
        if self._gate:      # after the boosts we don't know how high we are: "about to land (0 high)" was a backflip for nothing
            self._up.clear()
        over = (self._gather or {}).get("overs", 0)
        self._gather = None
        # after two boosts over the wall we are that much further out than after one
        if not self._gate or time.monotonic() - self._placed > 12:       # else the ground has just told where we are
            self._spot = [0.0, self.c.get("wall_second_boost", 450) if self._gate and over > 1 else 0.0]
        self._inside, self._cross, self._far_heap = False, None, []
        return "gather"

    def _face_the_heap(self):
        """Shiganshina: we also fly forward when we boost up from the ground, so that has to be towards the titans, or
        away from the wall when we are with them. Otherwise we end at the foot of the wall, or inside again."""
        if self._gate and self._gathered and self._hq_at is None:
            x, z = self._spot
            if self._inside:
                return self._turn_to(math.pi if self._past_wall(x, z) > -300 else self._yaw)
            self._turn_to(math.atan2(-x, -z) if math.hypot(x, z) > 250 and not self._still() else 0.0)

    def _find_place(self, frame, now):
        """Shiganshina outside the wall, looking straight down: the ground tells where we are and which way we look. Before, the
        macro only added up its own turns: on 2027-01-01 00:55 it was 20 to 32 degrees off without knowing it, and missed the wall.
        Returns (height, how far outside of the wall) or None."""
        self._place_tried = now
        if not self._gate or self._hq_at is not None or self._pitch < UP_LIMIT - .02 or not self.c.get("ground_map", True):
            return None
        known = ground.get()
        seen = known.where(frame, self._pitch) if known is not None and frame is not None else None
        if seen is None:
            return None
        yaw, high, right, out, n = seen
        off = math.degrees(math.atan2(math.sin(yaw - self._yaw), math.cos(yaw - self._yaw)))
        if abs(off) > 3:
            self.log.info("  the ground shows: we look %.0f degrees further to the %s than we thought -> set right (%d spots)",
                          abs(off), "right" if off > 0 else "left", n)
        elif self._placed < 0:
            self.log.info("  the ground is recognized (%d spots, %.0f ms): %.0f outside of the wall, %.0f high", n, known.took * 1000, out, high)
        self._yaw += math.radians(off)
        self._spot = [right, out - self.c.get("wall_behind", 130)]
        self._placed, self._facing_sure = now, True
        return high, out

    def _check_place(self, frame, now):
        """Outside the wall, rising after a backflip: nothing to do for a second, so look where we are. That takes a tenth of a second."""
        if not (self._first_part() and self._beat is None and self._cross is None and self._hunt is None
                and self._pitch > UP_LIMIT - .02 and .35 < now - self._flipped_at < .9 and now - self._boosted_at > 1.2):
            return
        every = self.c.get("ground_look_seconds", 6)
        if now - self._place_tried > (every if now - self._placed < 30 else every / 2):
            self._find_place(frame, now)

    def _to_the_hole(self):
        """Which way the hole in the wall is from here (it is at 0 and wall_behind behind where the fight usually begins)."""
        return math.atan2(-self._spot[0], -self.c.get("wall_behind", 130) - self._spot[1])

    def _still(self):
        """Outside the wall the camera never turns to the side: it looks straight down, away from the wall, until we go back over it
        (the player, 2027-01-01 00:27 and 00:58). Only when nobody was found inside either, it may look around out here."""
        return self._first_part() and not self._inside and not self._visits and self.c.get("fight_still", True)

    def _moved(self, by):
        """Roughly where we are since the gathering ended (to the right and ahead of the way we looked at the start)."""
        self._spot[0] += by * math.sin(self._yaw)
        self._spot[1] += by * math.cos(self._yaw)

    def _route(self, frame, g, now):
        """gather_route = the direction of every boost, in degrees from the way we looked at the start of the
        mission. On Outskirts the player chooses one in the window (config.routes). Titans follow from about 500 away and run half as fast as we fly, so
        what counts is how much of the map we pass. The camera stays route_degrees up (from level_boosts_from on less) and
        W stays held. No hooks: from up here they only catch the ground or a tree and pull us down."""
        route, since = self.c["gather_route"], now - self._boosted_at
        every = self.c.get("boost_every_seconds", 2.5)
        if self._gate and not g.get("extra"):
            return self._wall_route(frame, g, now)
        if not self._gate and g["boosts"] and 1.2 < since < every - .2 and now - g.get("looked", -99) > .4:   # never when a boost is due
            g["looked"] = now
            self._check_direction(frame, g)
            now = time.monotonic()
        if g.get("down", 0) >= 2 and self._gas_ok and g.get("extra", 0) < 3:
            g["extra"], g["down"] = g.get("extra", 0) + 1, 0
            return self._boost("on the ground: looking up and boosting", self.c.get("escape_degrees", 65))
        if g["boosts"] >= len(route) or g.get("extra"):
            if since > self.c.get("after_last_boost_seconds", 1.0) :
                g.update(stage="flips", flips=0, since_flips=now)
                self._stop_moving()
                self._look_at_pitch(UP_LIMIT)
                if not self._gate:      # the fight always faced straight across the map: boosts off the ground go that way
                    self._turn_to(0.0)
                return "gather"
        elif (since > every and self._gas_ok) or since > every + 2.5:
            low = g["boosts"] and self._low_over_ground(frame, g)
            self._turn_to(math.radians(route[g["boosts"]]))
            up = self.c.get("low_boost_degrees", 45) if low else None
            g["boosts"] += 1
            usual = self.c.get("route_degrees") or self.c.get("boost_degrees", 16)
            if up is None and g["boosts"] >= self.c.get("level_boosts_from", 5):    # high enough
                up = min(self.c.get("level_boost_degrees", 14), usual)
            log.save_frame(frame, "boost%d" % g["boosts"], ext="jpg", keep=40)
            side = round(math.degrees(self._yaw))
            return self._boost("boost %d of %d%s%s" % (g["boosts"], len(route), " (low over the ground: steeper)" if low else
                                                       "" if up is None else ", %.0f degrees up" % up,
                                                       ", %d degrees to the %s" % (abs(side), "right" if side > 0 else "left") if side else ""), usual if up is None else up)
        self._walk()
        self.safety.sleep(0.03)
        return "gather"

    # -- Shiganshina: over the wall --------------------------------------------
    def _titans_around(self, frame):
        """[(yaw, pitch, how many)] of all titans on the screen while we fly (the game then shows a wider picture)."""
        f = 720 / math.tan(math.radians(gate.FLYING / 2))
        titans = vision.find_titans(frame, self.cfg)
        self.last_titans = len(titans)
        return [(*self._direction(t.cx, t.cy, f), vision.volume(t, titans)) for t in titans]

    def _wall_route(self, frame, g, now):
        """The way the player wants it (2026-12-31 17:33): two boosts at the gate, 25 degrees up, camera down, two double
        backflips, look straight ahead, one level boost over the wall (two until 18:29: too far out, the titans needed 5 s to come),
        one backflip there, and then the fight.
        The first backflip comes as soon as there is gas again: 4.5 s after the boost we were on the ground already and a titan
        had us (run of 17:22). It starts about 250 high then and every one brings us about 270 up (1,013 after three of them in
        the run of 17:30, far too high for the spears), the wall is 460. Up again only when we surely read that we were lower."""
        since, step = now - self._boosted_at, g.setdefault("step", "there")
        over, most = self.c.get("wall_across", 1), self.c.get("wall_over_most", 4)
        there, flips = self.c.get("wall_up", [25, 32]), self.c.get("wall_hops", 2)
        ready = since > (2.2 if g["boosts"] else 0) and self._gas_ok or since > 5
        if step == "there":
            if g["boosts"] < len(there):
                if ready:
                    self._turn_to(g.get("side", 0.0))
                    return self._wall_boost(frame, g, there[g["boosts"]], "to the wall")
                self._walk()
            elif since > self.c.get("boost_hold_seconds", 1.0):     # not a moment longer: W takes us closer to the wall
                self._stop_moving()
                self._camera_down()
                g["step"] = "flips"
            else:
                self._walk()
        elif step == "flips":
            done, flipped, high = g.setdefault("hops", 0), now - self._flipped_at, self._sure_height(frame)
            again = bool(g.get("again"))        # the wall is right in front of us: no time to wait
            low = again or high is not None and high < self.c.get("wall_catch", 130)
            # one backflip, grapple down without W and then the others: the titans need that long to gather (the player,
            # 2026-12-31 19:41). Not when the wall is right in front of us or we were on the ground
            drop = self.c.get("wall_first_hops", 1) if not again and not g.get("dropped") else None
            if drop and done == drop and flipped > self.c.get("wall_drop_after", .9):
                if "pull" not in g:
                    self.log.info("  grappling down, so that more titans gather")
                    g["pull"] = now
                did = self._pull_down(frame, g, now, self.c.get("wall_drop_first", 230))
                if did:
                    return did
                g.update(dropped=True, hops=done + 1)
                return self._hop("%d of %d, the titans gather meanwhile" % (g["hops"], flips + drop))
            if g.get("dropped"):
                flips += self.c.get("wall_first_hops", 1)
            elif drop and done == drop:
                self._stop_moving()
                return "gather"
            if done >= flips:
                self._stop_moving()
                g.pop("high", None)
                g.update(step="aim", highs=[], seen=[], glanced=False, away=g.pop("close", None), overs=0)
            elif self._gas_ok and (flipped > (1.2 if low else 2.2) if done else since > self.c.get("wall_flip_seconds", 2)) \
                    or min(since, flipped if done else since) > (5.5 if done else 3.5):
                g["hops"] += 1
                return self._hop("%d of %d, the titans gather meanwhile" % (g["hops"], flips + (drop or 0)))
        elif step == "aim":     # while the gas comes back: how high are we, how far is the wall, where are the titans
            high, flipped = self._sure_height(frame), now - self._flipped_at
            if flipped < 1.4:       # right after the flip smoke hides the number
                if high is not None and .5 < flipped:
                    g.setdefault("highs", []).append(high)
            elif flipped < 2.05 and (g.get("away") is None or flipped < 1.5):
                if "high" not in g:
                    h = sorted(g.get("highs", ()))
                    g["high"] = h[len(h) // 2] if h else None
                self._turn_to(g.get("side", 0.0))
                tall = g["high"] or 650
                self._far_to_wall(frame, g, tall, now)
            elif not g["glanced"] and flipped < 2.2:
                self._glance(frame, g, now)
            elif self._gas_ok and flipped > self.c.get("wall_look_seconds", 2.4) or flipped > 4:
                g.update(step="over", over_at=now)
                high, away = g["high"], g.get("away")
                self.log.info("  %s high, the wall is %s away", *("?" if v is None else "%.0f" % v for v in (high, away)))
                self._turn_to(g.get("side", 0.0))
                return self._wall_boost(frame, g, self._over_up(high, away), "over the wall")
        elif step == "over":
            if g["overs"] >= over and not g.get("again"):
                return self._past_and_down(frame, g, now)
            level = -math.radians(self.c.get("wall_look_degrees", 8))
            if self.c.get("boost_hold_seconds", 1.0) + .1 < since and "lows" not in g:      # until then the game pushes us to where we look
                self._look_at_wall(g, now, level)
            away = self._wall_away(g, now)
            ahead = away is not None and away < 600
            if g["overs"] >= over:
                # we fly about 180 a second this way (853 in 4.8 s in the run of 2026-12-31 16:10), so how far is it still?
                left = (g.get("away") or self.c.get("wall_left", 450)) + 100 - 180 * (now - g["over_at"])
                if over == 1:   # one boost just reaches the wall, the rest is gliding: there is height enough for that
                    glide = self.c.get("wall_glide_seconds", 4.3)
                    if g.get("away"):
                        glide = max(3, min(glide + .5, (g["away"] + 170) / 150))
                    if since > 2.4 and not (ahead and g.get("again", 0) < 4) and not left > 400:
                        if self._pitch < UP_LIMIT - .02:
                            self._camera_down()
                            g["lows"] = []
                        low = self._sure_height(frame)
                        if low is not None:
                            g["lows"].append((now, low))
                        # the top of the wall is near for a moment too, the ground for longer
                        near = [at for at, d in g["lows"] if now - at < .6]
                        near = len(near) >= 2 and all(d < self.c.get("wall_catch", 130) for at, d in g["lows"] if now - at < .6) \
                            and near[-1] - near[0] > .3
                        if since > glide or near:
                            self.log.info("  glided %.1f s, now %s high", since, "%.0f" % g["lows"][-1][1] if g["lows"] else "?")
                            if near and since < glide - .3 and not g.get("short"):
                                self.log.info("  down before the wall: up again and over it")
                                g.update(step="flips", hops=0, again=1, short=True)
                                return "gather"
                            return self._down_to_them(g, now)
                        self._walk()
                        self.safety.sleep(.03)
                        return "gather"
                if ahead and since > 1.6 and g.get("again", 0) < 4:      # too low: up once more the same way, right here
                    self.log.info("  the wall is still %.0f in front of us: up again and over it", away)
                    g.update(step="flips", hops=0, again=g.get("again", 0) + 1, close=away)
                    return "gather"
                if since > 1.8 and left <= 0 or since > 4:
                    return self._down_to_them(g, now)
                if ready and left > 400 and g["overs"] < most:
                    return self._wall_boost(frame, g, 20, "over the wall, still too far")
            elif ready:
                up = self.c.get("wall_level", 8)
                if ahead:       # the wall is in front of us, so we are lower than its top: steeper
                    up = self._over_it(away, 200, max(up, 30), 60)
                return self._wall_boost(frame, g, up, "over the wall")
            self._walk()
        self.safety.sleep(.03)
        return "gather"

    def _far_to_wall(self, frame, g, tall, now):
        """Look at the middle of the wall, then more steeply: one of the two meets it, wherever it is (g["away"])."""
        if g.get("away") is not None:
            return
        look = g.setdefault("look", dict(n=-1, at=-9.0, seen=[]))
        if now - look["at"] > .2 and look["n"] < 2:
            look.update(n=look["n"] + 1, at=now, seen=[])
            self._look_at_pitch(math.atan2(max(tall - 250, 0), (400, 200, 650)[look["n"]]))
            return
        if now - look["at"] > .07:
            self._read_ahead(frame, look["seen"], now)
            away = self._wall_in(look["seen"], tall, self._pitch)
            if away is not None and 60 < away < 1290:
                g["away"] = away

    def _past_and_down(self, frame, g, now):
        """No gliding after the boost over the wall (the player, 2026-12-31 19:04): as soon as the wall is behind us, grapple
        straight down. How long that takes we know when we saw how far away it is. And looking down, the top of the wall
        passes below us as a number that is suddenly much smaller and then big again."""
        since, hold = now - self._boosted_at, self.c.get("boost_hold_seconds", 1.0) + .1
        self._walk()
        if since > hold:
            if "watch" not in g:
                g["watch"] = dict(down=[], at=now)
                self._camera_down()
            w, why = g["watch"], None
            until = time.monotonic() + .1
            while why is None and time.monotonic() < until:
                if now - w["at"] > .07:
                    self._read_ahead(frame, w["down"], now, .03)
                away = g.get("away")
                if g["overs"] > 1:      # the boosts before this one have brought us closer already, mostly over it
                    away = max(0, (away or self.c.get("wall_left", 450)) - g.get("gone", 0))
                why = self._over_the_top(w, away, time.monotonic())
                now = time.monotonic()
                if why is None and now - w["at"] > .1 and now - self._place_tried > .1:     # the ground out there below us = it is behind us
                    w["tries"] = w.get("tries", 0) + 1
                    seen = self._find_place(frame if w["tries"] == 1 else self.inp.capture.grab(), now) if w["tries"] < 4 else None
                    if seen and seen[1] > self.c.get("wall_past", 60):
                        why = "%.0f outside of the wall" % seen[1]
                    now = time.monotonic()
                if why is None:
                    self.safety.sleep(.005)
            if why:
                down = [d for at, d in w["down"] if d < 1300]
                self.log.info("  %s after %.1f s (%s high) -> grappling straight down", why, time.monotonic() - self._boosted_at,
                              "%.0f" % (down[-1] * math.sin(self._pitch)) if down else "?")
                g.update(stage="flips", flips=0, since_flips=now, pull=now)
                self._stop_moving()
                self._flare_early(frame)
                return "gather"
        self.safety.sleep(.01)
        return "gather"

    def _read_ahead(self, frame, seen, now, seconds=.08):
        """The number under the crosshair, when it is clear (inf = nothing within 1300), in this picture and in as many small
        ones as fit into that time."""
        grab, end = getattr(self.inp.capture, "grab_middle", None), time.monotonic() + seconds
        while frame is not None:
            d, sure = vision.crosshair_distance(frame)
            if d is not None and sure > .6:
                seen.append((now, d))
            if grab is None or time.monotonic() >= end:
                return
            frame, now = grab(), time.monotonic()

    def _wall_in(self, seen, high, pitch):
        """How far away the wall is when we look that far down and read these numbers: then something taller than any house
        is in the way. inf = it is not there (we look at the ground), None = not known."""
        if len(seen) < 2 or high is None:
            return None
        d = sorted(d for at, d in seen)[len(seen) // 2]
        if d == float("inf"):
            return d
        hit = high - d * math.sin(pitch)
        return d * math.cos(pitch) if hit > self.c.get("wall_hit_above", 150) else float("inf")

    def _over_the_top(self, w, away, now):
        """Is the wall behind us? Why we think so, or None."""
        down, since = [(at, d * math.sin(self._pitch)) for at, d in w["down"][-60:] if d < 1300], now - self._boosted_at
        high = sorted(h for at, h in down[-3:])[1] if len(down) >= 3 else None
        on_it = False
        if high is not None:
            low = [at for at, h in down[:-2] if h < high - 250]
            if len(low) >= 2 and high > 250:
                return "over the top of the wall"
            on_it = down[-1][0] > now - .3 and high < 200
        if away is not None:    # a boost starts with about wall_boost_speed and loses a quarter of it every second
            way = min(.9, (away + self.c.get("wall_thick", 60)) / (4 * self.c.get("wall_boost_speed", 290)))
            if since > -4 * math.log(1 - way) and not on_it:
                return "past the wall, it was still %.0f away," % away if away else "over the wall"
            if since < self.c.get("wall_glide_most", 4.5):
                return None
        # not seen how far it was: it is 160 to 190 mostly, and that takes 1.4 s. After 3.2 s we came down 1,150 behind it (2027-01-01 00:53)
        if since > self.c.get("wall_blind_seconds", 1.6) + (1 if on_it else 0):
            return "the wall must be behind us"
        return None

    def _pull_down(self, frame, g, now, drop=None):
        """Grapples down from there, without W (the player), then the backflip just above the titans. We fall 400 a second, so
        between two clear numbers we go on from the last ones."""
        pts, seen, drop = g.setdefault("pts", []), [], drop or self.c.get("wall_drop_height", 190)
        self._calm(3)
        self._read_ahead(frame, seen, now, .05)
        seen = [(at, d * math.sin(self._pitch)) for at, d in seen if d < 1300]
        if len(seen) >= 2 and abs(seen[-1][1] - seen[0][1]) < 80:
            pts.append(seen[-1])
            self._up.step(*seen[-1])
        now = time.monotonic()

        def high(at):
            return self._high_now(dict(pts=pts, high=None), at + .2)
        h, fell = high(now), now - g["pull"]
        # still surely high up after 4 s (800 on 2026-12-31 19:25): a backflip there only made the way down longer
        most = self.c.get("wall_drop_seconds", 4) + (3 if h is not None and h > 350 else 0)
        if h is not None and h < drop or fell > most:
            if self._gas_ok or h is not None and h < 60 or fell > most + .5:
                g["high"] = high(now - .2) or 0
                g.pop("pull")
                g.pop("pts")
                self._let_go_hooks()
                self._stop_moving()
                return None
            self._let_go_hooks()    # no gas yet: no faster than we have to
            self.safety.sleep(.02)
            return "gather"
        self._pull(walk=False)
        self.safety.sleep(.01)
        return "gather"

    def _over_up(self, high, away):
        """How steep the first boost over the wall is: flat when we are above it already, steeper when not."""
        flat, wall = self.c.get("wall_level", 8), self.c.get("wall_height", 460)
        if high is None:        # not read: after the backflips we are higher than the wall
            return flat
        return flat if high > wall + 100 else self._over_it(min(away or 600, 600), wall + 250 - high, flat, 60)

    def _down_to_them(self, g, now):
        g.update(stage="flips", flips=0, since_flips=now)
        self._stop_moving()
        self._look_at_pitch(UP_LIMIT)
        return "gather"

    @staticmethod
    def _over_it(away, rise, least, most):
        """How steep a boost has to be to come up rise on the way to the wall."""
        return max(least, min(most, math.degrees(math.atan2(rise, max(away, 1)))))

    def _calm(self, seconds):
        """Measuring the bars takes up to half a second, and the backflip waited for that (2026-12-31 18:59:00): not now."""
        layout = getattr(getattr(self.inp, "capture", None), "layout", None)
        if layout is not None:
            layout.calm_until = time.monotonic() + seconds

    def _wall_boost(self, frame, g, up, why):
        g["boosts"] += 1
        self._calm(4)
        if g["step"] == "over":
            g["overs"] = g.get("overs", 0) + 1
            g["gone"] = g.get("gone", 0) + self._boosted_so_far(time.monotonic() - self._boosted_at) if g["overs"] > 1 else 0
        g.pop("lows", None)
        g["seen"], g["glanced"], g["up"] = [], False, up      # up: the same again when it does not go off
        log.save_frame(frame, "boost%d" % g["boosts"], ext="jpg", keep=40)
        return self._boost("boost %d of %d %s, %.0f degrees up" % (
            g["boosts"], max(g["boosts"], len(self.c.get("wall_up", [25, 32])) + self.c.get("wall_across", 1)), why, up), up)

    def _look_at_wall(self, g, now, pitch):
        """Look there and collect the number under the crosshair; what was read while looking elsewhere is thrown away. Only
        clear ones count: "294" was once read from N/A, and it flipped up again for a wall that was far below (17:30)."""
        if abs(self._pitch - pitch) > .02:
            self._look_at_pitch(pitch)
            self._dist, g["seen"], g["level_at"] = None, [], now
        elif self._dist is not None and self._dist_sure > .6 and self._dist_at > g["level_at"] + .1 and (not g["seen"] or g["seen"][-1][0] < self._dist_at):
            g["seen"].append((self._dist_at, self._dist * math.cos(pitch)))

    def _wall_away(self, g, now):
        """How far away the wall is (inf = nothing within 1300), or None. One number alone is often misread, so the middle one
        of the last few."""
        last = sorted(d for at, d in g.get("seen", ()) if now - at < .8)
        return last[len(last) // 2] if len(last) >= 3 else None

    def _glance(self, frame, g, now):
        """While we glide after a boost: look straight ahead for a moment. Where are the titans? They can be seen through the
        wall, and that is where the next boost has to go."""
        level = math.radians(self.c.get("glance_degrees", 5))
        if abs(self._pitch - level) > .02:
            self._look_at_pitch(level)
            g["level_at"] = now
            return
        if now - g["level_at"] < .12:
            return
        g["glanced"] = True
        there = sorted(t[0] for t in self._titans_around(frame) if abs(t[1]) < math.radians(50))
        if len(there) >= 4:
            g["side"] = max(-.6, min(.6, there[len(there) // 2]))
            self.log.info("  %d titans around %.0f degrees to the right", len(there), math.degrees(g["side"]))

    def _steep(self, up, top):
        """A boost has to go over_wall_degrees above the top of the wall that we see (None = nothing seen)."""
        return up if top is None or top < 9 else max(up, min(72, top + self.c.get("over_wall_degrees", 25)))

    def _low_over_ground(self, frame, g):
        """Is the fog below us darker than it was higher up? Then the next boost has to bring us up again."""
        light = vision.fog_light(frame, -math.degrees(self._pitch))
        if light is None:
            return False
        g["light"] = max(light, g.get("light", 0))
        return light < .8 * g["light"]

    def _check_direction(self, frame, g):
        """In the air nothing hides the clouds and mountains any more: where do we really look? The next boost then turns
        the camera to the right line, should the start have been crooked. Done while we glide (it takes about 0.03 s), so
        no boost ever waits for it: late boosts brought us down to the ground (2026-12-22 13:57)."""
        name = self.c.get("compass")
        seen = compass.get(name).look_up(frame, -math.degrees(self._pitch)) if name else None
        if seen is None:
            return
        off = seen[0] - self.c.get("start_degrees", 0) - math.degrees(self._yaw), seen[1] - math.degrees(self._pitch)
        # To the left and higher up, the clouds can look like another part of the sky (2026-12-23 19:41: "67 degrees too far
        # to the right, 61 % sure", and the rest of the route went that far to the left). When the start was seen to be
        # right we can't be that wrong, and otherwise not more than the game turns us at the start (seen: 32 left to 54 right).
        if abs(off[0]) > 15 if self.faced else not -45 < off[0] < 62:
            self.log.info("  in the air: that can't be (%.0f degrees to the %s, %.0f %% sure) -> flying on as planned",
                          abs(off[0]), "right" if off[0] > 0 else "left", 100 * seen[2])
            return
        g["down"] = g.get("down", 0) + 1 if seen[3] else 0
        if abs(off[0]) > 8 and seen[2] < .6 and abs(self._yaw) > .1:
            return      # to the side the panorama has less to compare with: no big turn there because of a weak look
        if max(abs(off[0]), abs(off[1])) > 1.5:
            self.log.info("  in the air: we look %.0f degrees too far to the %s and %.0f too far %s (%.0f %% sure) -> turning back",
                          abs(off[0]), "right" if off[0] > 0 else "left", abs(off[1]), "down" if off[1] > 0 else "up", 100 * seen[2])
            self._yaw += math.radians(off[0])
            self._pitch += math.radians(off[1])
        self._low_over_ground(frame, g)     # remember how bright it is up here

    def _flips_up(self, frame, g, now):
        """Looking straight down: a double backflip as soon as the gas bar is purple again, gather_flips times."""
        if self._gate and not g["flips"]:
            if "pull" in g:
                did = self._pull_down(frame, g, now)
                if did:
                    return did
                g["since_flips"] = now - 9      # now
            if not g.get("turned") and self.c.get("turn_behind_wall", False):     # every backflip takes us a bit back: that must not be over the wall again
                g["turned"] = True
                self._turn_to(math.pi)
        if self._dist is not None and self._height() is not None:
            g["high"] = self._height()
        # one more behind the wall, so that they come together below us (the player, 2026-12-31 17:57)
        flips = self.c.get("wall_last_hops", 1) if self._gate else self.c.get("gather_flips", 2)
        if g["flips"] >= flips:
            high = self._gate and flips and self._dist is not None and self._height() is not None \
                and self._height() > self.c.get("wall_fight_height", 600)      # they gather while we fall
            if self._gate and flips and self.c.get("gather_below", True):
                did = self._wait_for_them(frame, g, now)
                if did:
                    return did
                return self._end_gather("they are below us, %d boosts and %d double backflips" % (g["boosts"], g["flips"] + g.get("hops", 0) + g.get("waits", 0)))
            if now - self._flipped_at > (2.5 if high else .4):
                return self._end_gather("%d boosts and %d double backflips" % (g["boosts"], g["flips"] + g.get("hops", 0)))
        elif (self._gas_ok and now - self._flipped_at > 1) or now - max(self._flipped_at, g["since_flips"]) > 3:
            g["flips"] += 1
            return self._hop("%d of %d after the boosts (%s high)" % (
                g["flips"], flips, "%.0f" % g["high"] if "high" in g else "?"))
        self.safety.sleep(0.03)
        return "gather"

    def _wait_for_them(self, frame, g, now):
        """Over the wall, down and one backflip: now look down and let the titans gather below us while we go up and come down again. The
        orders and flares go off meanwhile, and the fight begins on the way down. No further backflips: until 1.2.43 there were up to
        three, the last ones 1000 to 1900 high where nothing can be read any more, and the first spear came 20 s after the boost
        (2027-01-01 14:03 and 14:06). None = on with the fight."""
        w = g.setdefault("wait", dict(since=now, looked=-9.0, here=None, aside=now))
        since = now - self._flipped_at
        if self._pitch < UP_LIMIT - .02:
            self._camera_down()
        elif since > self.c.get("hover_most_seconds", 2.4):
            self.log.info("  %.1f s above them -> attacking on the way down", now - w["since"])
            self._flare_rest = max(self._flare_rest, now + 2)
            return None
        elif since > .3 and (self._flaring is not None or now < self._flare_busy or since < 1.2) and self._flare(frame, now):
            pass        # the next one comes after the first spear: two in a row took 4 s
        elif since > .3 and now - w["looked"] > .2:
            w["looked"] = now
            if self._placed < 0 and now - self._place_tried > .5 and since < 1.5:
                self._find_place(frame, now)
            near = self.c.get("gather_near", 120)
            away = [self._away(t[1]) for t in self._tags_around(frame) if not self._behind_the_wall(*t)]
            if any(a <= near for a in away):
                w["here"] = w["here"] or now
            if any(near < a < 600 for a in away):
                w["aside"] = now
            if w["here"] and now - w["aside"] > .6 and since > self.c.get("hover_least_seconds", 1.5):
                self.log.info("  %.1f s above them, all together below us -> attacking", now - w["since"])
                self._flare_rest = max(self._flare_rest, now + 2)
                return None
        return self._wait()

    # -- open field: fight from above ------------------------------------------
    def _open_field(self, frame, hud, spears):
        """Outskirts, the way the player wants it. After the two backflips the camera looks straight down and stays there:
        no titan is aimed at, they gather below us by themselves. Then over and over:
        1. right after the backflip one spear (M1) or the next slot of the combo, and make sure that it really went off,
        2. hold the grapple until the left number is surely under 30, or was going down and is gone = the spear popped,
        3. only then backflip.
        Nothing else is a reason for a backflip, except really being about to land between the titans."""
        now = time.monotonic()
        if self._only_shift(hud, now):
            self._let_go_hooks()
            self.safety.sleep(.03)
            return "only_shift"
        vision.MARKS[0] = self._first_part()
        last, since = self._gear_ticks
        self._gear_ticks = now, since if now - last < 2 else now
        self._track_height(now)
        if self._want_gather():
            return self._gather_on(frame)
        if self._gas_gone is not None and now - self._gas_gone > 1 and not self._shift_due:
            return self._on_the_ground(frame, spears, now)
        if self._cross is not None:
            did = self._cross_on(frame, now)
            if did:
                return did
        did = self._rise(now) or self._off_the_ground(now) or self._off_the_roof(now, frame)
        if did:
            return did
        if self._from_below and self._beat is None and self._hunt is None:
            # in the run of 2026-12-31 18:42 it used skill 5 right after getting up, 100 high, and was on the ground again
            if self._pitch < math.radians(78):
                self._camera_down()
            if self._inside and now - self._boosted_at > 1.2 and now - self._place_tried > .25:
                seen = self._find_place(frame, now)
                if seen:
                    self._up.step(now, seen[0])
                    if seen[0] > self.c.get("high_enough", 350):       # 600 and 1,200 high it flipped once more, and then fell for 6 s
                        self._from_below = False
            if self._from_below:
                if now - self._boosted_at < 4:
                    return self._flip_up("higher up before the next attack") if self._gas_ok else self._wait()
                self._from_below = False
        if self._last_ones():
            if self._beat is not None and self._fetching():
                self._below_at, self._below_none = now, 0   # its timing counts, so look after the backflip
            else:
                self._look_below(frame, now)
        else:
            self._below_at, self._below_none = now, 0
        if self._gate and self._hq_at is None and not self._last_ones():
            did = self._heap_ahead(frame, now)
            if did:
                return did
        self._check_place(frame, now)
        why = self._cross_due(now)
        if why:
            return self._to_the_other_side(why, now)
        did = self._gate and self._last_ones() and self._over_to_it(now) or self._make_sure(now)
        if did:
            return did
        fetch = not self._shifted and not self._gate
        if fetch and (self._hunt or self._fetching()) or not fetch and (self._hunt or self._hunt_due(now)):
            did = self._fetch(frame, now) if fetch else self._fly_to_the_last(frame, now)
            if did:
                return did
        if self._pitch < math.radians(78) and now > self._aim_until:
            self._camera_down()
        elif self._inside and self._first_part() and now - self._up.read_at > 1.2 and now - self._place_tried > .6 \
                and now - max(self._flipped_at, self._boosted_at) > 1.5:
            seen = self._find_place(frame, now)     # no number under the crosshair for a while: then the ground tells how high we are
            if seen:
                self._up.step(now, seen[0])
        if self._first_part() and not self._inside and now > self._aim_until and self._hunt is None and abs(math.sin(self._yaw / 2)) > .02:
            self._turn_to(0.0)      # always facing away from the wall, so that it is right behind us (the player, 2027-01-01 00:27)
        if self._beat is not None:  # something was just used: grapple in, then flip up
            did = self._finish_beat(frame, now)
            if did:
                return did
        now = time.monotonic()
        if self._landing():
            return self._flip_up("about to land")
        if now - self._flipped_at < self.c.get("use_after_flip", .3):
            return self._wait()
        if self._late is not None:
            did = self._late_spear(frame, now)
            if did:
                return did
        if self._spear.asked and self._spear.both.missing:  # it popped during the backflip
            if not self._spear.gone(now):
                return self._wait()
            self._spear.forget()
        if self._spear.there(now):
            # a spear still sticks there: nothing else goes off before it pops, so go and get it
            self._beat = self._new_beat("spear", now, frame)
            return self._finish_beat(frame, now) or "pull"
        if self._spear.flying(now):
            self._let_go_hooks()
            return self._wait()
        if self._shift_due:  # the bar is full: use nothing else, stay above them and press shift until it starts
            self._let_go_hooks()
            return self._stay_low(now)
        early = now < self._quiet_until
        if early and not self._at_once(frame, spears):
            self._let_go_hooks()
            return self._wait()
        if self._nobody_below(now, 1.5) or self._fetching() and (self._below_none >= 2 or self._fetched and now - self._below_seen > 1.5):  # nothing to hit: stay in the air until they come or we look around
            self._idle = 0
            self._let_go_hooks()
            return self._wait()
        if self._idle >= self.c.get("max_idle_flips", 2):
            return self._break_loop(frame, spears, now)
        if self._empty >= self.c.get("max_empty_uses", 6):
            self._empty = 0
            self._let_go_hooks()
            return self._boost_up("no titan below us and no damage for a while -> one boost ahead")
        if self._flare(frame, now):
            self._let_go_hooks()
            return self._wait()
        key = self._what_next(frame, spears)
        if key is None:
            self._let_go_hooks()
            return self._wait()
        if key in self.k.get("close_skills", []) and self._last_ones() and now - self._below_seen > 1.5:
            self._let_go_hooks()    # only for somebody really there: it takes a minute until it is ready again, and often
            return self._wait()     # nothing else is left by now
        self._diving = self._skill_range(key) == "close"
        if self._diving:  # grapple all the way down to them first
            if not self._close_enough(now, key):
                self._pull()
                self._boost_down(now, None)
                soon = self._up.h is not None and self._up.v < 0 and self._up.at(.4) < 230
                if not self._watch_numbers(lambda now: self._close_enough(now, key), .4 if soon else .1):
                    return "pull"
                if key not in self.k.get("close_skills", []) and self._landing():
                    return self._flip_up("about to land")  # too low already to float there for 4 s
            return self._use(frame, key, time.monotonic())
        if self._gas_ok and self._soon_in_range(now, .3):
            return self._use_and_flip(frame, key, now)
        reach = self._reach(key)
        # a skill that throws spears: grappled down to 350 we fall 300 a second, and the backflip came .2 to .7 s after the key
        ahead = self.c.get("spear_skill_ahead", .5) if self._first_part() and key in self.k.get("spear_skills", ["3"]) else 0
        if self._dist is not None and self._confirmed(now) and self._from_there(reach, ahead) is False:
            self._pull()
            self._boost_down(now, None)
            self._watch_numbers(lambda now: self._landing() or self._from_there(reach, ahead))
            return "pull"
        if self._inside and self._first_part() and key == "m1":      # after a boost or so: first the grapple down, then the spear. From 800 up none ever hit
            high = self._up.h if self._confirmed(now) else self._dist if self._dist is not None and now - self._dist_at < .6 else None
            if high is not None and high > self.c.get("inside_spear_high", 520):
                self._pull()
                self._boost_down(now, None)
                self._watch_numbers(lambda now: self._landing() or self._dist is not None and self._dist < 480, .1)
                return "pull"
        return self._use(frame, key, now)

    def _use_and_flip(self, frame, key, now):
        """Shiganshina: nearly as low as we go. A spear leaves during the backflip, too, when M1 came just before it (5 of 5 on
        2026-12-31), a skill waits until we are up again."""
        if key != "m1":
            return self._flip_up("about to land")
        self._use(frame, key, now)
        b = self._beat
        self._watch_numbers(lambda now: self._landing() or None, .25)
        self._let_go_hooks()
        did = self._flip_up("about to land")
        if did != "hover":
            self._late = dict(count=b["count"], at=b["at"], far=b["high"] or 300, less=0)
            self._beat = None
        return did

    def _flare(self, frame, now):
        """Orders and flares (the player, 2026-12-31 18:45): each one as often in a mission as chosen in the window, at the start
        of the fight, while the backflip still carries us up. True = busy with one, nothing else now."""
        f = self._flaring
        if now < self._flare_busy:
            return True
        if f is not None:
            if now - f["at"] < .45:
                return True
            if not vision.skill_ready(frame, self.cfg, int(f["key"])):      # its slot went dark, so it went off
                self._flared[f["key"]] = self._flared.get(f["key"], 0) + 1
                self.log.info("  key %s went off, %d in this mission", f["key"], self._flared[f["key"]])
                self._flaring = None
                # the first spear did not go off in 9 of 9 missions when it came .5 to .7 s after the order, always 2.2 s after it
                self._flare_busy = f["at"] + self.c.get("flare_busy_seconds", 1.3)
                return now < self._flare_busy
            self._flaring = None
            if f["tries"] >= 3:
                self.log.info("  key %s did nothing -> later again", f["key"])
                self._flare_rest = now + 10
                return False
        if now < self._flare_rest or self._up.h is not None and self._up.v < 0 and self._up.h < self.c.get("flare_height", 250):
            return False
        for key in self.k.get("flares") or []:
            times = int((self.k.get("flare_times") or {}).get(key, 1))
            if (times <= 0 or self._flared.get(key, 0) < times) and vision.skill_ready(frame, self.cfg, int(key)):
                tries = f["tries"] + 1 if f is not None and f["key"] == key else 1
                self.log.info("order or flare: key %s%s", key, "" if tries == 1 else " again")
                self.inp.tap(key)
                self._flaring = dict(key=key, at=time.monotonic(), tries=tries)
                return True
        return False

    def _flare_early(self, frame):
        """The first order already on the way down behind the wall: there is nothing else to do there, and when the fight
        begins it is over. Whether it went off is seen then."""
        if self._flaring is not None or not self.c.get("flare_on_the_way", True):
            return
        for key in self.k.get("flares") or []:
            times = int((self.k.get("flare_times") or {}).get(key, 1))
            if (times <= 0 or self._flared.get(key, 0) < times) and frame is not None and vision.skill_ready(frame, self.cfg, int(key)):
                self.log.info("order or flare: key %s on the way down", key)
                self.inp.tap(key)
                self._flaring = dict(key=key, at=time.monotonic(), tries=1)
                return

    def _late_spear(self, frame, now):
        """We had to backflip before we knew if M1 threw the spear. Did it leave after all? Then nothing else goes off until it has
        exploded: two skills and a spear were pressed for nothing (2026-12-31 20:00:02)."""
        late = self._late
        same = vision.same_count(late["count"], vision.spear_count(frame, self.cfg))
        late["less"] = late["less"] + 1 if same is not None and same < .8 else 0
        if late["less"] >= 2:
            self._late = None
            # Shiganshina: it left just as we did the backflip, close above them. Until 1.2.48 .9 s too much were counted here
            lands = late["at"] + 1.3 + (flight(min(late["far"], 250), 0) if self._first_part() else flight(late["far"]))
            self.log.info("  that spear left after all -> waiting until it has popped")
            self._shots["spears"] += 1
            self._exploding(min(max(lands, now - .5), now + 1))
        elif now - late["at"] > self.c.get("spear_leaves_seconds", 1.6) + .4:
            self._late = None
            return None
        return self._wait()

    def _at_once(self, frame, spears):
        """Shiganshina: the next spear right after the backflip, like a person would (the player, 2027-01-01 21:06). Until the last one
        has exploded M1 may do nothing, so it is pressed again and again until then, and the grapple goes on meanwhile."""
        return self._first_part() and self.c.get("spear_at_once", True) and not self._shift_due and self._flare_busy < time.monotonic() \
            and spears >= .06 and self._what_next(frame, spears) == "m1"

    def _leaves_in(self, b, now):
        """Seconds until the spear of this M1 leaves: about 1.3 after the click that the game took. Was it one before the last spear had
        exploded? Then sooner; how much sooner, the last ones tell."""
        if b.get("taken", 0) > b.get("first", 0):
            return b["taken"] + max(SOONER) - now
        return self.c.get("spear_leaves_after", 1.3) - (now - b["at"])

    def _exploding(self, popped_at):
        """The number of a spear is gone since popped_at: it explodes in a moment."""
        self._quiet_until = (popped_at or time.monotonic()) + self.c.get("after_pop_seconds", 1.35)

    def _wait(self):
        """Nothing to do for a moment, but keep following the numbers."""
        seconds = .4 if self._gas_ok and self._soon_in_range(time.monotonic(), .4) else .06
        if self._watch_numbers(lambda now: self._landing() or None, seconds) and self._beat is None:
            return self._flip_up("about to land")
        self.safety.sleep(0.005)
        return "hover"

    def _break_loop(self, frame, spears, now):
        """Never backflip over and over without doing anything: throw a spear, whatever is next in the combo. Without
        spears one boost straight ahead, then go on as usual."""
        self._idle = 0
        if spears >= .06:
            self.log.info("backflips without using anything -> one spear, whatever the combo says")
            return self._use(frame, "m1", now)
        return self._boost_up("backflips without using anything and no spears -> one boost ahead")

    def _from_there(self, reach, ahead):
        """Near enough, or so fast on the way down that we are in `ahead` seconds? None = not known."""
        if self._dist is None:
            return None
        return self._dist <= reach or bool(ahead) and self._up.v < 0 and self._up.h is not None and self._up.at(ahead) <= reach

    def _confirmed(self, now):
        """A certain number has just told us how high we are."""
        return self._up.h is not None and self._up.sure(now)

    def _skill_range(self, key):
        """From where a skill is used: chosen in the window for each place in the combo."""
        if key == "m1":
            return "long"
        combo, place = self.k.get("combat_skills") or [], self._place
        if combo[place:place + 1] != [key] and key in combo:
            place = combo.index(key)
        return config.skill_range(self.k, place)

    def _reach(self, key):
        """Higher up than this it first grapples in before it uses the spear or this skill."""
        if key == "m1":
            if self._gate and self._hq_at is None and self._tagged >= 3 and self._gate_thin():
                # the higher, the further from the one below us it lands. But from 360 on we fell so fast that the backflip came
                # .2 to .6 s after M1, and every spear took two rounds (7 of 14 on 2026-12-31 21:27 to 21:33)
                return self.c.get("breach_last_spear", 650)
            return self.c.get("reach", {}).get("m1", 1200)
        high = {"close": self.c.get("close_skill_height", 125), "medium": 350, "long": 1200, **self.c.get("range_heights", {})}
        return min(high.get(self._skill_range(key), 350), self._closer.get(key, 9999))

    def _hits_here(self, key):
        """A skill that hits what is around us, so backflip right after it. The others throw spears, those have to be
        grappled to until they pop."""
        # Only skills: "spear" (one of ours that still sticks somewhere) once counted as a close skill, too, so it did not
        # grapple to it and flipped after 1.2 s without looking at the number (1.1.3 to 1.1.6).
        return key in (self.k.get("combat_skills") or []) and key not in self.k.get("spear_skills", ["3"]) and \
            (key in self.k.get("near_skills", []) or self._skill_range(key) == "close")

    def _close_enough(self, now, key=None):
        """Near enough to the titans for a skill of close range by the time the key arrives? One that throws spears needs
        room: they pop 173 away from us, and from 155 high it was on the ground right after them."""
        low = self._up.at(.1)
        near = 230 if key in self.k.get("spear_skills", ["3"]) else self.c.get("close_skill_height", 125)
        near += max(0.0, -self._up.v - 420) * .15
        if self._first_part() and not self._confirmed(now) and self._up.v < 0 and now - self._up.read_at < 3:
            return low <= near + 40     # nothing readable among the marks: by reckoning, or we dive right between them
        return self._confirmed(now) and low <= near or self._landing()

    def _landing(self):
        """Really about to land between the titans? Only from numbers we are certain of: just read, or read a moment
        ago and since then we fell like a stone. Never while the spear number says that we are far up."""
        now = time.monotonic()
        if self._up.h is None or self._up.v > 50:
            return False
        if self._first_part() and not self._diving and self._in_flip_range(now):
            return True
        at, ground = self._ground_said
        lowest = self._lowest()
        if self._spear.there(now) and self._spear.known is not None and now - self._spear.known[0] < .5 \
                and self._spear.n > 2 * self._spear.near and not (now - at < .5 and ground < 120):
            return False
        if self._up.sure(now):
            return self._low >= 4 or self._up.at(.2) < lowest
        if now - self._up.read_at < self.c.get("blind_seconds", 1.0):
            return self._up.read < 300 and self._up.at(.25) < lowest
        if self._first_part():      # nothing readable for longer: better a backflip too early than one between the titans
            return self._up.at(.25) < lowest and self._up.v < 0 and self._flipped_at < self._up.read_at + .3
        # nothing readable for a while: falling like a stone we must be down by now. Only once until the next certain number
        return self._up.down_at is not None and .4 < now - self._up.down_at < 5 and self._flipped_at < self._up.read_at + .3

    def _in_flip_range(self, now):
        """Shiganshina: as near as we want to come, seen from our height. A spear on the ground pops 173 away from us, so this is the
        same place as its number at 30. Until 2026-12-31 21:13 only that number counted, and among the marks it mostly can't be
        read: 14 of 20 backflips came at 60 to 143 high, one at 8 (the player: "backflip as soon as it hits the target range")."""
        up, want = self._up, self.c.get("breach_flip_height", 180)
        if up.v > -40 or now - self._flipped_at < 1 or now - self._boosted_at < 1:
            return False
        known = now - max(up.read_at, self._flipped_at)
        if known > 3.5:
            return False        # too long ago, then the height is only a guess
        b = self._beat
        if self._spear.there(now):      # one sticks a bit aside: its number decides, but not until we are among them
            want = self.c.get("breach_flip_spear", 110)
        elif b is not None and b["off"] and b["key"] in ("m1", "spear", "3"):   # its number can't be read
            # before it has landed it can't pop: up at once then, and we have to come down for it once more
            want = self.c.get("breach_flip_unseen", 165) if now > b["lands"] - .1 else self.c.get("breach_flip_spear", 110)
        elif b is not None and b.get("taken") and not b["off"] and -.35 < self._leaves_in(b, now) < .6:
            want = self.c.get("breach_flip_wait", 125)      # it leaves now: a backflip before that costs a whole round
        elif b is not None and b["key"] == "m1" and .9 < now - b["at"] < 1.7:
            want = self.c.get("breach_flip_leaving", 165)    # it leaves any moment: thrown during the backflip it sticks, and we had to come back for it
        # not read for a while: the hook may have pulled us faster than reckoned (real height up to 60 less in the simulation)
        want += self.c.get("flip_unsure", 60) * min(1.0, max(0.0, known - .15)) + max(0.0, -up.v - 420) * .08
        return up.at(self.c.get("flip_ahead", .1)) < want

    def _soon_in_range(self, now, seconds=.6):
        """Only looking at the numbers from here on: a whole picture takes a tenth of a second, and we fall 40 in that time."""
        return self._first_part() and not self._diving and self._up.h is not None and self._up.v < -40 \
            and self._up.at(seconds) < self.c.get("breach_flip_height", 180)

    def _first_part(self):
        """Shiganshina outside the wall or in the town: all titans have to be killed on the gear."""
        return self._gate and self._gathered and self._hq_at is None

    def _lowest(self):
        """Lower than this it backflips in any case. The titans here are up to 60 high and reach further up (killed at 43 on
        2026-12-31 18:42), and every spear has popped by then: they do that 173 away."""
        return self.c.get("breach_lowest", 55) if self._first_part() else self.c.get("lowest", 35)

    def _time_to_pull(self, b, now):
        """A spear flies for 1.5 to 5 s. Pulled down the whole time we would be between the titans before it arrives and
        had to backflip too early, so start as soon as the grapple brings us close just when the spear is there."""
        # Shiganshina, always in this order (the player, 2027-01-01 00:33 and 15:45): grapple, then the spear leaves, then the backflip.
        # The spear leaves 1.3 s after M1, so the grapple begins as soon after the click as we are then still high enough. It also
        # leaves lower that way and lands nearer: the camera looks 80 degrees down at most, from 450 high that is 80 ahead of us, and
        # they stand about 35 ahead. (1.2.45 waited with the click instead: 1.5 s slower each time, and the grapple came last.)
        if b["key"] == "m1" and self._first_part() and not b["off"] and (self._pull_since is None or b.get("taken")):
            t, h = self._leaves_in(b, now), self._up.at(0)
            if b.get("taken"):      # the grapple began right after the backflip: how hard it pulls is different each time, so look again and again
                if h is None:
                    return t <= .7
                if t > .1 and now - self._up.read_at > self.c.get("fight_blind", 1.5):
                    return False        # no number for a while: not further down without knowing how high we are
                # as if we let go now: only falling. So the grapple starts at once and keeps us low, instead of going up 250 and waiting there
                return t <= .1 or h + self._up.v * t - self.c.get("fight_coast", 130) / 2 * t * t > self.c.get("fight_low", 220) + (30 if self._pull_since is None else 0)
            if t <= .3 or h is None and t <= .7:
                return True
            return h is not None and h + self._up.v * t - self.c.get("fight_pull", 400) / 2 * t * t > self.c.get("spear_leaves_high", 190)
        left, h = b["lands"] - now, self._up.at(0)
        if self._pull_since is not None or left <= 0 or h is None or self._spear.there(now):
            return True
        v, pull, fastest = self._up.v, self.c.get("pull_down", 400), 420.0
        speeding = max(0.0, min(left, (v + fastest) / pull))  # until we fall as fast as we can
        low = h + v * speeding - .5 * pull * speeding ** 2 - fastest * (left - speeding)
        return low > self.c.get("pull_arrive", 230)

    def _pull(self, walk=True):
        """Grapple straight down: ONE hook key held down the whole time, W held too (the player), except after
        the boost over the wall: there W took us further out (the player, 2026-12-31 19:28). Only when we clearly don't get pulled after a while, the hook found nothing: try the other one."""
        now = time.monotonic()
        if walk:
            self._walk()
        elif self.k["forward"] in self.inp.held:
            self.inp.up(self.k["forward"])
        left, right = self.k["left_hook"], self.k["right_hook"]
        if self._pull_since is None:
            self._leg_hook = right if self._leg_hook == left else left
            self.inp.down(self._leg_hook)
            self._pull_since = now
        elif now - self._pull_since > self.c.get("hook_retry_seconds", 2.0) and self._confirmed(now) and self._up.v > -120:
            self.inp.up(self._leg_hook)
            self._leg_hook = right if self._leg_hook == left else left
            self.inp.down(self._leg_hook)
            self._pull_since = now
        self._up.pulled = True
        self._pulled_at = now

    def _boost_down(self, now, b):
        """SPACE held while the grapple pulls us down, in the fight of Shiganshina (the player, 2027-01-01 15:49: hold it, no double
        tap, that would be a boost). b = the spear or skill we wait for, None = on the way down for the next one. Not before a spear
        has left when that would bring us down too soon for it, and not on the last bit before a skill from close by."""
        key, up = self.k["boost"], self._up
        if not self._first_part() or not self.c.get("fight_boost", True):
            return
        if b is None:
            want = up.h is not None and up.h > self.c.get("boost_down_least", 330)
        elif b["key"] == "m1" and not b["off"]:
            t = self._leaves_in(b, now)
            want = up.h is not None and (t <= 0 or up.h + up.v * t - (self.c.get("fight_pull", 400) + 250) / 2 * t * t > self.c.get("spear_leaves_high", 190))
        else:
            want = self._spear.there(now) or up.h is None or up.h > 200
        if key in self.inp.held:
            if not want or self._gas < .05:
                self.inp.up(key)
                up.boost(False)
        elif want and self._gas_ok and self._gas > .12 and now - self._spaced > .6 and now - max(self._boosted_at, self._flipped_at) > .5:
            self._spaced = now
            self._gas_was = self._gas_ok
            self.inp.down(key)
            up.boost(True)

    def _watch_numbers(self, over, seconds=.1):
        """A picture of the whole window comes about 8 times a second, too slow to backflip at the right moment. So
        in between look only at the middle, where the numbers are, and ask `over` each time."""
        grab = getattr(self.inp.capture, "grab_middle", None)
        end = time.monotonic() + seconds
        begin, pictures = time.monotonic(), 0
        while grab is not None and time.monotonic() < end:
            middle = grab()
            if middle is None:
                return None
            now = time.monotonic()
            self._read_distance(middle)
            self._track_height(now)
            why = over(now)
            if why:
                return why
            self.safety.sleep(0.004)
            pictures += 1
            self._rate += .1 * (pictures / max(.01, time.monotonic() - begin) - self._rate)
        return None

    def _what_next(self, frame, spears):
        """'m1' or the next slot of the combo that is ready. None = nothing at all. The first one has to be a spear, but
        without any left that waited forever (2026-12-23 10:28, nothing used for 90 s with skill 2 ready)."""
        spear = self._opening or self._first_part() and self._used_last not in (None, "m1")      # spear, skill, spear (the player)
        n = None if spear and spears >= .06 else self._next(frame, "combat_skills")
        if n:
            self._place = n[0]
        return n[1] if n else "m1" if spears >= .06 else None

    def _new_beat(self, key, now, frame):
        """What we just used and wait for. off = it really went off, popped = when its damage numbers came up."""
        extra = self.c.get("skill_flight", {}).get(key)
        lands = now if key == "spear" else now + flight(self._far(.9), *([] if extra is None else [extra]))
        return {"key": key, "at": now, "lands": lands, "quiet": not vision.damage_numbers(frame, self.cfg), "popped": None,
                "high": self._up.at(0), "pic_at": now, "off": key == "spear", "tries": 1, "changed": 0,
                "count": vision.spear_count(frame, self.cfg) if key == "m1" else None}

    def _far(self, seconds):
        """How far away the titans below will be in that many seconds, or None."""
        return max(50.0, self._up.at(seconds)) if self._up.h is not None else self._dist if self._dist != float("inf") else None

    def _use(self, frame, key, now):
        """One spear or one skill. Nothing else until the backflip after it."""
        where = "%.0f" % self._up.h if self._confirmed(now) else "?"
        self.log.info("%s from %s high, crosshair number %s", "spear (M1)" if key == "m1" else "skill %s" % key, where,
                      "?" if self._dist is None else "%.0f" % self._dist)
        self._used_last = key
        log.save_frame(frame, "use_%s" % key, ext="jpg", keep=40)
        self._beat = self._new_beat(key, now, frame)
        if self._confirmed(now) and self._up.h < 400:
            self._empty = 0 if vision.heap_below(frame, self.cfg) is not None else self._empty + 1
        if self._hits_here(key):
            self._let_go_hooks()
        if key == "m1":
            self._beat.update(first=now, taken=self._quiet_until if self._first_part() and now < self._quiet_until else 0)
            self._aim_at_it(frame, now)
            self.inp.tap(self.k["slash"], hold=0.04)
            self._spear.fire(time.monotonic(), self._far(.9))
            self._opening = False
        else:
            self._spear.forget()
            self._press_next(frame, "combat_skills")
            hold = self.k.get("float_seconds", {}).get(key)
            if hold:
                self._up.float(now, hold)
        self._fired_at = time.monotonic()
        return "attack"

    def _went_off(self, b, frame, now, since):
        """Did the spear or the skill really go off? True / False, None = not known yet."""
        if b["key"] != "m1":
            if since < .4:
                return None
            return not vision.skill_ready(frame, self.cfg, int(b["key"]))
        same = vision.same_count(b["count"], vision.spear_count(frame, self.cfg))
        if same is not None and same < .8:
            if not b["changed"]:
                b["left_at"] = (b.get("same_at", now) + now) / 2
            b["changed"] += 1
        else:
            b["changed"], b["same_at"] = 0, now
        if b["changed"] >= 2:
            return True  # one spear less
        return False if since > self.c.get("spear_leaves_seconds", 1.6) else None

    def _finish_beat(self, frame, now):
        """After a spear or a skill: make sure that it went off, hold the grapple down until the left number says that the
        spear is near or has popped, then backflip at once."""
        b, since = self._beat, now - self._beat["at"]
        key = b["key"]
        near_skill = self._hits_here(key)
        if not b["off"]:
            if key == "m1" and since < 1.1:
                self._aim_at_it(frame, now)
            went = self._went_off(b, frame, now, since)
            if not went and b.get("taken", 0) > b.get("first", 0) and self._spear.there(now):      # the last one did not pop after all
                self._beat = b = self._new_beat("spear", now, frame)
                key, since, went = "spear", 0.0, None
            if not went and b["at"] < b.get("taken", 0) and now > min(b["at"] + .25, b["taken"]) and not self._landing():
                self.inp.tap(self.k["slash"], hold=0.04)
                self._spear.fire(time.monotonic(), self._far(.9))
                b.update(at=now, lands=self._spear.lands)
                went, since = None, 0.0
            if went:
                b["off"], self._idle, self._fails = True, 0, 0
                if key == "m1":
                    self._spear.left(b["left_at"], self._far(b["left_at"] - now))
                    b["lands"] = self._spear.lands
                    self._shots["spears"] += 1
                    self.log.info("  the spear is on its way (one less after %.1f s%s)", since,
                                  ", %.1f s after the backflip" % (b["left_at"] - self._flipped_at) if self._first_part() else "")
                    if b.get("taken", 0) > b.get("first", 0):
                        SOONER.append(max(0.0, min(1.5, b["left_at"] - b["taken"])))
                        del SOONER[:-3]
            elif went is False and key == "m1":
                if self._spear.there(now):  # nothing leaves while an older one still sticks somewhere: get that one first
                    self.log.info("  M1 did nothing, a spear still sticks %.0f away -> grapple in", self._spear.both.spear.n)
                    self._beat = b = self._new_beat("spear", now, frame)
                    key, since = "spear", 0.0
                elif b["tries"] < 3 and not self._landing():
                    self.log.info("  M1 did not throw a spear -> again")
                    log.save_frame(frame, "no_spear_less", ext="jpg", keep=10)
                    self.inp.tap(self.k["slash"], hold=0.04)
                    self._spear.fire(time.monotonic(), self._far(.9))
                    b.update(at=now, tries=b["tries"] + 1, changed=0, lands=self._spear.lands, count=vision.spear_count(frame, self.cfg))
                    return "attack"
                else:
                    self.log.info("  still no spear thrown (or the counter can't be read)")
                    b["off"] = True
            elif went is False:  # a skill did not go off: closer, the combo brings it again
                self._beat = None
                if b["high"] and self._skill_range(key) != "close":
                    self._closer[key] = max(250, min(self._reach(key), .85 * b["high"]))
                self.log.info("skill %s did not go off from %s high", key, "%.0f" % b["high"] if b["high"] else "?")
                self._fails += 1
                if self._fails >= 2:  # don't fall down pressing it again and again: a spear in between
                    self._fails, self._opening = 0, True
                return None
        numbers = vision.damage_numbers(frame, self.cfg)
        if numbers:
            self._empty = 0
        hurt = key in ("m1", "spear", "3") and numbers
        b["quiet"] = b["quiet"] or not hurt  # numbers of the shot before are gone
        if hurt and b["popped"] is None and now > b["lands"] - .6 and since > (.8 if b["quiet"] else 1.4) \
                and not self._spear.there(now):
            b["popped"] = since
            self._spear.away = False
        close = self._spear.there(now) and (self._spear.time_left() or 9) < .5
        if now - b["pic_at"] > .5 and not close:  # to check afterwards how the numbers looked
            b["pic_at"] = now
            log.save_frame(frame, "pull_%s" % key, ext="jpg", keep=60)
        why = self._beat_over(now)
        if near_skill and key in self.k.get("close_skills", []):  # the game has the camera now, no number means anything
            if why is None:
                self.safety.sleep(0.01)
                return "pull"
            self._up.clear()  # it left us somewhere: the next certain number tells where
        elif near_skill:  # skill 5 holds us up in the air and swallows every backflip until it is over
            why = why or self._watch_numbers(self._beat_over, .1)
            if why is None:
                return "pull"
        if why is None:
            if now - b.get("first", b["at"]) > self.c.get("pull_after", {}).get(key, .1) and self._time_to_pull(b, now):
                # without W until the spear has left: it lands ahead of us anyway, and W takes us even further past the ones below us
                self._pull(walk=b["off"] or not b.get("taken"))
                self._boost_down(now, b)
            elif b.get("taken") and not b["off"] and self._pull_since is not None:
                self._let_go_hooks()
            why = self._watch_numbers(self._beat_over, self._keep_looking(b))
        if why is None:
            return "pull"
        path = self._spear.path[-400:]
        said = " ".join("%.0f" % n for n in path[::max(1, len(path) // 8)] + path[-1:]) or "never there"
        if why.startswith("-"):  # not popped: too old, too far or never seen. No reason for a backflip
            self.log.info("  %s after %.1f s, no backflip | left number %s", why[1:], since, said)
            self._beat = None
            self._spear.clear()
            return None
        self._let_go_hooks()
        if not self._gas_again():
            return self._wait()
        did = self._flip_up(why)
        if did != "hover":
            self.log.info("  %.1f s after it | left number %s | %.0f pictures a second", since, said, self._rate)
            size = vision.NUMBER_SIZE
            if size.pixels and size.sure and size.placed and not size.told:
                size.told = True
                self.log.info("numbers at the crosshair: %d pixels big, %d beside and %d below", size.pixels, size.aside, size.below)
            if key == "m1" and not b["off"] and self._first_part():
                self._late = dict(count=b["count"], at=b["at"], far=b["high"] or 300, less=0)
            self._beat = None
            if not why.startswith("about"):  # a good one, that is how it should be
                self._idle = 0
                # it pops during the backflip at the latest, and nothing else goes off before it has exploded
                self._exploding(self._spear.both.gone_since if "popped" in why else self._flipped_at)
                self._spear.done(time.monotonic())
            elif key in ("m1", "spear", "3") and (b["off"] or since > .5):
                if self._spear.known is not None and self._spear.n < 2 * self._spear.near:
                    self._exploding(self._flipped_at)
                    self._spear.done(time.monotonic())
                elif not self._spear.there(now):
                    self._exploding(max(self._flipped_at, b["lands"]))  # we are close, so it pops as soon as it lands
        return did

    def _keep_looking(self, b):
        """For how many seconds to look only at the numbers now. Reading a whole picture takes a tenth of a second, and we
        fall 40 in that time: so never in the last half second before the backflip."""
        now = time.monotonic()
        if b["off"] and self._soon_in_range(now):
            return .6
        if b["at"] < b.get("taken", 0):     # until the next M1
            return max(.02, min(.1, b["taken"] - now))
        left = self._spear.time_left() if self._spear.there(now) else None
        if left is not None and left < .5:
            return left + .3
        if self._up.h is not None and self._up.h < 300 and 0 < b["lands"] - now < .4:
            return .5
        return .2

    def _gas_again(self):
        """Is the gas ready for a backflip? If the last whole picture said no, look again right now."""
        if not self._gas_ok and not (self._first_part() and self._gas_was and time.monotonic() - self._spaced < 2):
            frame = self.inp.capture.grab()
            self._gas_ok = frame is not None and vision.boost_ready(frame) and vision.gas_left(frame) > .01
        elif not self._gas_ok:
            self._gas_ok = True
        return self._gas_ok

    def _beat_over(self, now):
        """Why it is time for the backflip after the last spear or skill, or None. Starts with "-" when the wait is over
        without a reason for a backflip."""
        b, since = self._beat, now - self._beat["at"]
        key = b["key"]
        if self._hits_here(key):
            return "after skill %s" % key if since > self.c.get("flip_after", {}).get(key, 1.2) else None
        early = since < self.c.get("flip_after", {}).get(key, .2)
        high = self._up.at(0) if self._confirmed(now) else None
        why = None if early else self._spear.over(now)  # its number is proof enough, don't wait for the counter
        early = early or not b["off"]
        if why and high is not None and high > 300:
            why = None  # the white number says that we are far up, so the other one was no spear
        if why or self._landing():
            return why or "about to land"
        if early:
            return None
        if self._spear.there(now):
            return None  # the left number is there: that is the one that counts
        if self._spear.known is not None and self._spear.gone(now) and now - self._spear.both.gone_since > .6:
            return "-the number is gone, but it was still far"
        near = high is not None and high < self.c.get("skill_flip_height", 165)
        if b["popped"] and near:
            return "damage after %.1f s" % b["popped"]
        # it landed while we were close: then it pops at once, without any number
        if now > b["lands"] + .05 and near and self._up.v < 0:
            return "%.0f above them, so it popped" % high
        if now > b["lands"] + self.c.get("beat_seconds", 4.0):
            return "-nothing seen"
        return None

    def _track_height(self, now):
        fresh = self._dist is not None and self._dist < 1300 and now - self._dist_at < .05 and self._pitch > math.radians(60)
        height = self._dist * math.sin(self._pitch) if fresh else None
        self._up.step(now, height)
        # how much the numbers may change until the next picture: as much as we really fall. Always the most we could fall made the
        # reading jump around in the simulation
        numbers.RATE[0] = max(numbers.FASTEST, min(1000.0, -1.25 * self._up.v)) if self._first_part() else numbers.FASTEST
        if height is not None:
            self._low = self._low + 1 if height < 60 else 0
            self._ground = self._ground + 1 if height < 25 else 0
            self._ground_since = (self._ground_since or now) if height < 25 else None
        if self._up.h is not None and self._up.h > 150:
            self._hops = 0

    def _standing(self, now):
        """Do we stand on the ground? Falling past it takes a tenth of a second, standing there lasts."""
        return self._ground_since is not None and now - self._ground_since > .2 and now - self._dist_at < .15

    def _off_the_ground(self, now):
        """A backflip does not lift us from the ground, so look up and boost (the player, 2026-12-22 13:57). None = not
        needed, or not possible right now."""
        b = self._beat
        if b is not None and self._first_part() and b["key"] in self.k.get("close_skills", []) \
                and now - b["at"] < self.c.get("flip_after", {}).get(b["key"], 1.2):
            return None     # the skill swallows the boost: on 2026-12-31 21:09 we stayed down and were grabbed
        if not self._standing(now) or not self._gas_ok or now - max(self._boosted_at, self._flipped_at) < 1 \
                or b is not None and now - b["at"] < self.k.get("float_seconds", {}).get(b["key"], 0):
            return None
        self._beat, self._ground_since, self._hops, self._ground = None, None, 0, 0
        self._let_go_hooks()
        self._face_the_heap()
        return self._boost_up("on the ground (%.0f high): looking up and boosting" % self._dist, self.c.get("escape_degrees", 65))

    def _off_the_roof(self, now, frame=None):
        """After the titan form: standing on something high (2026-12-29 13:48: 156 above the ground for 67 s, until the mission
        was given up). We never come down there, so no backflip, and only after a backflip it looks for the last ones.
        In the air it takes no more than about 5 s from one backflip to the next."""
        quiet = now - max(self._boosted_at, self._flipped_at, self._fired_at, self._gear_ticks[1], self._crossed_at if self._first_part() else 0)
        if self._beat is not None or self._hunt is not None or self._shift_due or not self._gas_ok or not self._last_ones() \
                or quiet < (6 if self._nobody_below(now, 3) else 15):
            return None
        if self._first_part() and frame is not None and now - self._place_tried > .5:
            seen = self._find_place(frame, now)
            if seen and seen[0] > 150:      # 533 and 860 high in the air on 2027-01-01, only the number under the crosshair was not to be read
                self._up.step(now, seen[0])
                return self._flip_up("nothing readable for %.0f s, the ground shows that we fly" % quiet)
        self._let_go_hooks()
        return self._boost_up("nothing happens up here for %.0f s, we must be standing on something -> boosting off" % quiet, 40)

    def _boost_up(self, why, up=None):
        """A boost out of the fight, where the camera otherwise looks straight down. The game keeps pushing us to where the
        camera looks for a moment, so that has to stay up until we are really on our way. (Until 2026-12-22 it turned down
        again at once: in the night run we were still on the ground after nearly every one of these boosts.)"""
        up = self.c.get("boost_degrees", 16) if up is None else up
        did = self._boost(why, up)
        self._rising = time.monotonic() + self.c.get("boost_hold_seconds", 1.0), up
        self._from_below = self._first_part()
        self._up.clear()    # nothing to be read up there, and what we knew about our height is over
        return did

    def _rise(self, now):
        """Such a boost is carrying us up: keep looking up and flying ahead. None = over, on with the fight."""
        if self._rising is None:
            return None
        if now < self._rising[0]:
            self._walk()
            self.safety.sleep(.02)
            return "rise"
        self._rising = None
        if self._gather:
            self._camera_down()
        return None

    def _flip_up(self, why):
        """Backflip as soon as the gas bar allows it. From the ground it does not lift us, so boost up instead."""
        now = time.monotonic()
        if not self._gas_ok or now - self._flipped_at < 1 or now - self._boosted_at < 1:
            self.safety.sleep(0.01)
            return "hover"
        if self._ground_since is not None and self._dist is not None and self._dist < 12 and not self._standing(now) and now - self._ground_since < .3:
            self.safety.sleep(0.01)     # down already: see first if we stand there, then a flip would do nothing
            return "hover"
        self._low = 0
        self._hops += 1
        self._idle += 1
        where = "?" if self._up.h is None else "%.0f" % self._up.h
        if self._ground >= 3 or self._hops > 2 or self._standing(now):
            self._hops, self._ground, self._ground_since = 0, 0, None
            self._face_the_heap()
            return self._boost_up("down on the ground (%s high): up and away" % where, self.c.get("escape_degrees", 65))
        if why == "about to land" and self._first_part() and not self._diving and (self._up.h or 0) > 120:
            why = "in range"
        return self._hop("%s (%s high)" % (why, where))

    def _height(self):
        """How high we are above whatever is under the crosshair, or None when we can't tell."""
        if self._dist is None or self._dist >= 1300 or self._pitch < math.radians(25):
            return None
        if time.monotonic() - self._blast_at < 1 and self._dist_sure < .7:
            return None  # fire and smoke: the number can't be read well
        return self._dist * math.sin(self._pitch)

    def _sure_height(self, frame):
        """Looking down on the way to the wall: the height when this one picture shows it clearly, or None. (Clear numbers in the
        pictures of 2026-12-31: .75 to .83 sure, misread ones .46 at most.)"""
        if self._pitch < math.radians(70):
            return None
        d, sure = vision.crosshair_distance(frame)
        return d * math.sin(self._pitch) if d is not None and sure > .6 and d < 1300 else None

    def _hop(self, why):
        """Backflip: look down, S twice. Shoots us 200-300 up. Every moment counts, so the camera is only turned
        first if it does not look down yet. Afterwards it is turned all the way down in any case."""
        self.log.info("backflip: %s", why)
        self._shots["backflips"] += 1
        self._stop_moving()
        steep = self._pitch > math.radians(55)
        if not steep:
            self._camera_down()
        for _ in range(2):
            self.inp.tap(self.k["back_swerve"], hold=0.04)
            self.safety.sleep(self.c.get("double_tap_gap", 0.08) * .75)
        if why.startswith("after skill") and self._first_part():
            self._until_it_goes_off()
        self._diving = False
        self._flipped_at = time.monotonic()
        self._from_below = False
        if not self._gathered or self._pulled_at < self._last_hop:      # the grapple down to them takes us back again
            self._moved(-60)
        self._last_hop = self._flipped_at
        if self._up.v < -430:
            self.log.info("  we fell %.0f a second", -self._up.v)
        self._up.flip()
        numbers.RATE[0] = numbers.FASTEST
        self._watch_gas(1.1)
        if steep:
            self._camera_down(whole=why.startswith("after skill"))
        self._sure = 0
        return "backflip"

    def _until_it_goes_off(self):
        """Skill 2 swallows the first backflip every time, and .8 s later we were 40 high between them. So S twice again and again until
        the gas bar turns grey."""
        begin, grab = time.monotonic(), self.inp.capture.grab
        for n in range(8):
            frame = grab()
            if frame is not None and vision.hud_visible(frame) and not vision.boost_ready(frame):
                if n:
                    self.log.info("  it went off at try %d, %.1f s later", n + 1, time.monotonic() - begin)
                return
            if time.monotonic() - begin > 1.2:
                return
            for _ in range(2):
                self.inp.tap(self.k["back_swerve"], hold=0.03)
                self.safety.sleep(.05)

    def _boost(self, why, up=None):
        """Double Space: shoots us the way the camera looks. Level or a little up = far over the map."""
        self.log.info("%s", why)
        self._stop_moving()
        self._walk()
        self._look_at_pitch(-math.radians(self.c.get("boost_degrees", 16) if up is None else up))
        self.safety.sleep(0.06)
        self.inp.tap(self.k["boost"], hold=0.05)
        self.safety.sleep(self.c.get("double_tap_gap", 0.08))
        self.inp.tap(self.k["boost"], hold=0.05)
        self._boosted_at = self._launched_at = time.monotonic()
        self._moved(500 * math.cos(self._pitch))
        self._watch_gas(2.0)
        self._sure = self._low = 0
        return "boost"

    # -- held by a titan -------------------------------------------------------
    def _watch_gas(self, grey_for):
        """A boost or flip was just pressed. If it went off, the gas bar turns grey and stays so for grey_for s."""
        self._try = (time.monotonic(), grey_for) if self._gas_ok else None

    def _grabbed(self, frame):
        """While a titan holds us, boosts and flips do nothing and the gas bar stays purple (seen in the runs of
        20:53 and 21:44). Two in a row without effect = held. The game then shows W, A, S or D and that key has to
        be pressed (the player). How the letter looks is not known yet, so press all four in turn, try a flip now and
        then to see if we are free, and keep pictures of it."""
        now, g = time.monotonic(), self._grab
        if not self._gas_ok:  # a boost or flip went off
            if g is not None:
                self.log.info("free again after %.1f s", now - g["since"])
                self._sure = self._low = self._hops = 0
            self._try, self._grab, self._no_effect = None, None, 0
            return None
        b = self._beat
        if g is None and b is not None and b["key"] in self.k.get("float_seconds", {}) \
                and now - b["at"] < self.c.get("flip_after", {}).get(b["key"], 0):
            self._try = None  # skill 5 swallows boosts and flips, that is no titan (it looked like one three times, 01:21-01:26)
            return None
        if g is None:
            if self._try is None or now - self._try[0] < self.c.get("no_effect_seconds", 0.5):
                return None
            late = now - self._try[0] > self._try[1]  # looked too late, it may have been grey in between
            self._try = None
            if late:
                return None
            self._no_effect += 1
            if self._no_effect < 2:
                if self._gather and self._gather.get("stage") == "route" and self._gather.get("step") not in ("flips", "aim"):
                    return self._boost("the boost did not go off: again", self._gather.get("up"))
                if self._rising is not None:
                    return self._boost_up("the boost did not go off: again", self._rising[1])
                return self._hop("the last one did not go off: again")
            self.log.info("a titan holds us: boosts and flips do nothing -> pressing W A S D")
            self._stop_moving()
            self._lock, self._open_shots = None, []
            g = self._grab = {"since": now, "keys": 0, "pics": 0, "pic_at": -99.0, "flip_at": now}
        if now - g["since"] > self.c.get("grab_give_up_seconds", 10):
            self.log.info("still not free after %.0f s: going on as usual", now - g["since"])
            self._try, self._grab, self._no_effect = None, None, 0
            return None
        if now - g["pic_at"] > .4 and g["pics"] < 15:
            g["pics"], g["pic_at"] = g["pics"] + 1, now
            log.save_frame(frame, "grab%02d" % g["pics"], ext="jpg", keep=10)
        if now - g["flip_at"] > 1:
            g["flip_at"] = now
            self._look_at_pitch(UP_LIMIT)
            for _ in range(2):
                self.inp.tap(self.k["back_swerve"], hold=0.04)
                self.safety.sleep(self.c.get("double_tap_gap", 0.08) * .75)
            self._flipped_at = time.monotonic()
            return "grabbed"
        keys = self.k.get("escape_keys", ["w", "a", "s", "d"])
        self.inp.tap(keys[g["keys"] % len(keys)], hold=0.04)
        g["keys"] += 1
        self.safety.sleep(0.02)
        return "grabbed"

    def _turn_to(self, yaw):
        yaw -= self._yaw
        self._turn(math.atan2(math.sin(yaw), math.cos(yaw)), 0)

    def _aim(self, frame, x, y):
        """Turn so that the point (window fractions) comes to the middle of the screen."""
        H, W = frame.shape[:2]
        f = focal(H)
        self._ratio = W / H
        yaw, pitch = self._direction(x, y)
        yaw, pitch = yaw - self._yaw, pitch - self._pitch
        tol = self.c.get("aim_tolerance_degrees", 0.6)
        if max(abs(yaw), abs(pitch)) >= math.radians(tol):
            gain = self.c["aim_gain"]
            self._turn(gain * yaw, gain * pitch, f)

    def _steer(self, frame, t):
        """Turn toward a titan that is still far away. With walls and roofs around: look a little above it, so
        that the hooks carry us over them. In the open there is nothing up there to hook into, so look at the
        ground on the way to it, hook_distance away (the number tells)."""
        if self.c.get("map_has_walls", False):
            return self._aim(frame, t.cx, t.cy - self.c.get("fly_high", 0.06))
        yaw, pitch = self._direction(t.cx, t.cy)
        # stay close enough to its direction to keep it on the screen
        self._look_ahead(frame, pitch - math.radians(5), pitch + math.radians(25), self.c["aim_gain"] * (yaw - self._yaw))

    def _look_ahead(self, frame, least, most, turn=0.0):
        """Tilt the camera (between least and most) until the thing under the crosshair is about hook_distance away."""
        want, step = self.c.get("hook_distance", 280), math.radians(5)
        if self._dist is not None and self._dist < .7 * want:
            tilt = -step
        elif self._dist is None or self._dist > 1.3 * want:
            tilt = step
        else:
            tilt = 0
        tilt = max(least, min(most, self._pitch + tilt)) - self._pitch
        if max(abs(turn), abs(tilt)) > math.radians(self.c.get("aim_tolerance_degrees", 0.6)):
            self._turn(turn, tilt, focal(frame.shape[0]))

    def _turn(self, yaw, pitch, f=None):
        """Turn the camera by angles (radians; + = right / down)."""
        f = f or self._f
        self._f = f
        kx = self.c["mouse_units_per_pixel"]
        ky = self.c.get("mouse_units_per_pixel_y") or kx * UP_DOWN
        # 3000 was the most for one turn. With a slow mouse in the game half a turn takes 7800: after "turn around" behind the wall we had only
        # turned 70 degrees, did not know it, and went into the forest instead of back over the wall (2027-01-01 00:16)
        self.inp.move_relative(yaw * f * kx, pitch * f * ky, max_units=30000 if self._gate else 3000, pause=0.002)
        self._yaw += yaw
        self._pitch = max(-UP_LIMIT, min(UP_LIMIT, self._pitch + pitch))

    def _camera_down(self, whole=False):
        """Turn further down than the camera can go: now we know again where it looks."""
        # Shiganshina: a bit further than needed is enough, and much faster than always the whole way (not after a skill that levels it)
        self._turn(0, max(math.radians(45), UP_LIMIT - self._pitch + math.radians(25)) if self._gate and not whole else 2 * UP_LIMIT)
        self._pitch = UP_LIMIT

    def _look_at_pitch(self, pitch):
        self._turn(0, pitch - self._pitch)

    # -- moving ----------------------------------------------------------------
    def _walk(self):
        if self.k["forward"] not in self.inp.held:
            self.inp.down(self.k["forward"])

    def _stop_moving(self):
        """Let go of everything the flying holds down."""
        for key in (self.k["left_hook"], self.k["right_hook"], self.k["boost"], self.k["forward"]):
            if key in self.inp.held:
                self.inp.up(key)
        self._leg_since = self._trip_since = self._pull_since = None
        self._up.pulled = self._up.boosted = False

    def _fly(self, size=0.0, gas=True):
        """Hook + boost + forward, held over many ticks while the aim keeps correcting. Every
        fly_leg_seconds the other hook takes over. No closer after fly_stuck_seconds -> launch over it."""
        now = time.monotonic()
        if self._trip_since is not None and now - self._trip_since > self.c.get("fly_stuck_seconds", 5):
            if self._high():
                self._trip_since = now  # already high: no need for more height
            else:
                self.log.info("not getting closer -> up and over")
                return self._launch()
        if self._trip_since is None or size > self._trip_size * 1.2:
            self._trip_since, self._trip_size = now, size
        self._walk()
        if not self.c.get("hooks", True):  # open map: only the boost, there is nothing to hook into
            if gas and self._gas_ok and now - self._boosted_at > 2:
                for _ in range(2):
                    self.inp.tap(self.k["boost"], hold=0.05)
                    self.safety.sleep(self.c.get("double_tap_gap", 0.08) * .75)
                self._boosted_at = time.monotonic()
            return "fly"
        self._hook(gas)
        return "fly"

    def _hook(self, gas):
        """Fire a hook where the crosshair is and hold it. Every fly_leg_seconds the other hook takes over."""
        now = time.monotonic()
        if self._leg_since is None or now - self._leg_since > self.c.get("fly_leg_seconds", 0.9):
            self.inp.up(self._leg_hook)
            left, right = self.k["left_hook"], self.k["right_hook"]
            self._leg_hook = right if self._leg_hook == left else left
            self.inp.up(self.k["boost"])
            self.inp.down(self._leg_hook)
            if gas:
                self.inp.down(self.k["boost"])
            self._leg_since = now

    def _let_go_hooks(self):
        self._up.pulled, self._pull_since = False, None
        self._up.boosted = False
        for key in (self.k["left_hook"], self.k["right_hook"], self.k["boost"]):
            if key in self.inp.held:
                self.inp.up(key)
        self._leg_since = None

    def _launch(self, back=False):
        """Look up (launch_degrees), double-tap Space to shoot into the sky, then look down over the map
        (or at the titan we are on). back=True: first a step back, away from the wall in front."""
        self._launch_next = False
        self._stop_moving()
        self._sure = 0
        self.log.info("launching into the sky")
        if back:
            self.inp.hold(self.k["back_swerve"], self.c.get("step_back_seconds", 0.25))
        up = self.c.get("launch_degrees", 80)
        if up < 80:  # open map: up and forward
            self._walk()
            self._look_at_pitch(-math.radians(up))
        else:
            self._turn(0, -2 * UP_LIMIT)  # further than the camera can go: now it surely looks up
            self._pitch = -UP_LIMIT
        self.safety.sleep(0.08)
        self.inp.tap(self.k["boost"], hold=0.05)
        self.safety.sleep(self.c.get("double_tap_gap", 0.08))
        self.inp.tap(self.k["boost"], hold=0.05)
        self._watch_gas(2.0)
        self.safety.sleep(self.c.get("launch_seconds", 0.9))  # on the way up
        down = math.radians(self.c.get("look_down_degrees", 15))
        self._look_at_pitch(max(down, min(math.radians(75), self._lock["pitch"])) if self._lock else down)
        if self._lock:  # from up here the same titan is further down
            self._lock.update(seen=time.monotonic(), pitch=max(self._lock["pitch"], self._pitch), moved=True)
        self._walk()
        self.safety.sleep(0.1)
        self._above = []
        self._launched_at = time.monotonic()
        return "launch"

    # -- hitting ---------------------------------------------------------------
    def _attack(self, frame, hud):
        """Sure it is a titan, in the open and in range: ONE skill or ONE spear, then everything is checked
        again. W stays held. None = nothing ready."""
        if time.monotonic() - self._skill_at < self.c.get("skill_busy_seconds", 1.2):
            return None  # the last skill is still going on, nothing else works meanwhile
        self._let_go_hooks()
        self._walk()
        # the next one of the combo has to be used from close by (skill 2): only spears until we are down there
        if not self._next_close(frame) and self._press_next(frame, "combat_skills"):
            return "attack"
        if (hud["spears"] or 0) >= 0.06:
            self.inp.tap(self.k["slash"], hold=0.04)
            self._shots["spears"] += 1
            self.safety.sleep(self.c["attack_interval"])
            return "attack"
        return None

    def _clicks(self, n):
        for _ in range(n):
            self.inp.tap(self.k["slash"], hold=0.04)
            self.safety.sleep(self.c["attack_interval"] * random.uniform(0.9, 1.15))

    def _next(self, frame, which):
        """The combo (keys.combat_skills on the gear, keys.titan_skills as titan): the slots in that order, over
        and over. One that is on cooldown is skipped. (position, slot), or None when none of them is ready."""
        combo, p = self.k.get(which) or [], self._pressed
        if which == "combat_skills" and self.k.get("flares"):
            combo = [key for key in combo if key not in self.k["flares"]]
        once = self._once() if which == "titan_skills" else []
        if p and p["which"] == which and p["key"] in once:
            if p["key"] in self._on:
                p = None
            elif time.monotonic() - p["time"] < .6:
                return None     # its slot goes dark in a moment
        if p and p["which"] == which and .3 < time.monotonic() - p["time"] < 5 and \
                p["tries"] < (20 if which == "titan_skills" else 5) and \
                p["at"] < len(combo) and combo[p["at"]] == p["key"] and vision.skill_ready(frame, self.cfg, int(p["key"])) and \
                self._enough_spears(frame, which, p["key"]):
            return p["at"], p["key"]  # still ready after we pressed it: it did not go off, so once more
        for i in range(len(combo)):
            at = (self._combo_at[which] + i) % len(combo)
            if combo[at] in once and combo[at] in self._used:
                continue
            if vision.skill_ready(frame, self.cfg, int(combo[at])) and self._enough_spears(frame, which, combo[at]):
                return at, combo[at]
        return None

    def _enough_spears(self, frame, which, key):
        """A skill that throws thunder spears does nothing when there are too few left, although its slot looks ready
        (2026-12-23 00:06: skill 5 pressed five times with 1 to 3 left, and it fell without a backflip)."""
        needs = self.k.get("skill_spears", {"3": 3, "5": 4}).get(key, 0) if which == "combat_skills" else 0
        return not needs or vision.spears_left(frame, self.cfg) >= needs

    def _next_close(self, frame):
        """The next slot of the gear combo if it is one that only works from close by (keys.close_skills)."""
        n = self._next(frame, "combat_skills")
        return n[1] if n and n[1] in self.k.get("close_skills", []) else None

    def _press_next(self, frame, which):
        """Press the next slot of the combo. False = nothing ready."""
        n = self._next(frame, which)
        if n is None:
            return False
        at, key = n
        p, now = self._pressed, time.monotonic()
        again = p and (p["which"], p["at"]) == (which, at) and now - p["time"] < 5
        self.inp.tap(key)
        self._shots["skills"] += 1
        self._skill_at = time.monotonic()
        self._pressed = dict(which=which, at=at, key=key, time=self._skill_at, tries=p["tries"] + 1 if again else 1)
        self._combo_at[which] = at + 1
        self.safety.sleep(self.c.get("skill_gap_seconds", 0.06))
        return True

    # -- nothing to see --------------------------------------------------------
    def _no_target(self, frame):
        """No titan on screen: never shoot. Look around once, then steeper down if we are high up (they are below
        us then), else launch for a better view."""
        self.no_target_turns += 1
        around = self.c["search_turns_before_moving"]
        if self.form == "gear":
            if self._on_ground() and self.no_target_turns > 1 and time.monotonic() - self._launched_at > 3:
                self.log.info("on the ground and no titan in sight")
                self.no_target_turns = 0
                return self._launch()  # never stand around down here
            if around < self.no_target_turns <= 2 * around:
                high = self._dist is not None and self._dist * math.sin(max(0, self._pitch)) > 200  # N/A = very high
                if self.no_target_turns == around + 1 or high:
                    self._stop_moving()
                    self._look_around(frame, 45)
                    return "search"
        self._stop_moving()
        if self.no_target_turns > around:
            self.no_target_turns = 0
            if self.form == "titan":
                self._walk()
                self.safety.sleep(1.0)
                return "move"
            # nobody here: up, and off to another part of the map (each time another way and a bit further)
            self._explored += 1
            self.log.info("no titan in sight -> flying on to look elsewhere")
            self._launch()
            self._turn(math.radians(110), math.radians(20) - self._pitch)
            self._explore = time.monotonic() + min(8, 2 + 1.5 * self._explored)
            return "launch"
        self._look_around(frame)
        return "search"

    def _look_around(self, frame, down=None):
        """A bit less than one screen to the right, looking slightly down."""
        self._f = focal(frame.shape[0])
        down = math.radians(down or (self.c.get("look_down_degrees", 15) if self.form == "gear" else 45))
        self._turn(math.radians(self.c.get("search_turn_degrees", 60)), down - self._pitch)
        self.safety.sleep(self.c.get("search_pause_seconds", 0.12))
