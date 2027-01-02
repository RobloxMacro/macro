"""Every mission begins the same way, before anything else is done (the player, 2026-12-22 01:03):
1. shift lock on (after every RETRY the game starts with it off),
2. zoomed out all the way,
3. how far does the camera turn per mouse unit,
4. look the way the boosts should go. We spawn at another spot of the platform and turned by up to 35 degrees each
   time, so the mountains around the map tell where we look (compass.py)."""
import json
import math

import cv2

from . import calibrate, compass, log, vision

REMEMBER = log.ROOT / "logs" / "camera.json"       # the last camera measurement on this PC
LOCK_UNITS = 300   # how far the mouse moves for the shift lock test: about 19 degrees


def apart(a, b):
    """How many times as big one measurement is as the other, in the direction where they differ more."""
    return max(max(x / y, y / x) for x, y in zip(a, b))


class Start:
    def __init__(self, cfg, cap, inp, safety):
        self.cfg, self.cap, self.inp, self.safety = cfg, cap, inp, safety
        self.c = cfg["combat"]
        self.log = log.get()
        self._turned = None         # degrees that LOCK_UNITS turned us
        self._twice = None          # does the key have to be pressed twice in a new mission? None = not known yet
        self.faced = False          # the mountains told which way we look, before the first boost
        self._gate = False          # Shiganshina
        self._sure = False          # the known value comes from two tests on this PC that said the same
        self._remember()

    def _remember(self):
        """Start from what was measured last on this PC. config.json has the value of one PC and one display scaling: on
        2026-12-22 23:17 the measurement failed, and everything was turned a third too little."""
        try:
            with open(REMEMBER) as f:
                x, y, *sure = (float(v) for v in json.load(f))
        except (OSError, ValueError, TypeError):
            return
        if .05 < x < 50 and .85 < y / x < 1.15:
            self.c["mouse_units_per_pixel"], self.c["mouse_units_per_pixel_y"] = x, y
            self._sure = bool(sure)

    def prepare(self, fresh):
        """fresh = a new mission has just been loaded, so we stand on the start platform."""
        self.faced = False
        self._locked = self._shift_lock(fresh)
        self._zoom_out()
        self._measure()
        self._face_the_map(fresh)
        frame = self.cap.grab()
        if frame is not None:
            log.save_frame(frame, "start", ext="jpg", keep=30)

    def prepare_raid(self, fresh):
        """The same for a raid, but quick: he is waiting, and the fog hides what the careful measurement needs (2026-12-27
        16:49: 13 s for nothing). So the value from last time is used when there is one."""
        self.faced = False
        self._locked = self._shift_lock(fresh)
        self._zoom_out()
        quick, known = self._quick(), self._known()
        if quick and apart(quick, known) > 1.15:
            quick = self.twice(quick)
        elif quick:
            quick = known
        if quick or self._sure:
            self.c["mouse_units_per_pixel"], self.c["mouse_units_per_pixel_y"] = quick or known
            self.log.info("camera: %.3f / %.3f mouse units per pixel", *(quick or known))
        else:
            self._measure()

    def prepare_gate(self, fresh):
        """The same for Shiganshina, in about a second: titans stand in the town too, and while we measured for 15 s one of
        them took us before the first boost (2026-12-31 16:36). So the known mouse speed counts, one turn shows both whether
        shift lock is on and where the gate should be, and the camera is not levelled: we always spawn looking 4 degrees up."""
        self.faced = False
        self._gate = True
        if not self._sure or not fresh:
            return self.prepare(fresh)
        right = self.c.get("gate_usual", 3)
        self.inp.scroll(-self.c.get("zoom_out_notches", 25))
        frame = None
        for presses in range(4):
            self.inp.tap(self.cfg["keys"]["lock"])      # a mission begins with it off
            if self._twice and not presses:
                self.safety.sleep(.1)
                self.inp.tap(self.cfg["keys"]["lock"])
            self.safety.sleep(.2)
            before = self.cap.grab()
            self._turn(right + 12, 4)
            after = self.cap.grab()
            self._turn(-12, 0)
            angle = self._angle(before, after)
            if after is not None and vision.crosshair_elsewhere(after):
                angle = 0       # it went with the mouse. (Titans walking past looked like a turn of the camera, 2026-12-31 18:11)
            if angle is None or angle:
                if presses:
                    self._twice = not self._twice
                break
            self.log.info("shift lock is off -> switching it on")
        else:       # as careful as everywhere else
            self.log.warning("the camera does not follow the mouse, even after pressing the shift lock key")
            return self.prepare(fresh)
        self._locked = True
        if angle and not .8 < angle / (right + 12) < 1.25:
            self.log.info("the mouse turns us %.0f degrees instead of %.0f: measuring it again", angle, right + 12)
            self._turn(-right, 0)
            self._gate = False      # somebody changed the mouse speed: what was sure before is not any more
            return self.prepare(False)
        frame = self.cap.grab()
        seen = None if frame is None else compass.get("gate").look(frame)
        if seen and abs(seen[0]) < 25:
            self._turn(-seen[0], 0)
            self.faced = seen[3]
            self.log.info("shift lock is on, the gate is %.0f degrees to the right (%s) -> that way", right - seen[0], "sure" if seen[3] else "probably")
        else:
            self.log.info("shift lock is on, the gate can't be seen from here -> %.0f degrees to the right, where it usually is", right)
        if frame is not None:
            log.save_frame(frame, "start", ext="jpg", keep=30)

    @staticmethod
    def _angle(a, b):
        """How many degrees the camera turned to the right, 0 = it did not, None = it did, but too little to see to tell."""
        if a is None or b is None or a.shape != b.shape:
            return 0
        t = compass.turned(a, b)
        if t is not None:
            return t[0] if t[0] > 4 else 0
        H = a.shape[0]
        diff = cv2.absdiff(a[H // 12:H // 2, ::4], b[H // 12:H // 2, ::4]).max(axis=2)
        return None if float((diff > 12).mean()) > .3 else 0

    # -- 1. shift lock ---------------------------------------------------------
    def _follows(self):
        """Does the camera turn with the mouse? True = shift lock is on."""
        a = self.cap.grab()
        self.inp.move_relative(LOCK_UNITS, 0, max_units=LOCK_UNITS)
        self.safety.sleep(.15)
        b = self.cap.grab()
        self.inp.move_relative(-LOCK_UNITS, 0, max_units=LOCK_UNITS)
        self.safety.sleep(.15)
        if a is None or b is None or a.shape != b.shape:
            return False
        t = compass.turned(a, b)
        if t is not None and abs(t[0]) < 1.5:
            return False
        if t is not None and t[0] > 4:
            self._turned = t[0]
            return True
        H = a.shape[0]  # too little to see to tell the angle: does the upper half change at all?
        diff = cv2.absdiff(a[H // 12:H // 2, ::4], b[H // 12:H // 2, ::4]).max(axis=2)
        return float((diff > 12).mean()) > .3

    def _shift_lock(self, fresh=False):
        """Checked before and after every press of the key, so it never gets switched off by mistake."""
        self._turned = None
        for presses in range(5):
            if self._follows():
                self.log.info("shift lock is on%s", " now" if presses else "")
                if fresh and presses:
                    # On one PC the first press did nothing in 1258 of 1259 missions, and finding that out took a second
                    # each time (2026-12-28). Two at once from then on, and never again when that was wrong.
                    self._twice = presses == 2 if self._twice is None else self._twice and presses == 1
                return True
            if presses < 4:
                double = fresh and not presses and self._twice
                self.log.info("shift lock is off -> switching it on%s", " (two presses, like last time)" if double else "")
                self.inp.tap(self.cfg["keys"]["lock"])
                if double:
                    self.safety.sleep(.1)
                    self.inp.tap(self.cfg["keys"]["lock"])
                self.safety.sleep(.3)
        self.log.warning("the camera does not follow the mouse, even after pressing the shift lock key")
        if fresh:   # too little to see to tell. A mission begins with it off, so one press more and it is on
            self.inp.tap(self.cfg["keys"]["lock"])
            self.safety.sleep(.3)
        return False

    # -- 2. zoom ---------------------------------------------------------------
    def _zoom_out(self):
        notches = self.c.get("zoom_out_notches", 25)
        if notches:
            self.inp.scroll(-notches)
            self.safety.sleep(.3)
            self.log.info("zoomed out")

    # -- 3. mouse units per pixel ----------------------------------------------
    def _known(self):
        x, y = self.c["mouse_units_per_pixel"], self.c.get("mouse_units_per_pixel_y")
        # until 2026-12-22 a failed measurement could save a third too much here: every boost went too steeply up
        return x, y if y and .85 < y / x < 1.15 else x * calibrate.UP_DOWN

    def _measure(self):
        """Every aim depends on it. The turn of the shift lock test is enough when it says about the same as last time, or
        the same twice; else measure carefully."""
        quick, known = self._quick() or self._quick_elsewhere(), self._known()
        r, sure = quick, quick is not None
        if quick and apart(quick, known) > 1.15:
            r = self.twice(quick)       # a wrong value from last time must not win (2026-12-23 02:39: 2.68 instead of 1.32)
        if r is None:
            r, sure = self._careful() or self._careful(), False     # the first one can fail, e.g. while the game still loads
            if r is not None and apart(r, known) > 1.4 and not (quick and apart(r, quick) < 1.15):
                # moving clouds and titans can fool it (2026-12-22 00:09: 2.3 instead of 0.85). Your mouse speed rarely changes
                self.log.info("  %.2f / %.2f is far from the last time (%.2f / %.2f): measuring again", *r, *known)
                again = self._careful()
                # gas tanks right next to us slide only half as far as everything else, and that every time
                r = again if again is not None and apart(again, r) < 1.15 and not self._sure else None
            if r is not None and self._gate and self._sure and apart(r, known) < 1.4:
                # the town and the titans in it slide differently: 1.65 instead of 1.3 on 2027-01-01 14:03, and half a turn went 46 degrees too far
                self.log.info("  measured %.2f / %.2f, but %.2f / %.2f from before was sure -> keeping that", *r, *known)
                self.c["mouse_units_per_pixel"], self.c["mouse_units_per_pixel_y"] = known
                return
            if r is None and quick and apart(quick, known) < 2:
                r = quick                               # better than an old value
        self.c["mouse_units_per_pixel"], self.c["mouse_units_per_pixel_y"] = r or known
        if r is None:
            self.log.warning("could not measure the camera (is shift lock on?) - using %.3f / %.3f", *known)
            return
        self.log.info("camera measured: %.3f mouse units per pixel left/right, %.3f up/down", *r)
        if self._sure and not sure:
            return
        self._sure = sure
        try:
            REMEMBER.parent.mkdir(exist_ok=True)
            with open(REMEMBER, "w") as f:
                json.dump([round(float(v), 4) for v in r] + [1] * sure, f)
        except OSError:
            pass

    def _quick_elsewhere(self):
        """The shift lock test could not tell how far we turned: we look at the ground (START by hand) or straight into the
        clouds. The same test a little further up and down, until it can."""
        if not self._locked:
            return None
        for up in (250, 250, 250, -1000, -250):
            self.inp.move_relative(0, -up, max_units=1000)
            self.safety.sleep(.15)
            self._turned = None
            quick = self._quick() if self._follows() else None
            if quick:
                return quick
        self.inp.move_relative(0, -500, max_units=1000)     # back to where we were
        self.safety.sleep(.15)
        return None

    def _quick(self):
        """Left/right from the shift lock test; up/down always has the same proportion to it."""
        if self._turned is None:
            return None
        frame, (x, y) = self.cap.grab(), self._known()
        if frame is None:
            return None
        now = LOCK_UNITS / (math.radians(self._turned) * calibrate.focal(frame.shape[0]))
        return now, y * now / x

    def twice(self, first=None):
        """Mouse units per pixel (left/right, up/down) from two shift lock tests in a row that say the same, or None."""
        self._turned = None
        if first is None:
            first = self._quick() if self._follows() else None
            self._turned = None
        again = self._quick() if first and self._follows() else None
        return tuple((a + b) / 2 for a, b in zip(first, again)) if again and apart(first, again) < 1.08 else None

    def calibrate(self):
        """For the Calibrate button: the same test as at every start, or None. The careful measurement can take the gas tanks
        for the whole picture: it saved 2.18 instead of 1.32, and everything turned nearly twice as far (2026-12-23 02:37)."""
        for _ in range(3):
            r = self.twice()
            if r:
                return r
        r = self._careful()     # only for a mouse so fast or slow that the test can't show it
        again = self._careful() if r and not .3 < r[0] < 4 else None
        return again if again and apart(r, again) < 1.15 else None

    def _careful(self):
        return calibrate.measure(self.cap, self.inp, self.safety, say=lambda m: self.log.info("  %s", m), settle=.15)

    # -- 4. direction ----------------------------------------------------------
    def _turn(self, right, down):
        frame = self.cap.grab()
        f = calibrate.focal(1440 if frame is None else frame.shape[0])
        x, y = self._known()
        self.inp.move_relative(math.radians(right) * f * x, math.radians(down) * f * y, max_units=3000, pause=.002)
        self.safety.sleep(.15)

    def _face_the_map(self, fresh):
        """Turn until the mountains are where they should be. When they can't be recognized, look a little to both sides:
        gas tanks or a wall can stand in front of them."""
        name = self.c.get("compass")
        if not name:
            return
        want, here = self.c.get("start_degrees", 0), 0.0    # here = how far we have turned since the first picture
        there, sure = None, False                           # the right direction, measured like here
        guess = None                                        # Shiganshina: the gate was probably there
        around = fresh or name != "gate"                    # START by hand too: mostly pressed right at the spawn
        sides = [-25, 25, -50, 50] if around else []
        leveled = False
        for _ in range(16):
            frame = self.cap.grab()
            # a new mission starts 4 degrees up and never turned far away: everything else is a mistake
            seen = compass.get(name).look(frame, 8 if fresh else 16) if frame is not None else None
            if seen and (not fresh or compass.SPAWN[0] < seen[0] - here < compass.SPAWN[1]):
                right, down, score, certain = seen
                target = here + want - right
                if certain or there is not None and abs(target - there) < 2.5:  # not so clear, but twice the same
                    there, sure = target, True
                    if abs(right - want) < 1 and abs(down) < 1:
                        self.faced = True
                        self.log.info("looking the right way (%.1f degrees off, %.0f %% sure)", right - want, 100 * score)
                        return
                    self.log.info("we look %.0f degrees too far to the %s and %.0f too far %s -> turning back",
                                  abs(right - want), "right" if right > want else "left", abs(down), "down" if down > 0 else "up")
                    self._turn(want - right, -down)
                    here = target
                    continue
                if not sure and there is None:
                    self.log.info("these could be the mountains (%.0f %% sure): looking there", 100 * score)
                    there = target
                    if name == "gate" and guess is None and -6 < target < 30:   # we always start looking nearly at it
                        guess = target
                    self._turn(want - right, -down)
                    here = target
                    continue
            if sure:    # recognized before, only from here something is in the way
                if abs(there - here) > .1:
                    self._turn(there - here, 0)
                self.faced = True
                self.log.info("looking the right way (as far as we turned)")
                return
            there = None
            if not sides:
                if leveled or not around:
                    break
                self.log.info("nothing we know -> levelling the camera")   # it may look far up or down
                self._turn(-here, 100)
                self._turn(0, 100)
                self._turn(0, -85)      # with 80 it looked 5 degrees too far down, and every boost of the route went that much
                # flatter: nearly along the ground (2026-12-28, measured at the mountains)
                here, leveled, sides = 0.0, True, [-25, 25, -50, 50] if name != "gate" else [10]
                continue
            side = sides.pop(0)
            self._turn(side - here, 0)
            here = side
        if guess is not None:
            self._turn(guess - here, 0)
            self.log.info("the gate was probably %.0f degrees to the right -> that way", guess)
            return
        # from the ground the wall can be hidden in the fog. We always start looking 2 to 20 degrees left of the gate, and in
        # the run of 2026-12-31 16:10, straight ahead, it was 9 degrees to the right
        usual = self.c.get("gate_usual", 3) if name == "gate" else 0
        if here != usual:
            self._turn(usual - here, 0)
        frame = self.cap.grab()
        if frame is not None:
            log.save_frame(frame, "fail_direction", ext="jpg", keep=10)
        best = getattr(compass.get(name), "best", None)
        if best:
            self.log.info("  the best guess was %.0f to the right, %.0f down (%.0f %% sure, %.0f %% more than the next one)",
                          best[0], best[1], 100 * best[2], 100 * best[3])
        if usual:
            self.log.warning("the gate can't be seen from here -> starting %.0f degrees to the right, where it usually is", usual)
            return
        self.log.warning("the mountains don't tell which way we look -> starting straight ahead, looking again in the air")
