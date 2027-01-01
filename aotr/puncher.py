"""Pressing one key or button over and over on its own thread: punches in a raid, E in a cutscene."""
import threading
import time

from .inputs import RobloxNotInFront
from .safety import EmergencyStop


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
