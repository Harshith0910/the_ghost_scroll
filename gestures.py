"""Pure gesture engine: converts 21 MediaPipe hand landmarks into hover, click, scroll, and pause.

No camera, OpenCV, or mouse dependencies live here so it can be unit-tested offline.
"""
import math
from dataclasses import dataclass

# MediaPipe hand landmark indices
WRIST = 0
THUMB_TIP = 4
INDEX_PIP = 6
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_TIP = 12
FINGERS = ((8, 6), (12, 10), (16, 14), (20, 18))  # (tip, pip): index -> pinky

# --- Tunable thresholds ---
PINCH_ON = 0.30          # thumb-index gap / palm size to trigger a click
PINCH_OFF = 0.44         # thumb-index gap / palm size to release a click (hysteresis)
PINCH_FREEZE = 0.48      # freeze cursor below this gap so closing a pinch stays on target
PINCH_GRACE_SEC = 0.90   # keep click armed while closing a slow, deliberate pinch
PINCH_CONFIRM_FRAMES = 2 # consecutive closed frames before clicking
CLICK_COOLDOWN = 0.15    # post-release guard against flicker double-clicks

FIST_INDEX_RATIO = 1.05  # max index-tip/palm ratio for a tightly curled fist (vs O-pinch)
EXTEND_RATIO = 1.15      # tip/pip wrist-distance ratio for a finger to count as raised
SCROLL_DROP_RATIO = 1.25 # stricter ratio for ring/pinky to drop out of SCROLL accidentally

SCROLL_DEADZONE = 0.025  # fraction of frame height around anchor where scrolling stays still
SCROLL_GAIN = 6400.0     # raw wheel units/sec per frame-height offset past deadzone (120 = 1 notch)
SCROLL_MAX = 1700.0      # max raw wheel units/sec (~14 notches/sec)
SCROLL_EMIT_MIN = 8      # emit smaller pulses for smooth 60 Hz scrolling in Edge/browsers

STABLE_MIN_FRAMES = 2    # minimum consecutive frames before switching mode
STABLE_SEC = 0.030       # minimum elapsed time (s) so feel matches across 30-60 FPS webcams

# One Euro filter defaults (tuned for snappy low-lag pointer with steady hold)
CURSOR_MIN_CUTOFF = 1.8
CURSOR_BETA = 14.0
SCROLL_MIN_CUTOFF = 2.2
SCROLL_BETA = 8.0


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


class OneEuro:
    """One Euro filter: steady when still, low-latency and responsive when moving."""

    def __init__(self, min_cutoff=CURSOR_MIN_CUTOFF, beta=CURSOR_BETA, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self):
        self.x = None
        self.t = None
        self.dx = 0.0

    @staticmethod
    def _alpha(cutoff, dt):
        return 1.0 / (1.0 + 1.0 / (2.0 * math.pi * cutoff * dt))

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.t = x, t
            return x
        dt = max(t - self.t, 1e-3)
        raw_dx = (x - self.x) / dt
        self.dx += self._alpha(self.d_cutoff, dt) * (raw_dx - self.dx)
        cutoff = self.min_cutoff + self.beta * abs(self.dx)
        self.x += self._alpha(cutoff, dt) * (x - self.x)
        self.t = t
        return self.x


@dataclass
class Result:
    mode: str = "NO HAND"      # NO HAND, IDLE, HOVER, CLICK, SCROLL, PAUSED
    pointer: tuple = None      # (x, y) normalized frame fractions, only when mouse should move
    click: bool = False        # True for exactly one frame per pinch
    wheel: int = 0             # raw Windows wheel units (120 = 1 notch); positive scrolls up
    pinch: float = 1.0         # thumb-index gap divided by palm size
    pinch_frozen: bool = False # True when cursor is locked while closing a pinch
    anchor: float = None       # normalized scroll anchor y (0..1) while scrolling
    scroll_norm: float = 0.0   # -1.0 (max down) .. 0.0 (idle) .. +1.0 (max up)


class GestureEngine:
    def __init__(self, invert_scroll=False, scroll_speed=1.0,
                 min_cutoff=CURSOR_MIN_CUTOFF, beta=CURSOR_BETA):
        self.invert_scroll = invert_scroll
        self.scroll_speed = max(0.25, min(scroll_speed, 3.0))
        self.fx = OneEuro(min_cutoff=min_cutoff, beta=beta)
        self.fy = OneEuro(min_cutoff=min_cutoff, beta=beta)
        self.fscroll = OneEuro(min_cutoff=SCROLL_MIN_CUTOFF, beta=SCROLL_BETA)
        self.reset()

    def reset(self):
        self.fx.reset()
        self.fy.reset()
        self.fscroll.reset()
        self.mode = "IDLE"
        self.candidate = None
        self.candidate_t = None
        self.count = 0
        self.pinched = False
        self.pinch_frames = 0
        self.click_cooldown_until = -10.0
        self.anchor = None
        self.carry = 0.0
        self.last_t = None
        self.last_hover = -10.0

    def recenter(self):
        """Reset scroll anchor so the current hand height becomes the new neutral point."""
        self.anchor = None
        self.carry = 0.0
        self.fscroll.reset()

    def _pose(self, p, palm):
        ratios = [
            _dist(p[tip], p[WRIST]) / max(_dist(p[pip], p[WRIST]), 1e-6)
            for tip, pip in FINGERS
        ]
        up = [r > EXTEND_RATIO for r in ratios]
        idx_palm = _dist(p[INDEX_TIP], p[WRIST]) / palm

        # Tight fist: no fingers raised and index tip curled close to wrist/palm
        if not any(up) and idx_palm < FIST_INDEX_RATIO and ratios[0] < 1.02:
            return "PAUSED"

        # Two fingers (index + middle): stricter release threshold on ring/pinky while scrolling
        if self.mode == "SCROLL":
            ring_high = ratios[2] > SCROLL_DROP_RATIO
            pinky_high = ratios[3] > SCROLL_DROP_RATIO
        else:
            ring_high = up[2]
            pinky_high = up[3]

        if up[0] and up[1] and not ring_high and not pinky_high:
            return "SCROLL"

        # Index finger only -> pointer hover
        if up[0] and not up[1]:
            return "HOVER"

        return "IDLE"

    def update(self, points, t, aspect=4 / 3):
        """Process one frame. points: 21 (x, y) normalized landmarks or None. t: monotonic seconds."""
        if points is None:
            self.reset()
            return Result()

        dt = 0.0 if self.last_t is None else min(max(t - self.last_t, 0.0), 0.1)
        self.last_t = t

        # Undo rectangular aspect ratio distortion so Euclidean distances are isotropic
        p = [(x * aspect, y) for x, y in points]
        palm = max(_dist(p[WRIST], p[MIDDLE_MCP]), 1e-6)
        pinch = _dist(p[THUMB_TIP], p[INDEX_TIP]) / palm
        idx_palm = _dist(p[INDEX_TIP], p[WRIST]) / palm
        pose = self._pose(p, palm)

        x = self.fx(points[INDEX_TIP][0], t)
        y = self.fy(points[INDEX_TIP][1], t)

        # Hold/release active pinch (hysteresis guarantees one click per pinch)
        if self.pinched:
            if pinch < PINCH_OFF and pose != "PAUSED":
                return Result(mode="CLICK", pinch=pinch, pinch_frozen=True)
            self.pinched = False
            self.pinch_frames = 0
            self.click_cooldown_until = t + CLICK_COOLDOWN

        # Click requires: openly pointing beforehand (last_hover armed), forward index, not scrolling/paused
        reaching = idx_palm >= FIST_INDEX_RATIO
        hover_armed = (t - self.last_hover) < PINCH_GRACE_SEC
        can_click = (
            hover_armed
            and self.mode not in ("SCROLL", "PAUSED")
            and pose != "PAUSED"
            and t >= self.click_cooldown_until
        )

        if pinch < PINCH_ON and reaching and can_click:
            self.pinch_frames += 1
            if self.pinch_frames >= PINCH_CONFIRM_FRAMES:
                self.pinched = True
                self.anchor = None
                self.carry = 0.0
                return Result(mode="CLICK", click=True, pinch=pinch, pinch_frozen=True)
        else:
            self.pinch_frames = 0

        # Time + frame hybrid debounce so mode switches feel instant and identical at 30-60 FPS
        if pose == self.mode:
            self.candidate = None
            self.candidate_t = None
            self.count = 0
        else:
            closing_pinch = (
                self.mode == "HOVER"
                and hover_armed
                and pinch <= PINCH_FREEZE
                and reaching
                and pose == "IDLE"
            )
            if not closing_pinch:
                if pose == self.candidate:
                    self.count += 1
                else:
                    self.candidate = pose
                    self.candidate_t = t
                    self.count = 1
                held = 0.0 if self.candidate_t is None else (t - self.candidate_t)
                if self.count >= STABLE_MIN_FRAMES and held >= STABLE_SEC:
                    self.mode = pose
                    self.candidate = None
                    self.candidate_t = None
                    self.count = 0
                    self.anchor = None
                    self.carry = 0.0
                    self.fscroll.reset()

        result = Result(mode=self.mode, pinch=pinch)

        if self.mode == "HOVER":
            if pose == "HOVER" and pinch > PINCH_FREEZE:
                self.last_hover = t
                result.pointer = (x, y)
            elif hover_armed and reaching and pose in ("HOVER", "IDLE") and pinch <= PINCH_FREEZE:
                self.last_hover = t
                result.pinch_frozen = True

        elif self.mode == "SCROLL" and pose == "SCROLL":
            raw_height = (points[INDEX_TIP][1] + points[MIDDLE_TIP][1]) / 2.0
            height = self.fscroll(raw_height, t)
            if self.anchor is None:
                self.anchor = height

            offset = self.anchor - height  # positive when hand is raised
            extra = max(abs(offset) - SCROLL_DEADZONE, 0.0)
            max_speed = SCROLL_MAX * self.scroll_speed
            speed = math.copysign(min(extra * SCROLL_GAIN * self.scroll_speed, max_speed), offset)
            if self.invert_scroll:
                speed = -speed

            self.carry += speed * dt
            if abs(self.carry) >= SCROLL_EMIT_MIN:
                delta = int(self.carry)
                result.wheel = delta
                self.carry -= delta

            result.anchor = self.anchor
            result.scroll_norm = speed / max_speed if max_speed > 0 else 0.0

        return result
