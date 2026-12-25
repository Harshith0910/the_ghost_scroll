"""Offline unit tests for GestureEngine. Run with: python test_gestures.py"""
from gestures import GestureEngine


def hand(index=True, middle=False, ring=False, pinky=False, pinch=False,
         dy=0.0, pinch_gap=0.02, curl_pinch=False):
    """Build a synthetic 21-point hand in normalized (0..1) frame coordinates."""
    p = [(0.5, 0.8)] * 21
    p[9] = (0.5, 0.6)  # wrist->middle_mcp palm length = 0.20
    for up, (tip, pip), x in zip(
        (index, middle, ring, pinky),
        ((8, 6), (12, 10), (16, 14), (20, 18)),
        (0.45, 0.50, 0.55, 0.60),
    ):
        p[pip] = (x, 0.55)
        p[tip] = (x, 0.35 if up else 0.65)
    p[4] = (0.30, 0.60)
    if pinch:
        if curl_pinch:
            p[8] = (0.44, 0.57)
            p[4] = (0.44, 0.57 + pinch_gap)
        else:
            p[8] = (0.42, 0.50)
            p[4] = (0.42, 0.50 + pinch_gap)
    return [(x, y + dy) for x, y in p]


def run(engine, pose, start, frames=10, fps=30.0):
    return [engine.update(pose, start + i / fps) for i in range(frames)]


# 1. Hover moves pointer, pinch fires exactly once while held
e = GestureEngine()
out = run(e, hand(), 0.0)
assert out[-1].mode == "HOVER" and out[-1].pointer is not None
out = run(e, hand(pinch=True), 0.34, frames=10)
assert sum(r.click for r in out) == 1, "one pinch must click exactly once"

# 2. Slow deliberate pinch (held inside PINCH_FREEZE for ~0.83s) still clicks
e = GestureEngine()
run(e, hand(), 0.0, frames=6)
freeze_pose = hand(pinch=True, pinch_gap=0.085)  # ~0.425 palm -> inside freeze zone
out_freeze = run(e, freeze_pose, 0.20, frames=25)
assert not any(r.click for r in out_freeze), "freeze zone must not click yet"
assert all(r.pointer is None for r in out_freeze), "cursor should stay frozen while closing pinch"
assert all(r.pinch_frozen for r in out_freeze), "pinch_frozen should stay True so HUD turns purple"
out_click = run(e, hand(pinch=True, pinch_gap=0.02), 1.05, frames=6)
assert sum(r.click for r in out_click) == 1, "slow pinch after freeze should still click"

# 3. Real O-shape curled pinch must NOT be swallowed as a fist/PAUSED
e = GestureEngine()
run(e, hand(), 0.0, frames=6)
out = run(e, hand(index=False, pinch=True, curl_pinch=True, pinch_gap=0.02), 0.20, frames=6)
assert out[-1].mode == "CLICK" and sum(r.click for r in out) == 1, "curled O-pinch must click, not pause"

# 4. Entering frame already pinched must NOT fire a stray click
e = GestureEngine()
assert not any(r.click for r in run(e, hand(pinch=True), 0.0, frames=15)), "no stray click without pointing first"

# 5. Tight fist pauses and blocks everything
e = GestureEngine()
fist = hand(index=False)
fist[4] = fist[8]
out = run(e, fist, 0.0, frames=10)
assert out[-1].mode == "PAUSED"
assert not any(r.click or r.pointer or r.wheel for r in out)

# 6. Post-click cooldown prevents flicker double-clicks, then allows a new click
e = GestureEngine()
run(e, hand(), 0.0, frames=6)
assert sum(r.click for r in run(e, hand(pinch=True), 0.20, frames=4)) == 1
run(e, hand(), 0.34, frames=1)  # release -> cooldown until 0.49
out_fast = run(e, hand(pinch=True), 0.38, frames=2)
assert not any(r.click for r in out_fast), "flicker within cooldown must not double-click"
run(e, hand(), 0.55, frames=3)
assert sum(r.click for r in run(e, hand(pinch=True), 0.68, frames=4)) == 1, "new pinch after cooldown must click"

# 7. Scroll up when raising hand, down when lowering hand
for dy, sign in ((-0.15, 1), (0.15, -1)):
    e = GestureEngine()
    run(e, hand(middle=True), 0.0, frames=6)
    out = run(e, hand(middle=True, dy=dy), 0.20, frames=30)
    total = sum(r.wheel for r in out)
    assert total * sign > 0, f"expected scroll sign {sign}, got {total}"
    assert out[-1].anchor is not None

# 8. Inverted scroll flips sign
e = GestureEngine(invert_scroll=True)
run(e, hand(middle=True), 0.0, frames=6)
assert sum(r.wheel for r in run(e, hand(middle=True, dy=-0.15), 0.20, frames=30)) < 0

# 9. Still hand & tiny deadzone motion do not scroll
e = GestureEngine()
run(e, hand(middle=True), 0.0, frames=6)
assert not any(r.wheel for r in run(e, hand(middle=True), 0.20, frames=20)), "still hand must not scroll"
assert not any(r.wheel for r in run(e, hand(middle=True, dy=0.015), 0.90, frames=20)), "deadzone must ignore jitter"

# 10. No accidental click during SCROLL mode
e = GestureEngine()
run(e, hand(), 0.0, frames=5)
run(e, hand(middle=True), 0.18, frames=6)
assert not any(r.click for r in run(e, hand(middle=True, pinch=True), 0.40, frames=5))

# 11. Recenter clears anchor cleanly
e = GestureEngine()
run(e, hand(middle=True), 0.0, frames=6)
e.update(hand(middle=True, dy=-0.10), 0.25)
assert e.anchor is not None
e.recenter()
assert e.anchor is None

# 12. Open palm -> IDLE, None -> NO HAND (and resets hover arm)
e = GestureEngine()
run(e, hand(), 0.0, frames=6)
assert e.update(None, 0.25).mode == "NO HAND"
assert not any(r.click for r in run(e, hand(pinch=True), 0.30, frames=10)), "hand loss must disarm click"
assert run(GestureEngine(), hand(True, True, True, True), 0.0)[-1].mode == "IDLE"

# 13. Time-based debounce gives fast consistent switching at both 30 FPS and 60 FPS
e30 = GestureEngine()
o30 = run(e30, hand(), 0.0, frames=4, fps=30.0)
assert o30[1].mode == "HOVER", "30fps should lock HOVER within 2 frames (~33ms)"

e60 = GestureEngine()
o60 = run(e60, hand(), 0.0, frames=5, fps=60.0)
assert o60[1].mode != "HOVER" and o60[2].mode == "HOVER", "60fps should hold ~33ms (3 frames) before switching"

# 14. Smooth scroll emits fine ticks at 60 FPS instead of stair-stepping
e_s = GestureEngine()
run(e_s, hand(middle=True), 0.0, frames=5, fps=60.0)
s_out = run(e_s, hand(middle=True, dy=-0.09), 0.10, frames=20, fps=60.0)
nonzero = sum(1 for r in s_out if r.wheel != 0)
assert nonzero >= 10, f"expected smooth frequent scroll ticks at 60fps, got {nonzero}/20"

print("All 14 gesture test suites passed!")
