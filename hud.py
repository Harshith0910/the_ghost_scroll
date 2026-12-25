"""Minimal anime-inspired camera HUD overlay optimized for high FPS."""
import cv2
import numpy as np

from gestures import PINCH_FREEZE, SCROLL_DEADZONE

# BGR colors — crisp anime palette: Blue (index), Red (thumb), Yellow (middle), Purple (click)
INDEX_BLUE = (255, 138, 35)      # #238AFF
THUMB_RED = (55, 55, 255)        # #FF3737
MIDDLE_YELLOW = (35, 232, 255)   # #FFE823
CLICK_PURPLE = (255, 68, 200)    # #C844FF (Red + Blue -> Purple on pinch/click)
PAUSE_SLATE = (145, 145, 165)
PAUSE_LABEL = (95, 95, 255)
WHITE = (255, 255, 255)
MUTED = (220, 226, 235)
SHADOW = (10, 10, 14)

# Only trace the 3 significant fingers (no palm web, ring, or pinky clutter)
THUMB_SEGMENTS = ((1, 2), (2, 3), (3, 4))
THUMB_JOINTS = (1, 2, 3, 4)
INDEX_SEGMENTS = ((5, 6), (6, 7), (7, 8))
INDEX_JOINTS = (5, 6, 7, 8)
MIDDLE_SEGMENTS = ((9, 10), (10, 11), (11, 12))
MIDDLE_JOINTS = (9, 10, 11, 12)
ACTIVE_IDS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)

PINCH_BLEND_START = 0.62  # thumb/index smoothly fuse into purple as fingers close

HINTS = {
    "NO HAND": "show hand to begin",
    "IDLE": "index: point | 2 fingers: scroll",
    "HOVER": "pinch thumb + index to click",
    "CLICK": "release pinch to reset",
    "SCROLL": "move up/down | R recenter",
    "PAUSED": "open hand to resume",
}

_VIG_CACHE = {}


def _lerp_color(c1, c2, t):
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def _scale_color(c, s):
    return (int(c[0] * s), int(c[1] * s), int(c[2] * s))


def _get_vignette_u8(h, w, brightness):
    """Precomputed uint8 edge-only vignette mask for fast SIMD cv2.multiply (~0.4ms)."""
    key = (h, w, round(brightness, 2))
    cached = _VIG_CACHE.get(key)
    if cached is not None:
        return cached
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h * 0.5, w * 0.5
    dist2 = ((xx - cx) / max(cx, 1.0)) ** 2 + ((yy - cy) / max(cy, 1.0)) ** 2
    center = min(max(brightness, 0.30), 1.0)
    edge = max(center - 0.16, 0.25)
    vig = np.clip(center - (center - edge) * 0.55 * dist2, edge, center)
    mask_u8 = np.repeat((vig * 255.0).astype(np.uint8)[:, :, None], 3, axis=2)
    if len(_VIG_CACHE) > 8:
        _VIG_CACHE.clear()
    _VIG_CACHE[key] = mask_u8
    return mask_u8


def _blend_rect_line(img, x1, y1, x2, y2, color, alpha):
    """Draw a crisp 1px alpha-blended rectangle directly onto img (no blur bleed)."""
    h, w = img.shape[:2]
    x1, x2 = max(0, min(x1, w - 1)), max(0, min(x2, w - 1))
    y1, y2 = max(0, min(y1, h - 1)), max(0, min(y2, h - 1))
    if x2 <= x1 or y2 <= y1:
        return
    inv = 1.0 - alpha
    col = np.array(color, dtype=np.float32) * alpha
    img[y1, x1:x2 + 1] = (img[y1, x1:x2 + 1] * inv + col).astype(np.uint8)
    img[y2, x1:x2 + 1] = (img[y2, x1:x2 + 1] * inv + col).astype(np.uint8)
    img[y1 + 1:y2, x1] = (img[y1 + 1:y2, x1] * inv + col).astype(np.uint8)
    img[y1 + 1:y2, x2] = (img[y1 + 1:y2, x2] * inv + col).astype(np.uint8)


def _put_text(img, text, org, font, scale, color, thickness=1):
    """Draw text with a crisp 1px shadow so labels stay legible over bright webcam feeds."""
    cv2.putText(img, text, (org[0] + 1, org[1] + 1), font, scale, SHADOW, thickness + 1, cv2.LINE_AA)
    cv2.putText(img, text, org, font, scale, color, thickness, cv2.LINE_AA)


def _mode_color(result):
    if result.mode == "PAUSED":
        return PAUSE_LABEL
    if result.mode == "CLICK" or result.pinch_frozen:
        return CLICK_PURPLE
    if result.mode == "SCROLL":
        return MIDDLE_YELLOW
    return INDEX_BLUE


def draw(frame, points, result, box, t, practice=False, click_time=-10.0,
         click_pos=None, fps=0.0, proc_ms=0.0, invert_scroll=False,
         manual_pause=False, scroll_speed=1.0, brightness=0.86):
    h, w = frame.shape[:2]

    # Fast native brightness/vignette pass (~0.4ms vs ~8.5ms float32 multiply)
    if brightness >= 0.99:
        view = frame.copy()
    else:
        mask_u8 = _get_vignette_u8(h, w, brightness)
        view = cv2.multiply(frame, mask_u8, scale=1.0 / 255.0)

    mode_col = _mode_color(result)

    # Razor-thin 1px inner active-box rectangle + crisp 1px corner L-ticks (no blur!)
    x1, y1, x2, y2 = int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)
    _blend_rect_line(view, x1, y1, x2, y2, mode_col, alpha=0.26)
    arm = max(14, min(w, h) // 28)
    for cx, cy, sx, sy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(view, (cx, cy), (cx + arm * sx, cy), mode_col, 1, cv2.LINE_AA)
        cv2.line(view, (cx, cy), (cx, cy + arm * sy), mode_col, 1, cv2.LINE_AA)

    if points:
        px = [(int(x * w), int(y * h)) for x, y in points]
        clicking = result.mode == "CLICK" or result.pinch_frozen
        show_reticle = result.mode not in ("SCROLL", "PAUSED")

        # Smooth anime color merge: Red (thumb) + Blue (index) -> Purple (pinch/click)
        if result.mode == "PAUSED":
            thumb_col = PAUSE_SLATE
            index_col = PAUSE_SLATE
            middle_col = PAUSE_SLATE
            blend = 0.0
        elif clicking:
            thumb_col = CLICK_PURPLE
            index_col = CLICK_PURPLE
            middle_col = _scale_color(MIDDLE_YELLOW, 0.72)
            blend = 1.0
        elif result.mode == "SCROLL":
            thumb_col = _scale_color(THUMB_RED, 0.55)
            index_col = INDEX_BLUE
            middle_col = MIDDLE_YELLOW
            blend = 0.0
        else:
            if result.mode == "HOVER" and result.pinch < PINCH_BLEND_START:
                blend = (PINCH_BLEND_START - result.pinch) / max(PINCH_BLEND_START - PINCH_FREEZE, 1e-3)
                blend = max(0.0, min(1.0, blend))
            else:
                blend = 0.0
            thumb_col = _lerp_color(THUMB_RED, CLICK_PURPLE, blend)
            index_col = _lerp_color(INDEX_BLUE, CLICK_PURPLE, blend)
            middle_col = MIDDLE_YELLOW

        thumb_tip = px[4]
        idx_tip = px[8]
        mid_tip = px[12]

        # Compute tight ROI around the 3 active fingers so bloom stays ~1ms instead of ~10ms
        xs = [px[i][0] for i in ACTIVE_IDS]
        ys = [px[i][1] for i in ACTIVE_IDS]
        click_age = t - click_time
        has_ripple = 0.0 <= click_age < 0.36
        if has_ripple and click_pos is not None:
            xs.append(int(click_pos[0] * w))
            ys.append(int(click_pos[1] * h))
        pad = 50
        bx1 = max(0, min(xs) - pad)
        by1 = max(0, min(ys) - pad)
        bx2 = min(w, max(xs) + pad)
        by2 = min(h, max(ys) + pad)

        if bx2 > bx1 and by2 > by1:
            glow_roi = np.zeros((by2 - by1, bx2 - bx1, 3), dtype=np.uint8)
            ox, oy = bx1, by1

            def _pt(p):
                return (p[0] - ox, p[1] - oy)

            # Subtle tight neon aura onto ROI only
            for segs, col, tip_i in (
                (THUMB_SEGMENTS, thumb_col, 4),
                (INDEX_SEGMENTS, index_col, 8),
                (MIDDLE_SEGMENTS, middle_col, 12),
            ):
                for a, b in segs:
                    cv2.line(glow_roi, _pt(px[a]), _pt(px[b]), col, 3, cv2.LINE_AA)
                cv2.circle(glow_roi, _pt(px[tip_i]), 5, col, -1, cv2.LINE_AA)

            # Purple spark tether between thumb & index when pinching
            if blend > 0.15 and result.mode != "PAUSED":
                tether_col = _lerp_color(CLICK_PURPLE, WHITE, 0.25 if clicking else 0.0)
                cv2.line(glow_roi, _pt(thumb_tip), _pt(idx_tip), tether_col, 2, cv2.LINE_AA)

            # Compact anime rotating reticle on index tip (or paired rings in SCROLL)
            if result.mode == "SCROLL":
                cv2.circle(glow_roi, _pt(idx_tip), 9, index_col, 2, cv2.LINE_AA)
                cv2.circle(glow_roi, _pt(mid_tip), 9, middle_col, 2, cv2.LINE_AA)
            elif show_reticle:
                radius = int(8 + 13 * min(max(result.pinch, 0.0), 1.0))
                spin = t * (220.0 if clicking else 140.0)
                for k in range(3):
                    cv2.ellipse(
                        glow_roi, _pt(idx_tip), (radius, radius), spin,
                        k * 120, k * 120 + 68, index_col, 1, cv2.LINE_AA,
                    )

            # Fast purple anime click ripple burst
            if has_ripple:
                p_norm = click_age / 0.36
                rp = idx_tip if click_pos is None else (int(click_pos[0] * w), int(click_pos[1] * h))
                rr = int(10 + p_norm * 38)
                fade = (1.0 - p_norm) ** 1.35
                cv2.circle(glow_roi, _pt(rp), rr, _scale_color(CLICK_PURPLE, fade), 2, cv2.LINE_AA)
                if rr > 14:
                    cv2.circle(glow_roi, _pt(rp), rr - 6, _scale_color(WHITE, fade * 0.85), 1, cv2.LINE_AA)

            bloom_roi = cv2.GaussianBlur(glow_roi, (0, 0), 2.4)
            target = view[by1:by2, bx1:bx2]
            cv2.add(target, bloom_roi, dst=target)

        # Razor-sharp anime core lines drawn directly on view (clean & crisp, never bloated)
        for segs, joints, col, tip_i in (
            (THUMB_SEGMENTS, THUMB_JOINTS, thumb_col, 4),
            (INDEX_SEGMENTS, INDEX_JOINTS, index_col, 8),
            (MIDDLE_SEGMENTS, MIDDLE_JOINTS, middle_col, 12),
        ):
            for a, b in segs:
                cv2.line(view, px[a], px[b], col, 2, cv2.LINE_AA)
            for j in joints:
                cv2.circle(view, px[j], 2, col, -1, cv2.LINE_AA)
            cv2.circle(view, px[tip_i], 4, col, -1, cv2.LINE_AA)
            cv2.circle(view, px[tip_i], 2, WHITE, -1, cv2.LINE_AA)

        if blend > 0.15 and result.mode != "PAUSED":
            cv2.line(view, thumb_tip, idx_tip, CLICK_PURPLE, 1, cv2.LINE_AA)
            if clicking:
                mx = (thumb_tip[0] + idx_tip[0]) // 2
                my = (thumb_tip[1] + idx_tip[1]) // 2
                cv2.circle(view, (mx, my), 3, WHITE, -1, cv2.LINE_AA)

        if result.mode == "SCROLL" and result.anchor is not None:
            # Subtle hairline neutral line + whisper-light deadzone band
            line_y = int(result.anchor * h)
            dz_px = int(SCROLL_DEADZONE * h)
            by_top = max(line_y - dz_px, 0)
            by_bot = min(line_y + dz_px, h - 1)
            if by_bot > by_top and x2 > x1 + 2:
                band = view[by_top:by_bot, x1 + 1:x2]
                band[:] = (band * 0.88 + np.array(MIDDLE_YELLOW, dtype=np.float32) * 0.12).astype(np.uint8)
            cv2.line(view, (x1, line_y), (x2, line_y), MIDDLE_YELLOW, 1, cv2.LINE_AA)

            # Minimal paired finger rings + tether line to neutral anchor
            mid_x = (idx_tip[0] + mid_tip[0]) // 2
            mid_y = (idx_tip[1] + mid_tip[1]) // 2
            cv2.circle(view, idx_tip, 9, index_col, 1, cv2.LINE_AA)
            cv2.circle(view, mid_tip, 9, middle_col, 1, cv2.LINE_AA)
            cv2.line(view, idx_tip, mid_tip, WHITE, 1, cv2.LINE_AA)
            cv2.line(view, (mid_x, mid_y), (mid_x, line_y), MIDDLE_YELLOW, 1, cv2.LINE_AA)
            cv2.circle(view, (mid_x, line_y), 3, WHITE, -1, cv2.LINE_AA)

            # Sleek thin scroll speed bar along right edge
            gx = w - 18
            gh_half = int(h * 0.20)
            gy_mid = h // 2
            cv2.line(view, (gx, gy_mid - gh_half), (gx, gy_mid + gh_half), _scale_color(MIDDLE_YELLOW, 0.35), 1, cv2.LINE_AA)
            cv2.line(view, (gx - 5, gy_mid), (gx + 5, gy_mid), WHITE, 1, cv2.LINE_AA)
            sn = result.scroll_norm
            if abs(sn) > 0.02:
                bar_end = int(gy_mid - sn * gh_half)
                cv2.line(view, (gx, gy_mid), (gx, bar_end), MIDDLE_YELLOW, 3, cv2.LINE_AA)
                step = -1 if sn > 0 else 1
                speed_rate = 70.0 + 140.0 * abs(sn)
                span = 84.0
                for k in range(3):
                    phase = ((t * speed_rate + k * (span / 3.0)) % span) - span * 0.5
                    fade = 1.0 - abs(phase) / (span * 0.5)
                    cy = int(gy_mid + step * phase)
                    chev_col = _scale_color(MIDDLE_YELLOW, 0.3 + 0.7 * fade)
                    pts = np.array(
                        [(w - 46, cy - 6 * step), (w - 37, cy), (w - 28, cy - 6 * step)],
                        dtype=np.int32,
                    )
                    cv2.polylines(view, [pts], False, chev_col, 1, cv2.LINE_AA)
        elif show_reticle:
            # Crisp thin rotating reticle core on index fingertip
            radius = int(8 + 13 * min(max(result.pinch, 0.0), 1.0))
            spin = t * (220.0 if clicking else 140.0)
            for k in range(3):
                cv2.ellipse(
                    view, idx_tip, (radius, radius), spin,
                    k * 120, k * 120 + 68, index_col, 1, cv2.LINE_AA,
                )

        if has_ripple:
            p_norm = click_age / 0.36
            rp = idx_tip if click_pos is None else (int(click_pos[0] * w), int(click_pos[1] * h))
            rr = int(10 + p_norm * 38)
            fade = (1.0 - p_norm) ** 1.35
            cv2.circle(view, rp, rr, _scale_color(CLICK_PURPLE, fade), 1, cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_SIMPLEX

    # Top-left status dot + mode readout
    cv2.circle(view, (18, 24), 5, SHADOW, -1, cv2.LINE_AA)
    cv2.circle(view, (18, 24), 4, mode_col, -1, cv2.LINE_AA)
    _put_text(view, result.mode, (30, 31), font, 0.72, mode_col, 2)

    # Top-right compact badges + FPS | processing latency readout
    badges = []
    if practice:
        badges.append(("PRACTICE", MIDDLE_YELLOW))
    if invert_scroll:
        badges.append(("INV", INDEX_BLUE))
    if abs(scroll_speed - 1.0) > 0.05:
        badges.append((f"{scroll_speed:.1f}x", INDEX_BLUE))
    bx = w - 12
    for label, bcol in badges:
        (tw, _), _ = cv2.getTextSize(label, font, 0.50, 2)
        bx -= tw
        _put_text(view, label, (bx, 28), font, 0.50, bcol, 2)
        bx -= 12

    if fps > 0:
        stat_txt = f"{fps:.0f} fps | {proc_ms:.0f}ms" if proc_ms > 0 else f"{fps:.0f} fps"
        (tw, _), _ = cv2.getTextSize(stat_txt, font, 0.44, 1)
        _put_text(view, stat_txt, (w - tw - 12, 48), font, 0.44, MUTED, 1)

    # Bottom bar with subtle compact legend
    if manual_pause:
        hint = "paused - P or Space to resume"
    elif result.pinch_frozen and result.mode == "HOVER":
        hint = "locked - close pinch (purple) to click"
    else:
        hint = HINTS.get(result.mode, "")
    _put_text(view, hint, (12, h - 12), font, 0.47, WHITE, 1)
    keys_txt = "W size | B bright | Q quit"
    (tw, _), _ = cv2.getTextSize(keys_txt, font, 0.42, 1)
    _put_text(view, keys_txt, (w - tw - 12, h - 12), font, 0.42, MUTED, 1)

    return view
