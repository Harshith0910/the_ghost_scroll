"""Ghost Scroll: low-latency webcam hand gesture mouse & scroller with anime HUD."""
import argparse
import ctypes
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

import hud
from gestures import GestureEngine, Result

MODEL = Path(__file__).with_name("hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
MIN_MODEL_BYTES = 1_000_000  # Sanity check (~7.5 MB expected for float16 task file)
BOX = (0.12, 0.12, 0.88, 0.82)  # 76% wide × 70% tall : Active camera region mapped to the full screen
TITLE = "Ghost Scroll"
BRIGHTNESS_STEPS = (0.65, 0.86, 1.00)


class _FailSafeStop(Exception):
    pass


class WinMouse:
    """Direct Win32 mouse calls (microsecond latency, zero PyAutoGUI wrapper overhead)."""

    MOUSEEVENTF_LEFTDOWN = 0x0002
    MOUSEEVENTF_LEFTUP = 0x0004
    MOUSEEVENTF_WHEEL = 0x0800

    class _POINT(ctypes.Structure):
        _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

    def __init__(self):
        from ctypes import wintypes

        self.user32 = ctypes.windll.user32
        self.user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
        self.user32.SetCursorPos.restype = wintypes.BOOL
        self.user32.GetCursorPos.argtypes = [ctypes.POINTER(self._POINT)]
        self.user32.GetCursorPos.restype = wintypes.BOOL
        self.user32.GetSystemMetrics.argtypes = [ctypes.c_int]
        self.user32.GetSystemMetrics.restype = ctypes.c_int
        self.user32.mouse_event.argtypes = [
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.LONG,
            ctypes.c_size_t,
        ]
        self.user32.mouse_event.restype = None

        self.width = int(self.user32.GetSystemMetrics(0))
        self.height = int(self.user32.GetSystemMetrics(1))
        self._pt = self._POINT()

    def _check_failsafe(self):
        if self.user32.GetCursorPos(ctypes.byref(self._pt)):
            x, y = self._pt.x, self._pt.y
            at_x = x <= 2 or x >= self.width - 3
            at_y = y <= 2 or y >= self.height - 3
            if at_x and at_y:
                raise _FailSafeStop()

    def move_to(self, x, y):
        self._check_failsafe()
        self.user32.SetCursorPos(int(x), int(y))

    def click(self):
        self._check_failsafe()
        self.user32.mouse_event(self.MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
        self.user32.mouse_event(self.MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)

    def scroll(self, raw_wheel):
        self._check_failsafe()
        self.user32.mouse_event(self.MOUSEEVENTF_WHEEL, 0, 0, int(raw_wheel), 0)


class PyAutoMouse:
    """Cross-platform fallback using PyAutoGUI (macOS/Linux or --legacy-mouse)."""

    def __init__(self):
        import pyautogui

        self.pag = pyautogui
        self.pag.PAUSE = 0
        self.is_win = sys.platform == "win32"
        self.width, self.height = self.pag.size()
        self._wheel_carry = 0.0

    def reset_scroll(self):
        self._wheel_carry = 0.0

    def move_to(self, x, y):
        try:
            self.pag.moveTo(int(x), int(y), _pause=False)
        except self.pag.FailSafeException:
            raise _FailSafeStop()

    def click(self):
        try:
            self.pag.click(_pause=False)
        except self.pag.FailSafeException:
            raise _FailSafeStop()

    def scroll(self, raw_wheel):
        try:
            if self.is_win:
                self.pag.scroll(int(raw_wheel), _pause=False)
            else:
                self._wheel_carry += raw_wheel / 120.0
                notches = int(self._wheel_carry)
                if notches:
                    self.pag.scroll(notches, _pause=False)
                    self._wheel_carry -= notches
        except self.pag.FailSafeException:
            raise _FailSafeStop()


class ThreadedCamera:
    """Continuously grabs the latest webcam frame in a daemon thread to kill buffer lag."""

    def __init__(self, index, width, height, target_fps=60, codec="auto"):
        self.cam, self.codec_label = self._open(index, width, height, target_fps, codec)
        self.width = int(self.cam.get(cv2.CAP_PROP_FRAME_WIDTH)) or width
        self.height = int(self.cam.get(cv2.CAP_PROP_FRAME_HEIGHT)) or height
        self.reported_fps = float(self.cam.get(cv2.CAP_PROP_FPS) or 0.0)

        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self._stopped = False
        self._eof = False
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    @staticmethod
    def _configure(cam, width, height, target_fps, use_mjpg):
        if use_mjpg:
            cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if target_fps > 0:
            cam.set(cv2.CAP_PROP_FPS, target_fps)
        cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    @classmethod
    def _open(cls, index, width, height, target_fps, codec):
        if sys.platform == "win32":
            backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY)
        else:
            backends = (cv2.CAP_ANY,)

        if codec == "mjpg":
            codec_modes = (True,)
        elif codec == "default":
            codec_modes = (False,)
        else:
            codec_modes = (True, False)

        for use_mjpg in codec_modes:
            for backend in backends:
                cam = cv2.VideoCapture(index, backend)
                if cam.isOpened():
                    cls._configure(cam, width, height, target_fps, use_mjpg)
                    ok, frame = cam.read()
                    if ok and frame is not None and frame.size > 0:
                        return cam, ("MJPG" if use_mjpg else "default")
                cam.release()

        sys.exit(
            f"Could not open camera #{index}. Close apps using your webcam (Zoom, Teams, Camera app), "
            "check OS camera permissions, or try: python main.py --camera 1"
        )

    def _reader(self):
        fails = 0
        while not self._stopped:
            ok, frame = self.cam.read()
            if not ok or frame is None:
                fails += 1
                if fails >= 25:
                    with self._cond:
                        self._eof = True
                        self._cond.notify_all()
                    return
                time.sleep(0.01)
                continue
            fails = 0
            with self._cond:
                self._frame = frame
                self._seq += 1
                self._cond.notify_all()

    def read_latest(self, last_seq, timeout=0.05):
        """Wait for a strictly newer frame. Returns (seq, frame, eof)."""
        with self._cond:
            if self._seq == last_seq and not self._eof and not self._stopped:
                self._cond.wait(timeout=timeout)
            return self._seq, self._frame, self._eof

    def release(self):
        self._stopped = True
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=1.5)
        self.cam.release()


def get_model():
    if MODEL.exists() and MODEL.stat().st_size >= MIN_MODEL_BYTES:
        return
    if MODEL.exists():
        print("Existing hand model looks incomplete; re-downloading...")
        MODEL.unlink(missing_ok=True)

    print("Downloading MediaPipe hand landmark model (first run only, ~7.5 MB)...")
    part = MODEL.with_suffix(".part")
    req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "WaveToScroll/2.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp, part.open("wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            read = 0
            last_pct = -1
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                out.write(chunk)
                read += len(chunk)
                if total > 0:
                    pct = int(read * 100 / total)
                    if pct >= last_pct + 20:
                        print(f"  {pct}% ({read / 1_000_000:.1f} / {total / 1_000_000:.1f} MB)")
                        last_pct = pct
        if part.stat().st_size < MIN_MODEL_BYTES:
            raise OSError(f"Downloaded file too small ({part.stat().st_size} bytes).")
        part.replace(MODEL)
        print("Model ready.")
    except (OSError, urllib.error.URLError) as error:
        part.unlink(missing_ok=True)
        sys.exit(
            f"Download failed: {error}\n"
            f"Open this link in your browser and save the file as {MODEL}:\n{MODEL_URL}"
        )


def to_screen(pointer, width, height):
    fx = (pointer[0] - BOX[0]) / (BOX[2] - BOX[0])
    fy = (pointer[1] - BOX[1]) / (BOX[3] - BOX[1])
    # Clamp 5px inside screen edges so corner failsafe never triggers accidentally
    sx = int(min(max(fx, 0.0), 1.0) * (width - 11)) + 5
    sy = int(min(max(fy, 0.0), 1.0) * (height - 11)) + 5
    return sx, sy


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Camera index (try 1 if 0 fails)")
    parser.add_argument("--practice", action="store_true", help="HUD only; do not control mouse")
    parser.add_argument("--invert-scroll", action="store_true", help="Flip scroll direction (natural style)")
    parser.add_argument("--scroll-speed", type=float, default=1.0, help="Scroll speed multiplier (0.25 - 3.0)")
    parser.add_argument("--width", type=int, default=640, help="Camera capture width")
    parser.add_argument("--height", type=int, default=480, help="Camera capture height")
    parser.add_argument("--target-fps", type=int, default=60, help="Requested camera FPS (30 or 60)")
    parser.add_argument("--camera-codec", choices=("auto", "mjpg", "default"), default="auto",
                        help="Prefer MJPG to unlock 60 FPS on USB/laptop webcams")
    parser.add_argument("--detect-width", type=int, default=0,
                        help="Downscale detection copy to this width (e.g. 480 for extra FPS; 0=auto<=640)")
    parser.add_argument("--window-width", type=int, default=0,
                        help="Initial HUD window width in pixels (0=auto ~48%% of screen)")
    parser.add_argument("--brightness", type=float, default=0.86,
                        help="Camera feed brightness (0.35 - 1.0; default 0.86)")
    parser.add_argument("--legacy-mouse", action="store_true", help="Use PyAutoGUI instead of Win32 mouse")
    parser.add_argument("--no-topmost", action="store_true", help="Allow other windows on top of overlay")
    return parser.parse_args()


def resize_hud(screen_w, cam_w, cam_h, win_w):
    win_h = max(240, int(win_w * cam_h / max(cam_w, 1)))
    cv2.resizeWindow(TITLE, win_w, win_h)
    cv2.moveWindow(TITLE, max(screen_w - win_w - 24, 0), 28)
    return win_w, win_h


def print_banner(args, mouse, camera, win_w, win_h):
    fps_note = f"{camera.reported_fps:.0f}" if camera.reported_fps > 0 else "driver auto"
    mouse_kind = "Win32 direct" if isinstance(mouse, WinMouse) else "PyAutoGUI"
    print("\n=== Ghost Scroll (v2 Low-Latency) ===")
    print(f"Screen:   {mouse.width}x{mouse.height} | HUD window: {win_w}x{win_h}")
    print(f"Camera:   #{args.camera} ({camera.width}x{camera.height}, {camera.codec_label}, driver {fps_note} fps)")
    print(f"Mouse:    {mouse_kind} | Practice: {'ON' if args.practice else 'OFF'}")
    print("Fingers:  Blue=Index | Red=Thumb | Yellow=Middle | Purple=Click")
    print("Keys (focus the camera window):")
    print("  Q / Esc   Quit")
    print("  P / Space Toggle manual Pause")
    print("  M         Toggle Practice Mode")
    print("  W         Cycle HUD size (Compact / Large / XL)")
    print("  B         Cycle brightness (0.65 / 0.86 / 1.00)")
    print("  I         Invert scroll direction")
    print("  R         Recenter scroll anchor")
    print("  + / -     Adjust scroll speed")
    print("Emergency stop: slam your real mouse into a screen corner (or Ctrl+C here).\n")


def main():
    args = parse_args()
    get_model()

    is_win = sys.platform == "win32"
    high_res_timer = False
    if is_win:
        try:
            ctypes.windll.winmm.timeBeginPeriod(1)
            high_res_timer = True
        except Exception:
            pass

    if is_win and not args.legacy_mouse:
        mouse = WinMouse()
    else:
        mouse = PyAutoMouse()

    camera = ThreadedCamera(
        args.camera, args.width, args.height,
        target_fps=args.target_fps, codec=args.camera_codec,
    )

    try:
        model_bytes = MODEL.read_bytes()
        options = vision.HandLandmarkerOptions(
            # Pass bytes instead of path so spaces or Unicode folder names on Windows never break loading
            base_options=BaseOptions(model_asset_buffer=model_bytes),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.60,
            min_hand_presence_confidence=0.55,
            min_tracking_confidence=0.50,
        )
        tracker = vision.HandLandmarker.create_from_options(options)
    except Exception as error:
        camera.release()
        if high_res_timer:
            ctypes.windll.winmm.timeEndPeriod(1)
        sys.exit(
            f"Failed to load hand landmark model: {error}\n"
            f"Delete {MODEL} and re-run to download a fresh copy."
        )

    engine = GestureEngine(invert_scroll=args.invert_scroll, scroll_speed=args.scroll_speed)
    practice = args.practice
    manual_pause = False
    brightness = max(0.35, min(1.0, args.brightness))
    bright_idx = min(range(len(BRIGHTNESS_STEPS)), key=lambda i: abs(BRIGHTNESS_STEPS[i] - brightness))

    auto_w = int(min(max(mouse.width * 0.48, 720), 1040))
    size_presets = (
        520,
        auto_w,
        min(int(mouse.width * 0.64), 1240),
    )
    init_w = args.window_width if args.window_width >= 320 else auto_w
    size_idx = 1 if args.window_width <= 0 else min(
        range(len(size_presets)), key=lambda i: abs(size_presets[i] - init_w)
    )

    detect_w = args.detect_width if args.detect_width > 0 else (640 if camera.width > 640 else 0)

    cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
    win_w, win_h = resize_hud(mouse.width, camera.width, camera.height, init_w)
    topmost_applied = False

    start = time.monotonic()
    last_ms = -1
    last_frame_t = start
    last_seq = 0
    fps = 0.0
    proc_ms = 0.0
    click_time = -10.0
    click_pos = None
    last_mouse_pos = None

    print_banner(args, mouse, camera, win_w, win_h)

    try:
        with tracker:
            while True:
                seq, raw_frame, eof = camera.read_latest(last_seq, timeout=0.05)
                if eof:
                    print("Camera stopped sending frames.")
                    break
                if seq == last_seq or raw_frame is None:
                    # Still pump window events so UI stays responsive between frames
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q"), ord("Q")):
                        break
                    continue
                last_seq = seq

                t_proc0 = time.perf_counter()
                frame = cv2.flip(raw_frame, 1)  # mirror horizontally so left feels like left
                now_abs = time.monotonic()
                t = now_abs - start
                dt = max(now_abs - last_frame_t, 1e-4)
                last_frame_t = now_abs
                fps = (0.9 * fps + 0.1 * (1.0 / dt)) if fps > 0 else (1.0 / dt)

                # Downscale detection image only if requested or camera > 640px wide
                if detect_w and frame.shape[1] > detect_w:
                    det_h = max(1, int(frame.shape[0] * detect_w / frame.shape[1]))
                    det_src = cv2.resize(frame, (detect_w, det_h), interpolation=cv2.INTER_LINEAR)
                else:
                    det_src = frame

                rgb = np.ascontiguousarray(cv2.cvtColor(det_src, cv2.COLOR_BGR2RGB))
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                last_ms = max(int(t * 1000), last_ms + 1)
                found = tracker.detect_for_video(image, last_ms).hand_landmarks
                points = [(lm.x, lm.y) for lm in found[0]] if found else None

                if manual_pause:
                    result = Result(mode="PAUSED")
                else:
                    result = engine.update(points, t, frame.shape[1] / frame.shape[0])

                if result.click:
                    click_time = t
                    click_pos = points[8] if points else None

                if not practice and not manual_pause:
                    if result.pointer:
                        sx, sy = to_screen(result.pointer, mouse.width, mouse.height)
                        if (sx, sy) != last_mouse_pos:
                            mouse.move_to(sx, sy)
                            last_mouse_pos = (sx, sy)
                    if result.click:
                        mouse.click()
                    if result.wheel:
                        mouse.scroll(result.wheel)

                view = hud.draw(
                    frame,
                    points,
                    result,
                    BOX,
                    t,
                    practice=practice,
                    click_time=click_time,
                    click_pos=click_pos,
                    fps=fps,
                    proc_ms=proc_ms,
                    invert_scroll=engine.invert_scroll,
                    manual_pause=manual_pause,
                    scroll_speed=engine.scroll_speed,
                    brightness=brightness,
                )
                cv2.imshow(TITLE, view)

                elapsed_ms = (time.perf_counter() - t_proc0) * 1000.0
                proc_ms = (0.85 * proc_ms + 0.15 * elapsed_ms) if proc_ms > 0 else elapsed_ms

                # Apply TOPMOST once after HWND exists (avoids per-frame flicker on Windows)
                if not topmost_applied and not args.no_topmost:
                    try:
                        cv2.setWindowProperty(TITLE, cv2.WND_PROP_TOPMOST, 1)
                    except cv2.error:
                        pass
                    topmost_applied = True

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                if key in (ord("p"), ord("P"), ord(" ")):
                    manual_pause = not manual_pause
                    if not manual_pause:
                        engine.reset()
                    if hasattr(mouse, "reset_scroll"):
                        mouse.reset_scroll()
                    print("Manual pause:", "ON" if manual_pause else "OFF")
                elif key in (ord("m"), ord("M")):
                    practice = not practice
                    print("Practice mode:", "ON" if practice else "OFF")
                elif key in (ord("w"), ord("W")):
                    size_idx = (size_idx + 1) % len(size_presets)
                    nw, nh = resize_hud(mouse.width, camera.width, camera.height, size_presets[size_idx])
                    print(f"HUD window size: {nw}x{nh}")
                elif key in (ord("b"), ord("B")):
                    bright_idx = (bright_idx + 1) % len(BRIGHTNESS_STEPS)
                    brightness = BRIGHTNESS_STEPS[bright_idx]
                    print(f"Display brightness: {int(brightness * 100)}%")
                elif key in (ord("i"), ord("I")):
                    engine.invert_scroll = not engine.invert_scroll
                    print("Scroll direction:", "INVERTED" if engine.invert_scroll else "STANDARD")
                elif key in (ord("r"), ord("R")):
                    engine.recenter()
                    print("Scroll anchor recentered.")
                elif key in (ord("+"), ord("=")):
                    engine.scroll_speed = min(engine.scroll_speed + 0.25, 3.0)
                    print(f"Scroll speed: {engine.scroll_speed:.2f}x")
                elif key in (ord("-"), ord("_")):
                    engine.scroll_speed = max(engine.scroll_speed - 0.25, 0.25)
                    print(f"Scroll speed: {engine.scroll_speed:.2f}x")

                try:
                    if cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break

    except _FailSafeStop:
        print("Stopped: physical mouse hit a screen corner (safety failsafe).")
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        camera.release()
        cv2.destroyAllWindows()
        if high_res_timer:
            try:
                ctypes.windll.winmm.timeEndPeriod(1)
            except Exception:
                pass


if __name__ == "__main__":
    main()
