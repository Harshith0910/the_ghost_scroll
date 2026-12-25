# Ghost Scroll

Control your cursor, left-click, and scroll hands-free using your webcam and a minimal anime-inspired HUD. Runs 100% locally with Python, OpenCV, MediaPipe Hand Landmarker, and native Win32 mouse input (PyAutoGUI fallback on macOS/Linux) — no cloud uploads, no browser extensions.

## Features

- **Minimal 3-finger HUD:** Tracks only the fingers that matter — **Index (Blue)**, **Thumb (Red)**, and **Middle (Yellow)** — fusing thumb and index smoothly into **Purple** with a ripple burst on pinch-click.
- **High-FPS, low-latency pipeline:** Dedicated `ThreadedCamera` reader (MJPG @ 60 FPS auto-request, zero buffer lag), precomputed `uint8` vignette, ROI-only glow bloom, `OneEuro` pointer smoothing, and time-based `30ms` debounce for consistent feel across 30–60 FPS webcams.
- **Native Windows input:** Uses Win32 `user32` (`SetCursorPos` / `mouse_event`) with a screen-corner safety failsafe and `winmm.timeBeginPeriod(1)` pacing (PyAutoGUI fallback via `--legacy-mouse` or non-Windows OS).
- **Adjustable, readable overlay:** Auto-sized camera window (~48% of screen width, clamped 720–1040 px), `86%` default brightness, and a crisp `1px` active tracking box.

## Gestures

| Gesture | Mode | Action |
| --- | --- | --- |
| Index finger up (Blue) | `HOVER` | Move cursor inside the active box |
| Pinch thumb (Red) + index (Blue) → Purple | `CLICK` | Left-click once (cursor freezes as fingers close) |
| Index (Blue) + middle (Yellow) up, move up/down | `SCROLL` | Smooth continuous scroll (farther = faster) |
| Closed fist | `PAUSED` | Pause all mouse control |
| Open palm | `IDLE` | Hand detected, pointer resting |

## Requirements

- **Python 3.9–3.12** (`3.12` recommended — required for MediaPipe `0.10.x` wheels)
- Any working webcam
- Windows for native Win32 input (macOS/Linux supported via PyAutoGUI)

## Setup & Run (Windows)

### Option A: One-click batch scripts
1. Double-click `setup.bat` to create `.venv`, install packages, and run unit tests.
2. Double-click `run_practice.bat` to test gestures without moving your mouse.
3. Double-click `run.bat` to launch live mouse control.

### Option B: Terminal (VS Code / PowerShell)
```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python test_gestures.py
.venv\Scripts\python main.py --practice
.venv\Scripts\python main.py
```

The first launch downloads Google's `hand_landmarker.task` model automatically into the project folder.

## Keyboard Shortcuts

Click the camera HUD window first:

| Key | Action |
| --- | --- |
| `Q` or `Esc` | Quit cleanly |
| `P` or `Space` | Toggle manual pause |
| `M` | Toggle Practice Mode (HUD only vs live mouse) |
| `W` | Cycle HUD window size (Compact / Large / XL) |
| `B` | Cycle brightness (`65%` / `86%` / `100%`) |
| `I` | Invert scroll direction (standard vs natural) |
| `R` | Recenter scroll anchor |
| `+` / `-` | Adjust scroll speed (`0.25x` – `3.0x`) |

## CLI Options

```text
--camera 1           Use an alternate webcam index (default: 0)
--practice           HUD only; leave mouse untouched
--width 640          Capture width (default: 640)
--height 480         Capture height (default: 480)
--target-fps 60      Requested webcam FPS (default: 60)
--camera-codec mjpg  Codec mode: auto | mjpg | default (default: auto)
--detect-width 480   Downscale detection copy for extra FPS (default: 0 = auto ≤640)
--window-width 960   Custom starting HUD window width (default: 0 = auto)
--brightness 1.0     Camera brightness, 0.35–1.0 (default: 0.86)
--invert-scroll      Start with inverted/natural scroll direction
--scroll-speed 1.5   Initial scroll speed multiplier, 0.25–3.0 (default: 1.0)
--legacy-mouse       Use PyAutoGUI instead of Win32 mouse input
--no-topmost         Allow other windows to sit above the HUD
```

## Project Structure

```text
ghost-scroll/
├── main.py            # Entry point, ThreadedCamera, Win32/PyAutoGUI mouse, CLI loop
├── gestures.py        # Pure MediaPipe landmark classifier, debounce, OneEuro filter
├── hud.py             # Minimal 3-finger anime overlay, vignette, pinch ripple
├── test_gestures.py   # Offline unit test suite (14 tests)
├── setup.bat          # Windows venv + dependency + test setup script
├── run_practice.bat   # Launch HUD without moving the mouse
├── run.bat            # Launch live gesture mouse control
├── requirements.txt   # Python dependencies
├── .gitignore
└── README.md
```

## Troubleshooting FPS

Check the `fps | ms` readout in the top-right corner of the HUD:
- **Low `ms` (~8–15ms), stuck at 20–30 `fps`:** Webcam auto-exposure drops frame rate in dim lighting (or the camera caps at 30 FPS). Add more desk/room lighting.
- **High `ms` (>20ms):** Run `main.py --detect-width 480` to shrink MediaPipe's detection copy.
- **Stuck / emergency stop:** Slam your physical mouse into any screen corner to trigger the failsafe.