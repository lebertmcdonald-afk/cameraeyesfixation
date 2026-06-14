# cameraeyesfixation — live gaze redirection for Loom

Makes you appear to look into the lens even while your eyes are on your
notes/screen. Tracks your irises locally (MediaPipe) and warps each iris
toward the center of the eye, then feeds the corrected video to Loom through
a virtual camera. **Everything runs on your Mac — no cloud, no upload.**

```
Webcam → Python (iris tracking + warp) → OBS Virtual Camera → Loom
```

## 1. One-time setup

Dependencies are already installed in `.venv` (Python 3.12). If you ever need
to recreate it:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The face-tracking model `face_landmarker.task` (3.6 MB) is already in this
folder. If it's ever missing, the script prints the one-line `curl` command to
re-download it.

You also need **OBS** for the virtual camera that Loom reads from:

```bash
brew install --cask obs
```

Open OBS once, then click **Start Virtual Camera** (bottom-right). You can
minimize OBS after that — you don't need its UI again.

macOS will ask for **Camera permission** the first time the script runs.
Allow it.

## 2. See it working (no OBS needed)

```bash
.venv/bin/python gaze_fix.py --preview
```

A window opens with your corrected feed. Look away from the camera (at your
notes) and your eyes should still read as "on the lens."

Keys:
| key     | action                                  |
|---------|-----------------------------------------|
| `space` | toggle the effect on/off                |
| `[` `]` | decrease / increase strength            |
| `s`     | side-by-side (original \| corrected)    |
| `d`     | debug overlay (iris + target markers)   |
| `q`/esc | quit                                    |

Tune `--strength` to taste (0 = off, 1 = iris fully centered):

```bash
.venv/bin/python gaze_fix.py --preview --strength 0.7
```

## 3. Use it with Loom

1. In OBS, click **Start Virtual Camera**.
2. Run:
   ```bash
   .venv/bin/python gaze_fix.py --virtual --strength 0.7
   ```
3. In Loom, open camera settings and select **OBS Virtual Camera**.
4. Record. Your eyes are corrected live.

Press `Ctrl+C` in the terminal to stop.

## Options

```
--camera N     webcam index (default 0)
--width/-height resolution (default 1280x720)
--strength F   0..1 redirection amount (default 0.8)
--smooth F     jitter smoothing, higher = snappier (default 0.4)
```

## Known limits (prototype)

- Works best for small-to-moderate gaze offsets (reading notes beside/below
  the camera). Extreme angles or looking fully sideways can warp unnaturally.
- This is the lightweight geometric method (real-time, pure Python). A future
  upgrade is a learned warp-field model for more convincing large redirections.
- Glasses with strong glare can confuse iris tracking.
