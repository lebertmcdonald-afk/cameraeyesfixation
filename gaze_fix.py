#!/usr/bin/env python3
"""
Live gaze redirection for webcam -> Loom.

Tracks the irises with MediaPipe Face Mesh and warps each iris toward the
center of its eye aperture, so you appear to look into the lens even while
your eyes are on notes/screen.

Two modes:
  --preview   Show a window with the corrected feed (and optional side-by-side).
              No OBS required -- use this to SEE it working first.
  --virtual   Send the corrected feed to the OBS Virtual Camera so Loom can
              select it as its webcam.

Keys (preview window):
  space   toggle effect on/off
  [ / ]   decrease / increase strength
  s       toggle side-by-side (original | corrected)
  d       toggle debug overlay (iris + aperture markers)
  q/esc   quit
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions
except Exception as e:  # pragma: no cover
    print("mediapipe import failed:", e, file=sys.stderr)
    sys.exit(1)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "face_landmarker.task")


# --- MediaPipe Face Mesh landmark indices (refine_landmarks=True) ------------
# Iris: center + 4 boundary points
LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]
# Gaze target = midpoint of the two eye CORNERS only. Corners are anchored to
# the skull and don't move with gaze (unlike eyelids), so "look at camera" maps
# to the iris sitting on the corner midline. [outer corner, inner corner]
LEFT_EYE_REF = [33, 133]
RIGHT_EYE_REF = [362, 263]
# Iris sits slightly ABOVE the inter-corner line at neutral gaze; nudge the
# target up by this fraction of eye width so corrected eyes don't look downcast.
VBIAS = 0.12


class EyeState:
    """Holds an exponential-moving-average of the per-eye shift for smoothing."""

    def __init__(self, alpha=0.4):
        self.alpha = alpha
        self.shift = None

    def update(self, shift):
        if self.shift is None:
            self.shift = shift
        else:
            self.shift = self.alpha * shift + (1 - self.alpha) * self.shift
        return self.shift


def _pts(landmarks, idxs, w, h):
    return np.array(
        [[landmarks[i].x * w, landmarks[i].y * h] for i in idxs], dtype=np.float32
    )


def gaze_target(ref_pts):
    """Where the iris should sit to look at the camera: midpoint of the two eye
    corners, nudged up (perpendicular to the corner line) by VBIAS * eye width."""
    corner_a, corner_b = ref_pts[0], ref_pts[1]
    center = (corner_a + corner_b) / 2.0
    eye_vec = corner_b - corner_a
    eye_width = float(np.linalg.norm(eye_vec)) + 1e-6
    perp = np.array([-eye_vec[1], eye_vec[0]], dtype=np.float32)
    if perp[1] > 0:  # ensure it points up (negative image-y)
        perp = -perp
    perp /= (np.linalg.norm(perp) + 1e-6)
    return center + perp * (VBIAS * eye_width)


def redirect_eye(frame, iris_pts, ref_pts, strength, state, max_shift_factor=1.4):
    """Warp one eye's iris toward the gaze target using a localized,
    distance-weighted translation (no holes, no double-iris ghosting)."""
    iris_center = iris_pts[0]
    iris_radius = float(np.mean(np.linalg.norm(iris_pts[1:] - iris_center, axis=1)))
    if iris_radius < 1.0:
        return

    target = gaze_target(ref_pts)
    shift = (target - iris_center) * strength

    # Don't let the iris fly out of the eye -- cap the travel.
    max_shift = iris_radius * max_shift_factor
    mag = float(np.linalg.norm(shift))
    if mag > max_shift:
        shift = shift / mag * max_shift

    shift = state.update(shift)

    cx, cy = float(iris_center[0]), float(iris_center[1])
    # Tight sigma so the warp pulls the iris/pupil, not the whole eye+sclera
    # (a wide sigma drags everything together and looks like no change).
    sigma = iris_radius * 0.85
    pad = int(sigma * 3)
    h, w = frame.shape[:2]
    x0, x1 = max(0, int(cx - pad)), min(w, int(cx + pad))
    y0, y1 = max(0, int(cy - pad)), min(h, int(cy + pad))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return

    sub = frame[y0:y1, x0:x1]
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d2 = (xs - cx) ** 2 + (ys - cy) ** 2
    wgt = np.exp(-d2 / (2.0 * sigma * sigma))

    map_x = (xs - wgt * shift[0] - x0).astype(np.float32)
    map_y = (ys - wgt * shift[1] - y0).astype(np.float32)
    warped = cv2.remap(
        sub, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
    )
    frame[y0:y1, x0:x1] = warped


def draw_debug(frame, iris_pts, ref_pts):
    ic = iris_pts[0].astype(int)
    ap = gaze_target(ref_pts).astype(int)
    cv2.circle(frame, tuple(ic), 4, (0, 0, 255), -1)   # red = iris (now)
    cv2.circle(frame, tuple(ap), 4, (0, 255, 0), -1)   # green = eye center (target)
    cv2.line(frame, tuple(ic), tuple(ap), (255, 255, 0), 2)


def make_landmarker():
    if not os.path.exists(MODEL_PATH):
        print(f"Missing model file: {MODEL_PATH}\n"
              "Download it with:\n  curl -fsSL -o face_landmarker.task "
              "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
              "face_landmarker/float16/1/face_landmarker.task", file=sys.stderr)
        sys.exit(1)
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )
    return vision.FaceLandmarker.create_from_options(options)


def process(frame, landmarker, ts_ms, strength, left_state, right_state,
            debug=False):
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(mp_image, ts_ms)
    if not result.face_landmarks:
        return frame
    lm = result.face_landmarks[0]

    for iris_idx, ref_idx, state in (
        (LEFT_IRIS, LEFT_EYE_REF, left_state),
        (RIGHT_IRIS, RIGHT_EYE_REF, right_state),
    ):
        iris_pts = _pts(lm, iris_idx, w, h)
        ref_pts = _pts(lm, ref_idx, w, h)
        redirect_eye(frame, iris_pts, ref_pts, strength, state)
        if debug:
            draw_debug(frame, iris_pts, ref_pts)
    return frame


def open_camera(index, width, height):
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        print(f"Could not open camera index {index}", file=sys.stderr)
        sys.exit(1)
    return cap


def run_preview(args, landmarker):
    cap = open_camera(args.camera, args.width, args.height)
    left_state, right_state = EyeState(args.smooth), EyeState(args.smooth)
    # Start with side-by-side + debug ON so the effect is immediately visible.
    enabled, strength, side_by_side, debug = True, args.strength, True, True
    fps_t, fps = time.time(), 0.0
    t0, last_ts = time.perf_counter(), -1
    print("Preview running. space=toggle  [ ]=strength  s=side-by-side  d=debug  q=quit")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # mirror, like a normal selfie cam
        original = frame.copy()
        ts_ms = max(last_ts + 1, int((time.perf_counter() - t0) * 1000))
        last_ts = ts_ms
        if enabled:
            frame = process(frame, landmarker, ts_ms, strength,
                            left_state, right_state, debug)

        out = np.hstack([original, frame]) if side_by_side else frame
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - fps_t, 1e-3))
        fps_t = now
        label = f"{'ON' if enabled else 'OFF'}  strength={strength:.2f}  {fps:4.1f}fps"
        cv2.putText(out, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 0) if enabled else (0, 0, 255), 2)
        if side_by_side:
            cv2.putText(out, "original", (10, out.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
        cv2.imshow("gaze-fix (preview)", out)

        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        elif k == ord(" "):
            enabled = not enabled
        elif k == ord("["):
            strength = max(0.0, strength - 0.1)
        elif k == ord("]"):
            strength = min(1.5, strength + 0.1)
        elif k == ord("s"):
            side_by_side = not side_by_side
        elif k == ord("d"):
            debug = not debug
    cap.release()
    cv2.destroyAllWindows()


def run_virtual(args, landmarker):
    import pyvirtualcam

    cap = open_camera(args.camera, args.width, args.height)
    left_state, right_state = EyeState(args.smooth), EyeState(args.smooth)
    # macOS: the OBS Virtual Camera is locked to OBS's output resolution.
    # Frames of any other size are dropped (Loom shows an endless spinner),
    # so we resize every output frame to out_width x out_height to match it.
    out_w, out_h = args.out_width, args.out_height
    t0, last_ts = time.perf_counter(), -1
    try:
        with pyvirtualcam.Camera(width=out_w, height=out_h, fps=30) as cam:
            print(f"Streaming to virtual camera: {cam.device} @ {out_w}x{out_h}")
            print("This must match OBS Settings > Video > Output (Scaled) "
                  "Resolution. In Loom, pick this camera. Ctrl+C to stop.")
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)
                ts_ms = max(last_ts + 1, int((time.perf_counter() - t0) * 1000))
                last_ts = ts_ms
                frame = process(frame, landmarker, ts_ms, args.strength,
                                left_state, right_state)
                if (frame.shape[1], frame.shape[0]) != (out_w, out_h):
                    frame = cv2.resize(frame, (out_w, out_h))
                cam.send(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                cam.sleep_until_next_frame()
    except RuntimeError as e:
        print("\nVirtual camera error:", e, file=sys.stderr)
        print("Make sure OBS is installed and you clicked "
              "'Start Virtual Camera' in OBS first.", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()


def main():
    p = argparse.ArgumentParser(description="Live gaze redirection for Loom")
    p.add_argument("--virtual", action="store_true",
                   help="output to OBS Virtual Camera (for Loom)")
    p.add_argument("--preview", action="store_true",
                   help="show a preview window (default if no mode given)")
    p.add_argument("--camera", type=int, default=0, help="webcam index")
    p.add_argument("--width", type=int, default=1280, help="webcam capture width")
    p.add_argument("--height", type=int, default=720, help="webcam capture height")
    p.add_argument("--out-width", type=int, default=1920,
                   help="virtual-cam output width (must match OBS output res)")
    p.add_argument("--out-height", type=int, default=1080,
                   help="virtual-cam output height (must match OBS output res)")
    p.add_argument("--strength", type=float, default=0.8,
                   help="0=off, 1=fully centered iris")
    p.add_argument("--smooth", type=float, default=0.4,
                   help="EMA factor for jitter smoothing (0..1, higher=snappier)")
    args = p.parse_args()

    landmarker = make_landmarker()

    if args.virtual:
        run_virtual(args, landmarker)
    else:
        run_preview(args, landmarker)


if __name__ == "__main__":
    main()
