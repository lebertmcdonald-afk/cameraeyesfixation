#!/usr/bin/env python3
"""
Neural gaze redirection -> Loom (via OBS Virtual Camera).

Uses the learned warping-CNN model from this repo (MediaPipe eye detection +
TensorFlow eye-warp network) instead of the hand-rolled geometric warp.

Modes:
  --preview   Side-by-side window (left=original, right=corrected). No OBS.
  --virtual   Stream corrected feed to OBS Virtual Camera for Loom.

Keys (preview): space=toggle  s=side-by-side  q/esc=quit
Run from the repo root:  ../.venv/bin/python neural_gaze.py --preview
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from displayers.face_predictor import create_face_predictor, EyeExtractionConfig
from model_managers.gaze_corrector_v1 import GazeCorrector

# Reuse the face_landmarker.task we already downloaded one dir up; fall back to
# the repo's expected location.
TASK_CANDIDATES = [
    os.path.join(HERE, "..", "face_landmarker.task"),
    os.path.join(HERE, "models", "face_landmarker.task"),
]


def find_task():
    for p in TASK_CANDIDATES:
        if os.path.exists(p):
            return os.path.abspath(p)
    sys.exit("face_landmarker.task not found in: " + ", ".join(TASK_CANDIDATES))


def build(camera, width, height):
    cap = cv2.VideoCapture(camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {camera}")
    predictor = create_face_predictor("mediapipe", predictor_path=find_task())
    corrector = GazeCorrector(
        config_path=os.path.join(HERE, "model_managers", "gaze_corrector_v1_01.yaml"),
        db_path=os.path.join(HERE, "user_settings.db"),
    )
    cfg = EyeExtractionConfig(input_size=(48, 64), ef_dim=12)
    return cap, predictor, corrector, cfg


_MASK_CACHE = {}


def _feather_mask(h, w):
    """Soft alpha mask (h, w, 1): ~1 in the interior, ramping to 0 at borders,
    so a pasted eye patch blends seamlessly into the face."""
    key = (h, w)
    m = _MASK_CACHE.get(key)
    if m is None:
        margin = max(2, int(min(h, w) * 0.22))
        mask = np.zeros((h, w), np.float32)
        mask[margin:h - margin, margin:w - margin] = 1.0
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=margin * 0.6)
        m = mask[:, :, None]
        _MASK_CACHE[key] = m
    return m


def _enhance(frame):
    """Gentle adaptive brightness lift for low light (gamma < 1 when dark).
    Applied to the whole frame so there's no brightness seam at the eyes."""
    mean = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
    if mean >= 110:
        return frame
    gamma = max(0.5, mean / 110.0)
    lut = (((np.arange(256) / 255.0) ** gamma) * 255).astype(np.uint8)
    return cv2.LUT(frame, lut)


def correct(frame, predictor, corrector, cfg, gain=0.5, amax=12, state=None,
            brighten=True):
    """Return the gaze-corrected BGR frame (or original if no face).

    Replicates GazeCorrector.apply_correction but adds: angle scale+clamp
    (gain/amax), temporal smoothing (EMA on the angle via `state`), feathered
    blending of the eye patch, and adaptive low-light brightening.
    """
    if brighten:
        frame = _enhance(frame)
    h, w = frame.shape[:2]
    try:
        faces = predictor.list_eye_data(frame, cfg)
    except Exception:
        return frame
    if not faces:
        return frame
    fd = faces[0]
    le, re = fd.left_eye, fd.right_eye
    if le is None or re is None:
        return frame

    alpha, _ = corrector.estimate_gaze_angle(le.center, re.center, (w, h))
    av = float(np.clip(alpha[0] * gain, -amax, amax))
    ah = float(np.clip(alpha[1] * gain, -amax, amax))

    # Temporal smoothing of the angle to kill flicker.
    if state is not None:
        prev = state.get("alpha")
        if prev is not None:
            av = 0.5 * av + 0.5 * prev[0]
            ah = 0.5 * ah + 0.5 * prev[1]
        state["alpha"] = (av, ah)
    angle = [int(round(av)), int(round(ah))]

    for eye, side in ((le, "L"), (re, "R")):
        ec = corrector.correct_eye(eye, side, angle)  # (oh, ow, 3) in [0,1]
        top, left = eye.top_left
        oh, ow = eye.original_size
        if oh < 6 or ow < 6 or top < 0 or left < 0 or top + oh > h or left + ow > w:
            continue
        patch = (ec * 255.0).astype(np.float32)
        if patch.shape[:2] != (oh, ow):
            patch = cv2.resize(patch, (ow, oh))
        mask = _feather_mask(oh, ow)
        region = frame[top:top + oh, left:left + ow].astype(np.float32)
        blended = mask * patch + (1.0 - mask) * region
        frame[top:top + oh, left:left + ow] = blended.astype(np.uint8)
    return frame


def run_preview(args):
    cap, predictor, corrector, cfg = build(args.camera, args.width, args.height)
    enabled, side_by_side, gain, brighten = True, True, args.gain, True
    state = {}
    fps_t, fps = time.time(), 0.0
    print("Preview: space=toggle  [ ]=gain  b=brighten  s=side-by-side  q=quit")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        original = frame.copy()
        if enabled:
            frame = correct(frame, predictor, corrector, cfg, gain, args.amax,
                            state, brighten)
        out = np.hstack([original, frame]) if side_by_side else frame
        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - fps_t, 1e-3)
        fps_t = now
        cv2.putText(out, f"{'NEURAL ON' if enabled else 'OFF'}  gain={gain:.2f}  {fps:4.1f}fps",
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0) if enabled else (0, 0, 255), 2)
        if side_by_side:
            cv2.putText(out, "original", (10, out.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
        cv2.imshow("neural gaze (preview)", out)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        elif k == ord(" "):
            enabled = not enabled
        elif k == ord("s"):
            side_by_side = not side_by_side
        elif k == ord("["):
            gain = max(0.0, round(gain - 0.1, 2))
        elif k == ord("]"):
            gain = min(1.5, round(gain + 0.1, 2))
        elif k == ord("b"):
            brighten = not brighten
    cap.release()
    cv2.destroyAllWindows()
    corrector.close()


def run_virtual(args):
    import pyvirtualcam
    cap, predictor, corrector, cfg = build(args.camera, args.width, args.height)
    ow, oh = args.out_width, args.out_height
    state = {}
    try:
        with pyvirtualcam.Camera(width=ow, height=oh, fps=30) as cam:
            print(f"Streaming neural-corrected feed to {cam.device} @ {ow}x{oh}")
            print("In Loom pick this camera. Ctrl+C to stop.")
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)
                frame = correct(frame, predictor, corrector, cfg, args.gain,
                                args.amax, state, True)
                if (frame.shape[1], frame.shape[0]) != (ow, oh):
                    frame = cv2.resize(frame, (ow, oh))
                cam.send(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                cam.sleep_until_next_frame()
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        corrector.close()


def main():
    p = argparse.ArgumentParser(description="Neural gaze redirection for Loom")
    p.add_argument("--virtual", action="store_true")
    p.add_argument("--preview", action="store_true")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--out-width", type=int, default=1920)
    p.add_argument("--out-height", type=int, default=1080)
    p.add_argument("--gain", type=float, default=0.5,
                   help="scale on redirection angle (0=off, 1=raw). Lower = subtler")
    p.add_argument("--amax", type=int, default=12,
                   help="max redirection degrees per axis (clamp)")
    args = p.parse_args()
    if args.virtual:
        run_virtual(args)
    else:
        run_preview(args)


if __name__ == "__main__":
    main()
