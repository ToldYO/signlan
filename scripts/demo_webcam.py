"""
Real-time webcam ASL recognition demo (Week 9).

How to use it:
  1. Sit so that your face, both shoulders and your hands are in view.
  2. Start with your hands down (out of view or in your lap).
  3. Raise your hands, make ONE sign, and lower your hands again.
  4. The recognized word appears when your hands are down.

A sign is recognized once, as a whole, after it has ended. Hands and body are tracked with
MediaPipe on the unflipped camera frame (as in the training videos); only the displayed
image is mirrored. The models are the Week 9 models trained on real WLASL clips, plus
your own recordings if you made any with scripts/record_samples.py.
"""

import os
import sys
import time
import argparse
import collections
from typing import Any, Dict, List, Optional
import numpy as np
import cv2

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.body_extractor import L_SHOULDER, NOSE, R_SHOULDER, SignLandmarkExtractor
from src.live_recognizer import SignRecognizer, SignSegmenter
from src.sign_features import REST_LINE

# Landmark connection lines for skeleton rendering
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (5, 9), (9, 13), (13, 17),             # Palm MCP base
]

# Skeleton line color per hand slot (signer's right, signer's left)
HAND_COLORS = [(0, 230, 255), (255, 120, 220)]
WINDOW_TITLE = "ASL Real-Time Recognition (Week 9)"


def draw_skeleton(
    frame: np.ndarray, landmarks_norm: np.ndarray, mirrored: bool = False, color=(0, 230, 255),
) -> np.ndarray:
    """
    Renders 21 hand landmarks and connection lines over the video frame.
    landmarks_norm: (21, 3) in [0, 1] normalized screen space.
    mirrored: True if the frame is displayed flipped relative to the landmarks.
    """
    h, w, _ = frame.shape
    px_coords = []
    for lm in landmarks_norm:
        x = 1.0 - lm[0] if mirrored else lm[0]
        px_coords.append((int(x * w), int(lm[1] * h)))

    for p1, p2 in HAND_CONNECTIONS:
        cv2.line(frame, px_coords[p1], px_coords[p2], color, 2)
    for idx, (cx, cy) in enumerate(px_coords):
        joint_color = (0, 255, 100) if idx in [0, 9] else (255, 100, 0)
        cv2.circle(frame, (cx, cy), 5 if idx in [0, 9] else 3, joint_color, -1)
    return frame


def draw_tracking(frame: np.ndarray, detection: Dict[str, Any], segmenter: SignSegmenter) -> None:
    """Draws the tracked hands, the body anchor points and the rest line on a mirrored frame."""
    h, w, _ = frame.shape
    aspect = detection["aspect"]
    for slot in range(2):
        if detection["presence"][slot]:
            hand = detection["hands"][slot].copy()
            hand[:, 0] /= aspect  # back to [0, 1] screen coordinates
            draw_skeleton(frame, hand, mirrored=True, color=HAND_COLORS[slot])
    if detection["body_ok"]:
        for index in (NOSE, L_SHOULDER, R_SHOULDER):
            x, y = detection["body"][index]
            cv2.circle(frame, (int((1.0 - x / aspect) * w), int(y * h)), 6, (120, 255, 120), 2)
    body = segmenter.body_frame()
    if body is not None:
        # Whichever is higher on screen: the rest line on the body or the floor of the frame
        rest_y = int(min(body[0][1] + REST_LINE * body[1], segmenter.frame_floor) * h)
        if rest_y < h:
            cv2.line(frame, (0, rest_y), (w, rest_y), (0, 200, 255), 1)
            cv2.putText(frame, "drop your hands below this line to finish a sign", (w - 400, rest_y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)


def draw_hud(
    frame: np.ndarray, model_name: str, fps: float, status: str, status_color,
    result: Optional[Dict[str, Any]], min_confidence: float, history: List[str], live: bool = False,
) -> None:
    """live=True marks `result` as a running guess for a sign that is still being made."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    h, w, _ = frame.shape
    cv2.rectangle(frame, (10, 10), (360, 200), (20, 20, 20), -1)
    cv2.rectangle(frame, (10, 10), (360, 200), (0, 255, 200), 2)
    cv2.putText(frame, f"Model: {model_name.upper()}", (20, 32), font, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, f"FPS: {fps:.1f}", (270, 32), font, 0.5, (0, 255, 200), 1)
    cv2.putText(frame, status, (20, 56), font, 0.5, status_color, 1)

    if result is not None:
        sure = result["confidence"] >= min_confidence
        label = "So far it looks like:" if live else ("Sign:" if sure else "Not sure. Best guess:")
        word_color = (200, 200, 200) if live else ((0, 255, 255) if sure else (0, 165, 255))
        cv2.putText(frame, label, (20, 82), font, 0.5, (180, 180, 180), 1)
        cv2.putText(frame, result["word"].upper(), (20, 116), font, 1.0, word_color, 2)
        cv2.putText(frame, f"Conf: {result['confidence']*100:.0f}%", (20, 140), font, 0.5, (255, 200, 0), 1)
        y = 160
        for name, score in result["top"][1:3]:
            cv2.putText(frame, f"{name}: {score*100:.0f}%", (20, y), font, 0.45, (170, 170, 170), 1)
            y += 16

    if history:
        cv2.rectangle(frame, (0, h - 34), (w, h), (20, 20, 20), -1)
        cv2.putText(frame, " ".join(history), (12, h - 11), font, 0.6, (255, 255, 255), 1)


def run_webcam_demo(
    model: Optional[str] = None,
    cam_index: int = 0,
    video: Optional[str] = None,
    min_confidence: float = 0.35,
    headless: bool = False,
    model_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Runs the demo on a camera (or a video file); returns the recognized signs."""
    if model_dir is None:
        # The newest trained models: Week 10 (WLASL + ASL Citizen), else Week 9 (WLASL only)
        model_dir = next((d for d in ("models/week10", "models/week9")
                          if os.path.exists(os.path.join(d, "best_model.json"))), "models/week9")
    recognizer = SignRecognizer(model_dir)
    print(f"Models: {model_dir}")
    candidates = recognizer.candidates
    model = model or recognizer.default
    if model not in candidates:
        raise ValueError(f"Unknown model '{model}'. Available: {', '.join(candidates)}")

    print("=" * 65)
    print(f"      REAL-TIME ASL RECOGNITION DEMO [{model.upper()}]")
    print("=" * 65)
    print("Hands down -> raise your hands -> make one sign -> hands down.")
    print("Controls: 'q' quit | 'm' next model | SPACE finish the sign now | 'c' clear the word list")

    cap = cv2.VideoCapture(video if video else cam_index)
    if not cap.isOpened():
        print(f"Error: Could not open {'video ' + video if video else f'camera device {cam_index}'}. Exiting demo.")
        return []
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    extractor = SignLandmarkExtractor(pose_every=2)
    # On a camera, hands at the bottom edge of the picture count as down (see SignSegmenter).
    segmenter = SignSegmenter(frame_floor=1.0 if video else 0.9)
    fps_history = collections.deque(maxlen=20)
    result: Optional[Dict[str, Any]] = None
    preview: Optional[Dict[str, Any]] = None
    recognized: List[Dict[str, Any]] = []
    history: collections.deque = collections.deque(maxlen=8)
    frame_index = 0

    def finish(clip) -> None:
        nonlocal result
        outcome = recognizer.classify(clip, model) if clip is not None else None
        if outcome is None:
            return  # too short or no raised hand: keep the previous result on screen
        result = outcome
        recognized.append(outcome)
        if outcome["confidence"] >= min_confidence:
            history.append(outcome["word"].upper())
        print(f"  {outcome['word']:<10} {outcome['confidence']*100:5.1f}%   "
              f"(next: {', '.join(f'{n} {s*100:.0f}%' for n, s in outcome['top'][1:3])})")

    while True:
        t0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break
        frame_index += 1

        # Track on the unflipped frame (as in training); display it mirrored
        detection = extractor.detect(frame)
        timestamp = frame_index / video_fps if video else t0
        finish(segmenter.update(detection, timestamp))

        if headless:
            continue

        # Running guess while the sign is still being made, refreshed every few frames
        if not segmenter.signing:
            preview = None
        elif frame_index % 4 == 0:
            partial = segmenter.partial_clip()
            preview = recognizer.classify(partial, model) if partial is not None else preview
        fps_history.append(1.0 / max(1e-5, time.perf_counter() - t0))

        frame = cv2.flip(frame, 1)
        draw_tracking(frame, detection, segmenter)
        if segmenter.signing:
            status, color = "SIGNING... drop your hands to finish", (80, 80, 255)
        elif segmenter.body_frame() is None:
            status, color = "Show your face and shoulders", (0, 165, 255)
        else:
            status, color = "READY: raise your hands and sign", (120, 255, 120)
        draw_hud(frame, model, sum(fps_history) / len(fps_history), status, color,
                 preview if segmenter.signing else result, min_confidence, list(history), live=segmenter.signing)

        cv2.imshow(WINDOW_TITLE, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('m'):
            model = candidates[(candidates.index(model) + 1) % len(candidates)]
            result = None
            print(f"Switched model to: {model.upper()}")
        elif key == ord(' '):
            finish(segmenter.flush())
        elif key == ord('c'):
            history.clear()
            result = None

    finish(segmenter.flush())
    cap.release()
    extractor.close()
    if not headless:
        cv2.destroyAllWindows()
    return recognized


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-Time Webcam ASL Recognition (Week 9 models)")
    parser.add_argument("--model_type", type=str, default=None,
                        help="bigru, tcn, transformer, stgcn, adaptive_motion_stgcn, random_forest, svc or ensemble "
                             "(default: the model selected by the Week 9 evaluation)")
    parser.add_argument("--cam", type=int, default=0)
    parser.add_argument("--video", type=str, default=None, help="Run on a video file instead of the camera")
    parser.add_argument("--min_confidence", type=float, default=0.35,
                        help="Below this confidence the word is shown as a guess and not added to the word list")
    parser.add_argument("--headless", action="store_true", help="No window; print the recognized signs only")
    parser.add_argument("--model_dir", type=str, default=None,
                        help="Trained models to load (default: models/week10 if it exists, else models/week9)")
    args = parser.parse_args()

    run_webcam_demo(model=args.model_type, cam_index=args.cam, video=args.video,
                    min_confidence=args.min_confidence, headless=args.headless, model_dir=args.model_dir)
