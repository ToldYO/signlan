"""
Hand + body landmark extraction for real sign video (Week 9).

The hand landmarker alone cannot tell where a sign is made: "thank you" starts at the chin
and "please" circles on the chest, but both look alike once each hand is wrist-centered.
This extractor adds MediaPipe Pose and returns, per frame:

    hands     (2, 21, 3)  slot 0 = signer's right hand, slot 1 = signer's left hand
    presence  (2,)        whether the hand landmarker saw that hand
    body      (7, 2)      nose, shoulders, elbows, wrists from the pose model
    body_ok   ()          whether a body was detected

All x coordinates are multiplied by the frame's aspect ratio (width / height), so that
distances are the same in x and y and do not depend on the video format.

Hands are assigned to slots by the nearest pose wrist. The pose model knows which arm is
which, so the assignment does not depend on detection order or on which hand appears first.
"""

import os
import logging
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

logger = logging.getLogger(__name__)

HAND_MODEL_PATH = "models/hand_landmarker.task"
HAND_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
POSE_MODEL_PATH = "models/pose_landmarker_lite.task"
POSE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"

# MediaPipe Pose indices of the body points that are kept, in this order.
POSE_INDICES = (0, 11, 12, 13, 14, 15, 16)
NOSE, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = range(7)
# Pose wrist of each hand slot: slot 0 is the signer's right hand, slot 1 the left.
SLOT_WRISTS = (R_WRIST, L_WRIST)
# MediaPipe names handedness as if the image were mirrored: in an unflipped frame the
# signer's right hand is labelled "Left".
SLOT_LABELS = ("Left", "Right")


def assign_hands_to_body(
    hand_wrists: List[np.ndarray],
    labels: List[str],
    body: Optional[np.ndarray],
    ambiguity: float = 0.15,
) -> List[int]:
    """
    Maps each detected hand to a slot (0 = signer's right, 1 = signer's left).

    With a body, hands go to the nearest pose wrist. A single hand that is about equally
    close to both pose wrists (within `ambiguity` shoulder widths, e.g. hands together)
    falls back to its handedness label. Without a body, labels decide; two hands with the
    same label are split by image position (the signer's right hand is on the image left).
    """
    n = len(hand_wrists)
    if n == 0:
        return []
    if n > 2:
        raise ValueError(f"{n} detections for 2 slots")

    by_label = [SLOT_LABELS.index(label) if label in SLOT_LABELS else 0 for label in labels]
    if body is None:
        if n == 1:
            return [by_label[0]]
        if by_label[0] != by_label[1]:
            return by_label
        return [0, 1] if hand_wrists[0][0] <= hand_wrists[1][0] else [1, 0]

    shoulder_width = max(float(np.linalg.norm(body[L_SHOULDER] - body[R_SHOULDER])), 1e-6)
    cost = np.array([[np.linalg.norm(w - body[SLOT_WRISTS[slot]]) for slot in range(2)] for w in hand_wrists])
    if n == 1:
        if abs(cost[0, 0] - cost[0, 1]) < ambiguity * shoulder_width:
            return [by_label[0]]
        return [int(np.argmin(cost[0]))]
    return [0, 1] if cost[0, 0] + cost[1, 1] <= cost[0, 1] + cost[1, 0] else [1, 0]


def _ensure_model(path: str, url: str) -> None:
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        logger.info(f"Downloading {os.path.basename(path)}...")
        urllib.request.urlretrieve(url, path)


class SignLandmarkExtractor:
    """MediaPipe HandLandmarker (two hands) + PoseLandmarker on single frames or videos."""

    def __init__(
        self,
        hand_model_path: str = HAND_MODEL_PATH,
        pose_model_path: str = POSE_MODEL_PATH,
        min_hand_confidence: float = 0.5,
        pose_every: int = 1,
    ):
        """
        Args:
            pose_every: Run the pose model on every n-th frame and reuse the last body in
                between. The body moves slowly, so the live demo uses 2 to save time.
        """
        _ensure_model(hand_model_path, HAND_MODEL_URL)
        _ensure_model(pose_model_path, POSE_MODEL_URL)
        self.hand_detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=hand_model_path),
            running_mode=vision.RunningMode.IMAGE, num_hands=2,
            min_hand_detection_confidence=min_hand_confidence,
            min_hand_presence_confidence=min_hand_confidence,
        ))
        self.pose_detector = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=pose_model_path),
            running_mode=vision.RunningMode.IMAGE,
        ))
        self.pose_every = max(1, pose_every)
        self.reset()

    def reset(self) -> None:
        """Forgets the cached body; call before a new clip."""
        self._frame_index = 0
        self._last_body: Optional[np.ndarray] = None

    def detect(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        """Extracts hands and body from one BGR frame (see the module docstring for shapes)."""
        height, width = frame_bgr.shape[:2]
        aspect = width / float(height)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

        if self._frame_index % self.pose_every == 0 or self._last_body is None:
            pose = self.pose_detector.detect(image)
            if pose.pose_landmarks:
                landmarks = pose.pose_landmarks[0]
                self._last_body = np.array([[landmarks[i].x * aspect, landmarks[i].y] for i in POSE_INDICES],
                                           dtype=np.float32)
            else:
                self._last_body = None
        self._frame_index += 1
        body = self._last_body

        hands = np.zeros((2, 21, 3), dtype=np.float32)
        presence = np.zeros(2, dtype=bool)
        result = self.hand_detector.detect(image)
        detections = [
            np.array([[lm.x * aspect, lm.y, lm.z * aspect] for lm in landmarks], dtype=np.float32)
            for landmarks in result.hand_landmarks[:2]
        ]
        labels = [h[0].category_name for h in result.handedness[: len(detections)]]
        for hand, slot in zip(detections, assign_hands_to_body([h[0, :2] for h in detections], labels, body)):
            hands[slot] = hand
            presence[slot] = True

        return {
            "hands": hands, "presence": presence,
            "body": body if body is not None else np.zeros((len(POSE_INDICES), 2), dtype=np.float32),
            "body_ok": body is not None, "aspect": aspect,
        }

    def extract_from_video(self, video_path: str, frame_start: int = 1, frame_end: int = -1) -> Dict[str, Any]:
        """
        Extracts every frame of a clip. frame_start / frame_end follow the WLASL convention
        (1-based, inclusive, -1 = until the end).

        Returns arrays stacked over frames: hands (T, 2, 21, 3), presence (T, 2),
        body (T, 7, 2), body_ok (T,), plus 'fps' and 'aspect'.
        """
        capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        self.reset()
        frames, index = [], 0
        while True:
            index += 1
            if frame_end != -1 and index > frame_end:
                break
            if index < frame_start:
                if not capture.grab():
                    break
                continue
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(self.detect(frame))
        capture.release()
        if not frames:
            raise ValueError(f"Video {video_path} contained 0 readable frames.")
        return stack_frames(frames, fps)

    def close(self) -> None:
        for name in ("hand_detector", "pose_detector"):
            detector = getattr(self, name, None)
            if detector is not None:
                detector.close()
                setattr(self, name, None)


def stack_frames(frames: List[Dict[str, Any]], fps: float = 30.0) -> Dict[str, Any]:
    """Stacks per-frame detections into the clip format returned by extract_from_video."""
    return {
        "hands": np.stack([f["hands"] for f in frames]).astype(np.float32),
        "presence": np.stack([f["presence"] for f in frames]).astype(bool),
        "body": np.stack([f["body"] for f in frames]).astype(np.float32),
        "body_ok": np.array([f["body_ok"] for f in frames], dtype=bool),
        "fps": float(fps), "aspect": float(frames[0]["aspect"]),
    }
