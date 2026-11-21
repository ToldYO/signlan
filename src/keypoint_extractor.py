"""
MediaPipe Keypoint Extraction and Missing-Frame Interpolation Module.
Extracts 21 3D hand keypoints (x, y, z) per hand and frame from video feeds and handles
missing or occluded frames using robust linear interpolation.

With num_hands=2, every detection is assigned to a stable slot (slot 0 = dominant hand,
slot 1 = non-dominant hand). MediaPipe returns hands in arbitrary order and its
handedness label is unreliable for symmetric or synthetic hands, so slots are kept
consistent by tracking wrist positions from frame to frame.
"""

import os
import itertools
import logging
import urllib.request
from typing import Dict, List, Optional, Tuple, Any, Union
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
DEFAULT_MODEL_PATH = "models/hand_landmarker.task"


def assign_hand_slots(
    wrists: List[np.ndarray],
    labels: List[str],
    last_wrists: List[Optional[np.ndarray]],
    dominant_label: str = "Left",
) -> List[int]:
    """
    Maps each detected hand to a slot index (0 = dominant, 1 = non-dominant).

    1. If any slot has been seen before, choose the assignment with the smallest total
       wrist displacement to the previous positions (temporal continuity). Detections
       continue existing tracks first; only surplus detections open a new slot.
    2. At the start of a track, two hands with distinct handedness labels are assigned
       by label, and two hands with identical labels by image x-position (the dominant
       hand appears on the image left in an unflipped camera frame).
    3. A single hand with no history is treated as the dominant hand, since one-handed
       signs are produced with the dominant hand.

    Args:
        wrists: Detected wrist (x, y) positions, at most len(last_wrists) of them.
        labels: MediaPipe handedness label per detection ("Left" / "Right").
        last_wrists: Previous wrist position per slot, or None if never seen.
        dominant_label: Handedness label that MediaPipe gives the dominant hand.
    """
    num_slots = len(last_wrists)
    n = len(wrists)
    if n == 0:
        return []
    if n > num_slots:
        raise ValueError(f"{n} detections for {num_slots} slots")

    known = [slot for slot, w in enumerate(last_wrists) if w is not None]
    if known:
        candidates = known if n <= len(known) else range(num_slots)
        best, best_cost = None, np.inf
        for perm in itertools.permutations(candidates, n):
            cost = sum(
                np.linalg.norm(wrists[d] - last_wrists[slot])
                for d, slot in enumerate(perm) if last_wrists[slot] is not None
            )
            if cost < best_cost:
                best, best_cost = list(perm), cost
        return best

    if n == 1:
        return [0]
    if num_slots == 2 and labels[0] != labels[1]:
        return [0, 1] if labels[0] == dominant_label else [1, 0]
    slots = [0] * n
    for slot, det in enumerate(np.argsort([w[0] for w in wrists])):
        slots[det] = slot
    return slots


class MediaPipeKeypointExtractor:
    """
    High-performance MediaPipe HandLandmarker wrapper for extracting 3D hand
    landmarks from video streams or webcam feeds.
    """

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        num_hands: int = 1,
        min_hand_detection_confidence: float = 0.5,
        min_hand_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        slot_strategy: str = "tracking",
        mirrored_input: bool = False,
    ):
        """
        Args:
            slot_strategy: "tracking" (stable slots via wrist continuity, see
                assign_hand_slots) or "detection_order" (MediaPipe output order,
                the Week 1-6 behaviour).
            mirrored_input: True if frames are horizontally flipped (selfie view).
                MediaPipe labels handedness as if the image were mirrored, so the
                dominant (right) hand is labelled "Left" in an unflipped frame.
        """
        if slot_strategy not in {"tracking", "detection_order"}:
            raise ValueError(f"Unknown slot_strategy: {slot_strategy}")
        self.model_path = model_path
        self.num_hands = num_hands
        self.min_hand_detection_confidence = min_hand_detection_confidence
        self.min_hand_presence_confidence = min_hand_presence_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.slot_strategy = slot_strategy
        self.mirrored_input = mirrored_input
        self._last_wrists: List[Optional[np.ndarray]] = [None] * num_hands

        self._ensure_model_exists()
        self._init_detector()

    def _ensure_model_exists(self):
        """Downloads the hand landmarker model bundle if missing."""
        if not os.path.exists(self.model_path):
            os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
            logger.info(f"Downloading MediaPipe HandLandmarker model to {self.model_path}...")
            urllib.request.urlretrieve(DEFAULT_MODEL_URL, self.model_path)
            logger.info("Model download complete.")

    def _init_detector(self):
        """Initializes the MediaPipe HandLandmarker."""
        base_options = python.BaseOptions(model_asset_path=self.model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=self.num_hands,
            min_hand_detection_confidence=self.min_hand_detection_confidence,
            min_hand_presence_confidence=self.min_hand_presence_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

    def reset_tracking(self):
        """Forgets previous wrist positions; call before processing a new clip."""
        self._last_wrists = [None] * self.num_hands

    def detect_hands(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extracts keypoints for every hand slot from a single BGR image.

        Returns:
            keypoints: (21 * num_hands, 3) array in normalized image coordinates,
                       zero rows for slots without a detected hand.
            presence: (num_hands,) boolean array of detected slots.
        """
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        detection_result = self.detector.detect(mp_image)

        keypoints = np.zeros((self.num_hands, 21, 3), dtype=np.float32)
        presence = np.zeros(self.num_hands, dtype=bool)
        hands = [
            np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
            for landmarks in detection_result.hand_landmarks[: self.num_hands]
        ]
        if not hands:
            return keypoints.reshape(-1, 3), presence

        if self.slot_strategy == "detection_order" or self.num_hands == 1:
            slots = list(range(len(hands)))
        else:
            labels = [h[0].category_name for h in detection_result.handedness[: len(hands)]]
            dominant_label = "Right" if self.mirrored_input else "Left"
            slots = assign_hand_slots([h[0, :2] for h in hands], labels, self._last_wrists, dominant_label)

        for hand_coords, slot in zip(hands, slots):
            keypoints[slot] = hand_coords
            presence[slot] = True
            self._last_wrists[slot] = hand_coords[0, :2].copy()

        return keypoints.reshape(-1, 3), presence  # Shape: (21 * num_hands, 3)

    def extract_from_frame(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        """
        Extracts keypoints from a single BGR image.
        Returns array of shape (21 * num_hands, 3), or None if no hand detected.
        Slots without a detected hand are zero-padded.
        """
        keypoints, presence = self.detect_hands(frame_bgr)
        return keypoints if presence.any() else None

    def extract_from_video(
        self,
        video_path: str,
        interpolate_missing: bool = True,
    ) -> Dict[str, Any]:
        """
        Reads a video file frame-by-frame, extracts keypoint trajectories,
        and optionally interpolates missing/occluded frames for each hand independently.

        Returns dictionary with:
            - 'trajectory': np.ndarray of shape (num_frames, 21 * num_hands * 3)
            - 'valid_mask': np.ndarray of shape (num_frames,) indicating frames with any hand
            - 'hand_presence': np.ndarray of shape (num_frames, num_hands) per-slot detections
            - 'original_frame_count': int
            - 'detected_count': int
            - 'interpolated_count': int (dominant-hand frames filled by interpolation)
            - 'fps': float
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.reset_tracking()
        frames_keypoints = []
        hand_presence = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            kp, presence = self.detect_hands(frame)
            frames_keypoints.append(kp)
            hand_presence.append(presence)

        cap.release()

        num_frames = len(frames_keypoints)
        if num_frames == 0:
            raise ValueError(f"Video {video_path} contained 0 readable frames.")

        hand_presence = np.array(hand_presence, dtype=bool)
        valid_mask = hand_presence.any(axis=1)
        detected_count = int(np.sum(valid_mask))
        per_hand = np.stack(frames_keypoints).reshape(num_frames, self.num_hands, 21 * 3)

        if interpolate_missing:
            # Each hand is interpolated on its own detections: a non-dominant hand that
            # drops out for a few frames must not be filled with the dominant hand.
            trajectory = np.concatenate([
                self.interpolate_missing_frames(
                    raw_keypoints=list(per_hand[:, h]),
                    valid_mask=hand_presence[:, h],
                    num_hands=1,
                    warn_if_empty=(h == 0),
                )
                for h in range(self.num_hands)
            ], axis=1)
            interpolated_count = int(np.sum(~hand_presence[:, 0]))
        else:
            trajectory = per_hand.reshape(num_frames, -1).astype(np.float32)
            interpolated_count = 0

        return {
            "trajectory": trajectory,  # Shape: (num_frames, feature_dim)
            "valid_mask": valid_mask,
            "hand_presence": hand_presence,
            "original_frame_count": num_frames,
            "detected_count": detected_count,
            "interpolated_count": interpolated_count,
            "fps": fps,
        }

    @staticmethod
    def interpolate_missing_frames(
        raw_keypoints: List[Optional[np.ndarray]],
        valid_mask: np.ndarray,
        num_hands: int = 1,
        warn_if_empty: bool = True,
    ) -> np.ndarray:
        """
        Interpolates missing landmark detections across neighboring valid frames.
        Uses linear interpolation between detected anchors, with forward and
        backward fills at sequence boundaries.
        """
        num_frames = len(raw_keypoints)
        feature_dim = 21 * num_hands * 3
        output = np.zeros((num_frames, feature_dim), dtype=np.float32)

        valid_indices = np.where(valid_mask)[0]

        # Case 1: No frames detected (fallback to zeros)
        if len(valid_indices) == 0:
            if warn_if_empty:
                logger.warning("No hand detected across all frames; returning zeros.")
            return output

        # Populate valid frames
        for idx in valid_indices:
            output[idx] = raw_keypoints[idx].reshape(-1)

        # Case 2: Only 1 frame detected (replicate everywhere)
        if len(valid_indices) == 1:
            return np.tile(output[valid_indices[0]], (num_frames, 1))

        # Case 3: Multiple frames detected -> Linear interpolation
        # Fill leading frames (before first detection)
        first_valid = valid_indices[0]
        if first_valid > 0:
            output[:first_valid] = output[first_valid]

        # Fill trailing frames (after last detection)
        last_valid = valid_indices[-1]
        if last_valid < num_frames - 1:
            output[last_valid + 1:] = output[last_valid]

        # Interpolate interior gaps
        for i in range(len(valid_indices) - 1):
            start_idx = valid_indices[i]
            end_idx = valid_indices[i + 1]
            gap = end_idx - start_idx

            if gap > 1:
                start_val = output[start_idx]
                end_val = output[end_idx]
                # Linear steps from start to end
                for step in range(1, gap):
                    alpha = step / float(gap)
                    interp_idx = start_idx + step
                    output[interp_idx] = (1.0 - alpha) * start_val + alpha * end_val

        return output

    def close(self):
        """Releases underlying MediaPipe detector resources."""
        if hasattr(self, "detector") and self.detector is not None:
            self.detector.close()
            self.detector = None
