"""
Body-anchored sign features for real video (Week 9).

Turns a clip from src.body_extractor (hands, presence, body) into the usual (30, 126)
model input, so every Week 3-8 architecture runs unchanged:

    joints 1-20 of each hand   wrist-centered, hand-size-scaled hand shape (as in Week 2)
    wrist slot of each hand    (x, y) of the wrist relative to the nose, in shoulder widths,
                               and a presence flag (1 while the hand is seen)

The wrist slot is zero after wrist-centering. Weeks 7 and 8 used it for the inter-hand
displacement and for a clip-centered wrist path. The body-anchored position replaces both:
it contains the path of each hand, the offset between the hands, and, unlike either of
them, where the sign is made on the body (chin, chest, forehead, neutral space).

The same functions cut the sign out of the clip (hands raised above a rest line), so the
training clips and the live demo are segmented in exactly the same way.
"""

from typing import Any, Dict, Optional, Tuple

import numpy as np

from src.body_extractor import L_SHOULDER, NOSE, R_SHOULDER
from src.preprocessor import MIDDLE_FINGER_MCP_IDX, WRIST_IDX, resample_temporal_trajectory

# A hand counts as raised while its wrist is less than this many shoulder widths below
# the nose. Resting hands (lap, sides) lie at about 1.8; signing hands at 0.4-1.5.
REST_LINE = 1.7
MIN_SIGN_FRAMES = 6


def body_frame(clip: Dict[str, Any]) -> Optional[Tuple[np.ndarray, float]]:
    """
    Origin (median nose) and scale (median shoulder width) of the signer in a clip, or
    None if no body was detected. Medians make the frame robust to single bad detections;
    the torso barely moves within one sign.
    """
    ok = clip["body_ok"]
    if not ok.any():
        return None
    body = clip["body"][ok]
    scale = float(np.median(np.linalg.norm(body[:, L_SHOULDER] - body[:, R_SHOULDER], axis=1)))
    if scale < 1e-6:
        return None
    return np.median(body[:, NOSE], axis=0), scale


def raised_hands(clip: Dict[str, Any], origin: np.ndarray, scale: float, rest_line: float = REST_LINE) -> np.ndarray:
    """(T, 2) mask of hands that are detected and above the rest line."""
    wrist_drop = (clip["hands"][:, :, WRIST_IDX, 1] - origin[1]) / scale
    return clip["presence"] & (wrist_drop < rest_line)


def sign_bounds(active: np.ndarray, max_gap: int) -> Optional[Tuple[int, int]]:
    """
    First and last frame (inclusive) of the longest stretch of active frames, where
    interruptions of up to max_gap frames do not end a stretch. None if nothing is active.
    """
    indices = np.flatnonzero(active)
    if len(indices) == 0:
        return None
    best, start, previous = (indices[0], indices[0]), indices[0], indices[0]
    for index in indices[1:]:
        if index - previous > max_gap + 1:
            start = index
        previous = index
        if index - start > best[1] - best[0]:
            best = (start, index)
    return int(best[0]), int(best[1])


def fill_short_gaps(hands: np.ndarray, present: np.ndarray, max_gap: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Linearly interpolates one hand, (T, 21, 3), over detection gaps of up to max_gap frames
    that lie between two detections. Longer gaps and the clip ends stay absent.
    """
    hands, present = hands.copy(), present.copy()
    indices = np.flatnonzero(present)
    for left, right in zip(indices[:-1], indices[1:]):
        gap = right - left - 1
        if 0 < gap <= max_gap:
            alpha = (np.arange(1, gap + 1) / (gap + 1))[:, None, None]
            hands[left + 1:right] = (1 - alpha) * hands[left] + alpha * hands[right]
            present[left + 1:right] = True
    return hands, present


def mirror_sequence(sequence: np.ndarray) -> np.ndarray:
    """Left-right mirror of a (T, 126) feature sequence: flips x and swaps the hand slots."""
    T = sequence.shape[0]
    hands = sequence.reshape(T, 2, 21, 3)[:, ::-1].copy()
    hands[..., 0] *= -1.0
    return hands.reshape(T, -1)


def build_features(
    clip: Dict[str, Any],
    target_frames: int = 30,
    rest_line: float = REST_LINE,
    canonical_hand: bool = True,
) -> Optional[np.ndarray]:
    """
    Cuts the sign out of a clip and returns its (target_frames, 126) features, or None if
    the clip has no body or no raised hand for at least MIN_SIGN_FRAMES frames.

    canonical_hand: if the signer's left hand is the more active one, mirror the sequence,
        so that the dominant hand is always in slot 0 (left-handed signers).
    """
    frame = body_frame(clip)
    if frame is None:
        return None
    origin, scale = frame
    fps = float(clip.get("fps", 30.0))
    max_gap = max(2, int(round(0.3 * fps)))  # tolerate detector dropouts of up to 0.3 s

    raised = raised_hands(clip, origin, scale, rest_line)
    bounds = sign_bounds(raised.any(axis=1), max_gap)
    if bounds is None or bounds[1] - bounds[0] + 1 < MIN_SIGN_FRAMES:
        return None
    start, end = bounds
    hands = clip["hands"][start:end + 1].astype(np.float64)
    raised = raised[start:end + 1]
    T = len(hands)

    features = np.zeros((T, 2, 21, 3), dtype=np.float64)
    activity = np.zeros(2)
    for slot in range(2):
        # A hand that shows up in under 10% of the sign is a false detection.
        if raised[:, slot].mean() < 0.1:
            continue
        hand, present = fill_short_gaps(hands[:, slot], raised[:, slot], max_gap)
        wrist = hand[:, WRIST_IDX]
        size = np.linalg.norm(hand[:, MIDDLE_FINGER_MCP_IDX] - wrist, axis=1)
        size = np.where(size < 1e-6, 1.0, size)
        shape = (hand - wrist[:, None]) / size[:, None, None]
        shape[:, WRIST_IDX, :2] = (wrist[:, :2] - origin) / scale
        shape[:, WRIST_IDX, 2] = 1.0
        features[present, slot] = shape[present]
        steps = np.linalg.norm(np.diff(shape[:, WRIST_IDX, :2], axis=0), axis=1)
        moving = present[1:] & present[:-1]
        activity[slot] = present.sum() + 10.0 * steps[moving].sum()

    if not activity.any():
        return None
    sequence = features.reshape(T, -1)
    if canonical_hand and activity[1] > activity[0]:
        sequence = mirror_sequence(sequence)
    return resample_temporal_trajectory(sequence, target_frames).astype(np.float32)


class SignAugmentation:
    """
    Training augmentation for body-anchored (T, 126) sequences. Each call draws one random
    signer/camera variation: speed and timing, camera tilt, body proportions, where the
    sign sits on the body, hand size, depth noise, and landmark jitter.
    """

    def __init__(
        self,
        rotation_deg: float = 10.0,
        position_scale: float = 0.12,
        position_shift: float = 0.08,
        shape_scale: float = 0.08,
        depth_scale: float = 0.25,
        jitter_std: float = 0.015,
        time_warp: float = 0.2,
        time_crop: float = 0.1,
    ):
        self.rotation_deg = rotation_deg
        self.position_scale = position_scale
        self.position_shift = position_shift
        self.shape_scale = shape_scale
        self.depth_scale = depth_scale
        self.jitter_std = jitter_std
        self.time_warp = time_warp
        self.time_crop = time_crop

    def _retime(self, sequence: np.ndarray) -> np.ndarray:
        """Random crop of the clip ends and a smooth, monotonic change of speed."""
        T = sequence.shape[0]
        start = np.random.uniform(0.0, self.time_crop)
        end = 1.0 - np.random.uniform(0.0, self.time_crop)
        u = np.linspace(0.0, 1.0, T)
        warped = u + np.random.uniform(-self.time_warp, self.time_warp) * np.sin(np.pi * u) / np.pi
        positions = (start + (end - start) * np.clip(warped, 0.0, 1.0)) * (T - 1)
        lower = np.clip(np.floor(positions).astype(int), 0, T - 2)
        alpha = (positions - lower)[:, None]
        return (1 - alpha) * sequence[lower] + alpha * sequence[lower + 1]

    def __call__(self, sequence: np.ndarray) -> np.ndarray:
        T = sequence.shape[0]
        out = self._retime(sequence.astype(np.float64)) if (self.time_warp or self.time_crop) else sequence.astype(np.float64)
        # Frames blended from a present and an absent frame keep partial values; treat a
        # hand as absent where its presence flag fell below one half.
        hands = out.reshape(T, 2, 21, 3)
        absent = hands[:, :, WRIST_IDX, 2] < 0.5

        angle = np.radians(np.random.uniform(-self.rotation_deg, self.rotation_deg))
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rotation = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        hands[..., :2] = hands[..., :2] @ rotation.T

        shape = hands[:, :, 1:]
        shape *= 1.0 + np.random.uniform(-self.shape_scale, self.shape_scale)
        shape[..., 2] *= 1.0 + np.random.uniform(-self.depth_scale, self.depth_scale)
        shape += np.random.normal(0.0, self.jitter_std, size=shape.shape)

        position = hands[:, :, WRIST_IDX, :2]
        position *= 1.0 + np.random.uniform(-self.position_scale, self.position_scale, size=2)
        position += np.random.normal(0.0, self.position_shift, size=2)
        position += np.random.normal(0.0, self.jitter_std, size=position.shape)

        hands[:, :, WRIST_IDX, 2] = 1.0
        hands[absent] = 0.0
        return hands.reshape(T, -1).astype(np.float32)
