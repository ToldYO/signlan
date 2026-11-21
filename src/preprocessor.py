"""
Spatial Normalization and Temporal Resampling Preprocessor.
Implements wrist-centered, MCP-scaled spatial normalization to achieve scale
and position invariance, alongside temporal interpolation to uniform T=30 frames.

For two hands, per-hand normalization removes where the hands are relative to each
other. encode_inter_hand_displacement restores this information in the non-dominant
hand's wrist slot, which is always zero after wrist-centering.

Wrist-centering also removes where the dominant hand travels, which is the movement
parameter of a sign. encode_global_wrist_trajectory (Week 8) restores it in the
dominant hand's wrist slot, and motion_stream selects these motion channels.
"""

import numpy as np
from scipy.interpolate import interp1d
from typing import Optional, Union, Tuple
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Keypoint indices according to MediaPipe Hand Landmark topology
WRIST_IDX = 0
MIDDLE_FINGER_MCP_IDX = 9


def normalize_spatial_coordinates(
    trajectory: np.ndarray,
    num_hands: int = 1,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Performs spatial normalization on hand landmark coordinates:
    1. Zero-centers coordinates at the wrist (Landmark 0) for translation invariance:
       P'_i = P_i - P_wrist
    2. Scales coordinates by the Euclidean distance between the wrist and the
       middle-finger MCP joint (Landmark 9) for scale invariance:
       P''_i = P'_i / (||P'_mcp - P'_wrist||_2 + eps)

    Args:
        trajectory: Array of shape (T, 21 * num_hands * 3) or (T, 21 * num_hands, 3).
        num_hands: Number of hands (1 or 2).
        eps: Small epsilon to prevent division by zero.

    Returns:
        Normalized trajectory array of identical shape.
    """
    orig_shape = trajectory.shape
    T = orig_shape[0]

    # Reshape to (T, num_hands, 21, 3)
    reshaped = trajectory.reshape(T, num_hands, 21, 3).copy()
    normalized = np.zeros_like(reshaped)

    for t in range(T):
        for h in range(num_hands):
            hand_pts = reshaped[t, h]  # Shape: (21, 3)

            # Check if hand is detected (not all zeros)
            if np.all(np.abs(hand_pts) < eps):
                normalized[t, h] = 0.0
                continue

            wrist = hand_pts[WRIST_IDX]           # (3,)
            mcp = hand_pts[MIDDLE_FINGER_MCP_IDX] # (3,)

            # Zero-center relative to wrist
            centered = hand_pts - wrist

            # Scale by distance between wrist and middle MCP joint
            scale_dist = np.linalg.norm(mcp - wrist)
            if scale_dist < eps:
                scale_dist = 1.0

            normalized[t, h] = centered / scale_dist

    return normalized.reshape(orig_shape)


def encode_inter_hand_displacement(
    raw_trajectory: np.ndarray,
    normalized_trajectory: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Writes the dominant-to-non-dominant wrist displacement into the (otherwise zero)
    wrist landmark of the non-dominant hand:
        P''_{1,wrist} = (W_1 - W_0) / ||P_{0,mcp} - W_0||_2
    where W_h is the raw wrist of hand h and the scale is the dominant hand's
    wrist-to-middle-MCP distance. The encoding is translation and scale invariant,
    keeps the 126-D layout, and leaves frames without both hands unchanged.

    Args:
        raw_trajectory: Raw (T, 126) or (T, 42, 3) trajectory before normalization.
        normalized_trajectory: Per-hand normalized trajectory of the same shape.

    Returns:
        Copy of normalized_trajectory with the displacement encoded.
    """
    T = raw_trajectory.shape[0]
    raw = raw_trajectory.reshape(T, 2, 21, 3)
    encoded = normalized_trajectory.reshape(T, 2, 21, 3).copy()

    present = np.all(np.any(np.abs(raw) >= eps, axis=(2, 3)), axis=1)  # both hands seen
    scale = np.linalg.norm(raw[:, 0, MIDDLE_FINGER_MCP_IDX] - raw[:, 0, WRIST_IDX], axis=1)
    scale = np.where(scale < eps, 1.0, scale)
    displacement = (raw[:, 1, WRIST_IDX] - raw[:, 0, WRIST_IDX]) / scale[:, None]
    encoded[present, 1, WRIST_IDX] = displacement[present]

    return encoded.reshape(normalized_trajectory.shape)


def encode_global_wrist_trajectory(
    raw_trajectory: np.ndarray,
    normalized_trajectory: np.ndarray,
    num_hands: int = 1,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Writes the dominant hand's global wrist trajectory into its (otherwise zero) wrist
    landmark:
        P''_{0,wrist}(t) = (W_0(t) - mean_t W_0) / median_t ||P_{0,mcp}(t) - W_0(t)||_2
    The mean and median run over frames in which the dominant hand is present, so the
    encoding is invariant to where the signer stands and to their distance from the
    camera, but keeps the shape and size of the movement. Frames without the dominant
    hand stay zero.

    Args:
        raw_trajectory: Raw (T, 21 * num_hands * 3) trajectory before normalization.
        normalized_trajectory: Normalized trajectory of the same shape.
        num_hands: Hand count (1 or 2).

    Returns:
        Copy of normalized_trajectory with the trajectory encoded.
    """
    T = raw_trajectory.shape[0]
    raw = raw_trajectory.reshape(T, num_hands, 21, 3)[:, 0]
    encoded = normalized_trajectory.reshape(T, num_hands, 21, 3).copy()

    present = np.any(np.abs(raw) >= eps, axis=(1, 2))
    if not present.any():
        return encoded.reshape(normalized_trajectory.shape)
    wrists = raw[present, WRIST_IDX]
    scale = float(np.median(np.linalg.norm(raw[present, MIDDLE_FINGER_MCP_IDX] - wrists, axis=1)))
    if scale < eps:
        scale = 1.0
    encoded[present, 0, WRIST_IDX] = (wrists - wrists.mean(axis=0)) / scale

    return encoded.reshape(normalized_trajectory.shape)


def motion_channels(input_dim: int) -> list:
    """
    Feature indices of the motion stream: the dominant wrist trajectory (3) and, for
    two hands, the inter-hand displacement (3). Requires the Week 8 encodings.
    """
    if input_dim % 63 != 0:
        raise ValueError("input_dim must contain 21 joints with xyz coordinates per hand")
    return [0, 1, 2] if input_dim == 63 else [0, 1, 2, 63, 64, 65]


def motion_stream(sequence: np.ndarray) -> np.ndarray:
    """Selects the motion channels of a preprocessed (T, 63) or (T, 126) sequence."""
    return sequence[:, motion_channels(sequence.shape[1])]


def resample_temporal_trajectory(
    trajectory: np.ndarray,
    target_frames: int = 30,
    kind: str = "linear",
) -> np.ndarray:
    """
    Resamples a variable-length trajectory of shape (L, D) to a uniform
    fixed temporal window of shape (target_frames, D).

    Args:
        trajectory: Array of shape (L, D), where L is current frame count and D is feature dimension.
        target_frames: Fixed temporal target length (default: 30 frames / 1.0s at 30 FPS).
        kind: 'linear' or 'cubic' spline interpolation.

    Returns:
        Resampled array of shape (target_frames, D).
    """
    L, D = trajectory.shape

    # Trivial case: already target length
    if L == target_frames:
        return trajectory.copy()

    # Extreme edge case: single frame (repeat across time)
    if L == 1:
        return np.tile(trajectory, (target_frames, 1))

    # Time axes
    orig_time = np.linspace(0.0, 1.0, num=L, endpoint=True)
    target_time = np.linspace(0.0, 1.0, num=target_frames, endpoint=True)

    # Use linear if length is too short for cubic spline
    interp_kind = kind if (kind == "cubic" and L >= 4) else "linear"

    f = interp1d(orig_time, trajectory, axis=0, kind=interp_kind, assume_sorted=True)
    resampled = f(target_time).astype(np.float32)

    return resampled


def preprocess_sequence(
    raw_trajectory: np.ndarray,
    target_frames: int = 30,
    num_hands: int = 1,
    interp_kind: str = "linear",
    inter_hand: bool = True,
    global_motion: bool = False,
) -> np.ndarray:
    """
    Complete preprocessing pipeline:
    1. Spatial normalization (wrist zero-centering + middle MCP scale division)
    2. Two hands only: inter-hand displacement encoding (if inter_hand=True)
    3. Global dominant-wrist trajectory encoding (if global_motion=True, Week 8)
    4. Temporal resampling to fixed window T (default: 30)

    Args:
        raw_trajectory: Array of shape (L, 21 * num_hands * 3).
        target_frames: Target sequence length T.
        num_hands: Hand count (1 or 2).
        interp_kind: Resampling interpolation method.
        inter_hand: Encode the relative wrist position of the two hands.
        global_motion: Encode the dominant hand's global wrist trajectory. Off by default
            so that Week 1-7 models and caches stay reproducible.

    Returns:
        Preprocessed trajectory of shape (target_frames, 21 * num_hands * 3).
    """
    # 1. Spatial normalization
    spatially_normed = normalize_spatial_coordinates(raw_trajectory, num_hands=num_hands)
    if num_hands == 2 and inter_hand:
        spatially_normed = encode_inter_hand_displacement(raw_trajectory, spatially_normed)
    if global_motion:
        spatially_normed = encode_global_wrist_trajectory(raw_trajectory, spatially_normed, num_hands)

    # 2. Temporal resampling
    uniform_trajectory = resample_temporal_trajectory(
        spatially_normed, target_frames=target_frames, kind=interp_kind
    )

    return uniform_trajectory
