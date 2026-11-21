"""
Data Ingestion and Subset Isolation Module.
Handles downloading and filtering the World-Level ASL (WLASL) dataset annotations
down to a target 30-word dynamic vocabulary subset, and provides utilities for
generating demo/benchmark video clips.
"""

import os
import json
import zlib
import logging
import urllib.request
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import cv2

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_WLASL_URL = "https://raw.githubusercontent.com/dxli94/WLASL/master/start_kit/WLASL_v0.3.json"


def download_wlasl_metadata(
    destination_path: str = "data/annotations/WLASL_v0.3.json",
    url: str = DEFAULT_WLASL_URL,
    force: bool = False,
) -> str:
    """
    Downloads the official WLASL_v0.3.json annotations file if not already present.
    """
    os.makedirs(os.path.dirname(destination_path), exist_ok=True)
    if os.path.exists(destination_path) and not force:
        logger.info(f"WLASL annotations already exist at: {destination_path}")
        return destination_path

    logger.info(f"Downloading WLASL annotations from {url}...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as response:
        content = response.read().decode("utf-8")
        with open(destination_path, "w", encoding="utf-8") as f:
            f.write(content)
    logger.info(f"Downloaded and saved WLASL annotations to {destination_path}")
    return destination_path


def load_vocabulary(vocab_path: str = "config/vocabulary.json") -> List[str]:
    """Loads the target vocabulary list from config."""
    with open(vocab_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    return config["words"]


def filter_wlasl_subset(
    wlasl_json_path: str = "data/annotations/WLASL_v0.3.json",
    target_vocab: Optional[List[str]] = None,
    output_subset_path: str = "data/annotations/wlasl_30_subset.json",
) -> Dict[str, Any]:
    """
    Filters the full WLASL dataset down to the target 30-word dynamic vocabulary subset.
    Extracts instance metadata including split labels (train, val, test), frame ranges, and video URLs.
    """
    if target_vocab is None:
        target_vocab = load_vocabulary()

    target_set = {word.lower().strip() for word in target_vocab}

    with open(wlasl_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    filtered_data = []
    stats = {
        "target_vocab_size": len(target_vocab),
        "found_glosses": 0,
        "total_instances": 0,
        "splits": {"train": 0, "val": 0, "test": 0},
        "per_gloss_counts": {},
    }

    for item in data:
        gloss = item.get("gloss", "").lower().strip()
        if gloss in target_set:
            instances = item.get("instances", [])
            filtered_instances = []
            for inst in instances:
                split = inst.get("split", "train")
                stats["splits"][split] = stats["splits"].get(split, 0) + 1
                filtered_instances.append({
                    "instance_id": inst.get("instance_id"),
                    "video_id": inst.get("video_id"),
                    "split": split,
                    "url": inst.get("url"),
                    "frame_start": inst.get("frame_start", 1),
                    "frame_end": inst.get("frame_end", -1),
                    "fps": inst.get("fps", 30),
                    "bbox": inst.get("bbox", []),
                })
            
            stats["found_glosses"] += 1
            stats["total_instances"] += len(filtered_instances)
            stats["per_gloss_counts"][gloss] = len(filtered_instances)

            filtered_data.append({
                "gloss": gloss,
                "instances": filtered_instances,
            })

    output_payload = {
        "metadata": stats,
        "vocabulary": target_vocab,
        "data": filtered_data,
    }

    os.makedirs(os.path.dirname(output_subset_path), exist_ok=True)
    with open(output_subset_path, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    logger.info(
        f"Filtered WLASL subset: {stats['found_glosses']}/{len(target_vocab)} glosses found, "
        f"{stats['total_instances']} total instances. Train={stats['splits'].get('train', 0)}, "
        f"Val={stats['splits'].get('val', 0)}, Test={stats['splits'].get('test', 0)}"
    )
    return output_payload


def generate_synthetic_sign_video(
    gloss: str,
    output_path: str,
    num_frames: int = 45,
    width: int = 640,
    height: int = 480,
    fps: int = 30,
    seed: Optional[int] = None,
) -> str:
    """
    Renders a realistic synthetic hand animation video executing dynamic trajectories.
    Used for reliable local profiling, verification, and end-to-end benchmark testing.
    Draws a 5-fingered hand with palm and realistic joint articulation.
    """
    if seed is not None:
        np.random.seed(seed)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Base trajectories determined by gloss category / hash
    gloss_hash = hash(gloss) % 1000
    base_x = width // 2 + int(50 * np.sin(gloss_hash))
    base_y = height // 2 + int(30 * np.cos(gloss_hash))

    # Dynamic frequency and movement radius
    freq = 1.0 + (gloss_hash % 5) * 0.4
    amp_x = 70 + (gloss_hash % 40)
    amp_y = 50 + (gloss_hash % 30)

    for t in range(num_frames):
        frame = np.ones((height, width, 3), dtype=np.uint8) * 40  # Dark neutral background
        progress = t / float(num_frames)

        # Wrist position moving smoothly over time
        wrist_x = int(base_x + amp_x * np.sin(2 * np.pi * freq * progress))
        wrist_y = int(base_y - amp_y * np.sin(np.pi * progress) + 15 * np.cos(4 * np.pi * progress))

        # Palm center
        palm_center = (wrist_x, wrist_y - 45)

        # Draw palm
        cv2.circle(frame, (wrist_x, wrist_y), 14, (180, 190, 220), -1)  # Wrist
        cv2.circle(frame, palm_center, 28, (190, 200, 230), -1)        # Palm

        # Draw 5 fingers with distinct MCP, PIP, DIP, TIP joints
        finger_angles = [-55, -25, 0, 25, 50]  # thumb, index, middle, ring, pinky
        finger_lengths = [55, 75, 82, 74, 60]

        for angle_deg, length in zip(finger_angles, finger_lengths):
            # Dynamic finger curling/waving
            curl_factor = 0.85 + 0.15 * np.sin(2 * np.pi * freq * progress + np.radians(angle_deg))
            rad = np.radians(angle_deg - 90)

            # MCP joint
            mcp_x = int(palm_center[0] + 28 * np.cos(rad))
            mcp_y = int(palm_center[1] + 28 * np.sin(rad))

            # Tip joint
            tip_x = int(mcp_x + length * curl_factor * np.cos(rad))
            tip_y = int(mcp_y + length * curl_factor * np.sin(rad))

            # Draw finger segment and landmarks
            cv2.line(frame, palm_center, (mcp_x, mcp_y), (160, 175, 215), 8)
            cv2.line(frame, (mcp_x, mcp_y), (tip_x, tip_y), (180, 195, 235), 7)
            cv2.circle(frame, (tip_x, tip_y), 8, (220, 230, 250), -1)

        # Add subtitle overlay
        cv2.putText(
            frame,
            f"Sign: {gloss.upper()} (Frame {t+1}/{num_frames})",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 200),
            2,
        )

        out.write(frame)

    out.release()
    return output_path


def generate_benchmark_dataset(
    vocab: Optional[List[str]] = None,
    samples_per_word: int = 5,
    output_dir: str = "data/raw",
) -> List[Dict[str, Any]]:
    """
    Generates a calibrated local dataset of dynamic video clips across the target vocabulary
    with variable frame lengths (15 to 65 frames) for robust pipeline benchmarking.
    """
    if vocab is None:
        vocab = load_vocabulary()

    manifest = []
    logger.info(f"Generating benchmark dataset for {len(vocab)} words ({samples_per_word} samples/word)...")

    for w_idx, word in enumerate(vocab):
        for s_idx in range(samples_per_word):
            # Realistic variable length between 20 and 60 frames
            num_frames = int(24 + 18 * np.sin(w_idx + s_idx) + (s_idx * 5))
            num_frames = max(18, min(65, num_frames))
            
            # Train/val/test assignment: 60% train, 20% val, 20% test
            if s_idx < int(0.6 * samples_per_word):
                split = "train"
            elif s_idx < int(0.8 * samples_per_word):
                split = "val"
            else:
                split = "test"

            filename = f"{word}_{s_idx:02d}.mp4"
            filepath = os.path.join(output_dir, filename)
            if not os.path.exists(filepath):
                generate_synthetic_sign_video(
                    gloss=word,
                    output_path=filepath,
                    num_frames=num_frames,
                    seed=(w_idx * 100 + s_idx),
                )
            manifest.append({
                "gloss": word,
                "label_id": w_idx,
                "video_path": filepath,
                "num_frames": num_frames,
                "split": split,
            })

    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info(f"Generated {len(manifest)} video samples in '{output_dir}', manifest saved.")
    return manifest


# ---------------------------------------------------------------------------
# Week 7: two-hand synthetic benchmark
# ---------------------------------------------------------------------------

# Glosses of the vocabulary that are produced with two hands in citation-form ASL.
TWO_HANDED_GLOSSES = frozenset({
    "want", "stop", "go", "come", "help", "friend", "family",
    "house", "school", "book", "computer", "sad", "more",
})

# How the non-dominant hand moves relative to the dominant hand.
#   mirror:    both hands move with mirror-symmetric horizontal motion
#   alternate: hands move up and down in opposite phase
#   base:      the non-dominant hand stays still and acts as a base
#   converge:  the hands approach and separate again
TWO_HAND_PATTERNS = ("mirror", "alternate", "base", "converge")


def _stable_hash(text: str) -> int:
    """Process-independent string hash (built-in hash() is randomized per process)."""
    return zlib.crc32(text.encode("utf-8"))


def _draw_synthetic_hand(
    frame: np.ndarray,
    wrist: Tuple[int, int],
    curl_phase: float,
    mirror: bool = False,
    scale: float = 1.0,
) -> None:
    """Draws the Week 1 five-finger synthetic hand; mirror=True draws the other chirality."""
    sign = -1.0 if mirror else 1.0
    wrist_x, wrist_y = wrist
    palm_radius = int(28 * scale)
    palm_center = (wrist_x, wrist_y - int(45 * scale))

    cv2.circle(frame, (wrist_x, wrist_y), int(14 * scale), (180, 190, 220), -1)
    cv2.circle(frame, palm_center, palm_radius, (190, 200, 230), -1)

    for angle_deg, length in zip([-55, -25, 0, 25, 50], [55, 75, 82, 74, 60]):
        angle_deg *= sign
        curl_factor = 0.85 + 0.15 * np.sin(curl_phase + np.radians(angle_deg))
        rad = np.radians(angle_deg - 90)
        mcp = (int(palm_center[0] + palm_radius * np.cos(rad)), int(palm_center[1] + palm_radius * np.sin(rad)))
        tip = (int(mcp[0] + length * scale * curl_factor * np.cos(rad)),
               int(mcp[1] + length * scale * curl_factor * np.sin(rad)))
        cv2.line(frame, palm_center, mcp, (160, 175, 215), max(1, int(8 * scale)))
        cv2.line(frame, mcp, tip, (180, 195, 235), max(1, int(7 * scale)))
        cv2.circle(frame, tip, int(8 * scale), (220, 230, 250), -1)


def two_hand_motion(
    gloss: str,
    num_frames: int,
    width: int = 640,
    height: int = 480,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Computes per-frame wrist pixel positions and finger-curl phases of a synthetic sign.
    Gloss-specific parameters come from a stable hash; a per-clip random generator adds
    signer variation (position, size, speed, phase, and hand separation).

    Returns:
        'wrists': (num_frames, 2, 2) pixel positions, NaN for an absent hand.
        'curl_phase': (num_frames, 2) finger-curl phase per hand.
        'scale': hand size factor of this clip.
    """
    rng = np.random.default_rng(seed)
    h = _stable_hash(gloss)
    two_handed = gloss in TWO_HANDED_GLOSSES
    pattern = TWO_HAND_PATTERNS[h % len(TWO_HAND_PATTERNS)]

    scale = rng.uniform(0.9, 1.1)
    speed = rng.uniform(0.92, 1.08)
    phase = rng.uniform(-0.3, 0.3)
    offset = rng.uniform([-25, -20], [25, 20])

    freq = (1.0 + (h % 5) * 0.4) * speed
    progress = np.arange(num_frames) / float(num_frames)
    motion = 2 * np.pi * freq * progress + phase

    if two_handed:
        amp_x = (25 + h % 20) * scale
        amp_y = (25 + (h // 7) % 20) * scale
        separation = (235 + rng.uniform(-15, 15)) * scale
    else:
        amp_x = (70 + h % 40) * scale
        amp_y = (50 + h % 30) * scale
        separation = 0.0

    center_x = width / 2 + offset[0]
    base_y = height * 0.68 + offset[1]
    dx = amp_x * np.sin(motion)
    dy = -amp_y * np.sin(np.pi * progress) + 15 * scale * np.cos(4 * np.pi * progress)

    wrists = np.full((num_frames, 2, 2), np.nan)
    wrists[:, 0, 0] = center_x - separation / 2 + dx
    wrists[:, 0, 1] = base_y + dy
    curl_phase = np.stack([motion, np.full(num_frames, np.nan)], axis=1)

    if two_handed:
        nd_x = np.full(num_frames, center_x + separation / 2)
        nd_y = np.full(num_frames, base_y)
        if pattern == "mirror":
            nd_x, nd_y = nd_x - dx, nd_y + dy
        elif pattern == "alternate":
            nd_x, nd_y = nd_x + dx, nd_y - dy
        elif pattern == "base":
            nd_y = nd_y + 3 * np.sin(2 * np.pi * progress)
        else:  # converge: the hands move inward and back out
            inward = 30 * scale * np.sin(2 * np.pi * progress) ** 2
            wrists[:, 0, 0] = center_x - separation / 2 + inward
            nd_x = nd_x - inward
        wrists[:, 1, 0] = nd_x
        wrists[:, 1, 1] = nd_y
        curl_rate = 0.5 if (h // 3) % 2 else 1.0
        curl_phase[:, 1] = curl_rate * motion + np.pi / 2

    return {"wrists": wrists, "curl_phase": curl_phase, "scale": scale, "pattern": pattern if two_handed else None}


def generate_synthetic_two_hand_video(
    gloss: str,
    output_path: str,
    num_frames: int = 45,
    width: int = 640,
    height: int = 480,
    fps: int = 30,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Renders a synthetic sign with one hand (one-handed glosses) or two hands
    (TWO_HANDED_GLOSSES). The non-dominant hand is drawn mirrored.

    Returns:
        Ground-truth wrist positions of shape (num_frames, 2, 2) in normalized image
        coordinates (x / width, y / height); NaN rows for an absent hand.
    """
    motion = two_hand_motion(gloss, num_frames, width, height, seed)
    wrists = motion["wrists"]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for t in range(num_frames):
        frame = np.ones((height, width, 3), dtype=np.uint8) * 40
        for hand in range(2):
            if np.isnan(wrists[t, hand, 0]):
                continue
            wrist = (int(wrists[t, hand, 0]), int(wrists[t, hand, 1]))
            _draw_synthetic_hand(frame, wrist, motion["curl_phase"][t, hand], mirror=(hand == 1), scale=motion["scale"])
        cv2.putText(frame, f"Sign: {gloss.upper()} (Frame {t+1}/{num_frames})", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 200), 2)
        out.write(frame)
    out.release()

    return wrists / np.array([width, height])


def generate_two_hand_benchmark_dataset(
    vocab: Optional[List[str]] = None,
    samples_per_word: int = 5,
    output_dir: str = "data/raw_two_hand",
) -> List[Dict[str, Any]]:
    """
    Generates the Week 7 two-hand benchmark: the same 30 glosses, clip lengths, and
    60/20/20 split as generate_benchmark_dataset, with a second hand for two-handed
    glosses. Ground-truth wrist trajectories are saved to ground_truth_wrists.npz.
    """
    if vocab is None:
        vocab = load_vocabulary()

    manifest = []
    ground_truth = {}
    logger.info(f"Generating two-hand benchmark for {len(vocab)} words ({samples_per_word} samples/word)...")

    for w_idx, word in enumerate(vocab):
        for s_idx in range(samples_per_word):
            num_frames = int(24 + 18 * np.sin(w_idx + s_idx) + (s_idx * 5))
            num_frames = max(18, min(65, num_frames))
            if s_idx < int(0.6 * samples_per_word):
                split = "train"
            elif s_idx < int(0.8 * samples_per_word):
                split = "val"
            else:
                split = "test"

            filename = f"{word.replace(' ', '_')}_{s_idx:02d}.mp4"
            filepath = os.path.join(output_dir, filename)
            ground_truth[filename] = generate_synthetic_two_hand_video(
                gloss=word, output_path=filepath, num_frames=num_frames, seed=w_idx * 100 + s_idx,
            )
            manifest.append({
                "gloss": word,
                "label_id": w_idx,
                "video_path": filepath,
                "num_frames": num_frames,
                "split": split,
                "two_handed": word in TWO_HANDED_GLOSSES,
            })

    with open(os.path.join(output_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    np.savez_compressed(os.path.join(output_dir, "ground_truth_wrists.npz"), **ground_truth)

    logger.info(f"Generated {len(manifest)} two-hand benchmark clips in '{output_dir}'.")
    return manifest
