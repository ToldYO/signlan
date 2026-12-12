"""
Live sign recognition (Week 9): streaming segmentation and the saved Week 9 models.

SignSegmenter turns a stream of per-frame detections into one clip per sign. A sign starts
when a hand is raised above the rest line and ends when the hands have been down (or out
of view) for a short time. The clip is then classified once, as a whole, with the same
feature code that built the training data. This replaces the earlier demo behaviour of
classifying the last 30 frames on every frame, which never saw a complete sign and
changed its answer continuously.

SignRecognizer loads the models saved by scripts/run_week9_pipeline.py.
"""

import collections
import json
import os
from typing import Any, Dict, List, Optional

import cv2
import joblib
import numpy as np
import torch

from src.body_extractor import L_SHOULDER, NOSE, R_SHOULDER, stack_frames
from src.evaluation import ensemble_probabilities
from src.feature_extraction import extract_trajectory_features_single
from src.preprocessor import WRIST_IDX
from src.sign_features import REST_LINE, build_features


class SignSegmenter:
    """Cuts a stream of detections (src.body_extractor) into one clip per sign."""

    def __init__(
        self,
        start_frames: int = 2,
        end_seconds: float = 0.45,
        max_seconds: float = 6.0,
        pre_roll: int = 3,
        rest_line: float = REST_LINE,
        body_memory: int = 60,
        frame_floor: float = 1.0,
    ):
        """
        Args:
            start_frames: Consecutive frames with a raised hand that start a sign.
            end_seconds: Time without a raised hand that ends a sign.
            max_seconds: A sign is cut off and classified after this long.
            pre_roll: Frames kept from just before the start.
            body_memory: Recent body detections used for the signer's position and size.
            frame_floor: A wrist below this fraction of the frame height also counts as
                down. A webcam user sits close, so the rest line is often below the image;
                0.9 lets a sign end when the hands drop to the bottom edge. 1.0 disables it.
        """
        self.frame_floor = frame_floor
        self.start_frames = start_frames
        self.end_seconds = end_seconds
        self.max_seconds = max_seconds
        self.rest_line = rest_line
        self._bodies = collections.deque(maxlen=body_memory)
        self._pre_roll = collections.deque(maxlen=pre_roll)
        self.reset()

    def reset(self) -> None:
        self.signing = False
        self._frames: List[Dict[str, Any]] = []
        self._times: List[float] = []
        self._raised_run = 0
        self._last_raised = 0.0
        self._pre_roll.clear()

    def body_frame(self):
        """(origin, scale) of the signer from recent frames, or None before a body is seen."""
        if not self._bodies:
            return None
        bodies = np.stack(self._bodies)
        scale = float(np.median(np.linalg.norm(bodies[:, L_SHOULDER] - bodies[:, R_SHOULDER], axis=1)))
        return (np.median(bodies[:, NOSE], axis=0), scale) if scale > 1e-6 else None

    def hands_raised(self, detection: Dict[str, Any]) -> bool:
        frame = self.body_frame()
        if frame is None:
            return False
        origin, scale = frame
        wrist_y = detection["hands"][:, WRIST_IDX, 1]
        drop = (wrist_y - origin[1]) / scale
        return bool(np.any(detection["presence"] & (drop < self.rest_line) & (wrist_y < self.frame_floor)))

    def partial_clip(self, min_frames: int = 8) -> Optional[Dict[str, Any]]:
        """The sign recorded so far, for a running guess while it is still being made."""
        if not self.signing or len(self._frames) < min_frames:
            return None
        duration = self._times[-1] - self._times[0]
        return stack_frames(self._frames, (len(self._frames) - 1) / duration if duration > 0 else 30.0)

    def _finish(self) -> Dict[str, Any]:
        duration = self._times[-1] - self._times[0]
        fps = (len(self._frames) - 1) / duration if duration > 0 else 30.0
        clip = stack_frames(self._frames, fps)
        self.reset()
        return clip

    def update(self, detection: Dict[str, Any], timestamp: float) -> Optional[Dict[str, Any]]:
        """Feeds one frame; returns the finished clip when a sign has just ended, else None."""
        if detection["body_ok"]:
            self._bodies.append(detection["body"])
        raised = self.hands_raised(detection)

        if not self.signing:
            self._raised_run = self._raised_run + 1 if raised else 0
            self._pre_roll.append((detection, timestamp))
            if self._raised_run >= self.start_frames:
                self.signing = True
                self._frames = [d for d, _ in self._pre_roll]
                self._times = [t for _, t in self._pre_roll]
                self._last_raised = timestamp
                self._pre_roll.clear()
            return None

        self._frames.append(detection)
        self._times.append(timestamp)
        if raised:
            self._last_raised = timestamp
        if timestamp - self._last_raised >= self.end_seconds or timestamp - self._times[0] >= self.max_seconds:
            return self._finish()
        return None

    def flush(self) -> Optional[Dict[str, Any]]:
        """Ends a sign that is still in progress (end of a video, or a key press)."""
        return self._finish() if self.signing and len(self._frames) > 1 else None


class SignRecognizer:
    """The Week 9 models. `candidates` lists what can be selected: each model and the ensemble."""

    def __init__(self, model_dir: str = "models/week9"):
        from scripts.run_week9_pipeline import DEEP_MODELS  # architectures with their Week 9 settings

        config_path = os.path.join(model_dir, "best_model.json")
        if not os.path.exists(config_path):
            raise FileNotFoundError(
                f"{config_path} not found. Run: python scripts/download_wlasl_subset.py "
                f"and then python scripts/run_week9_pipeline.py")
        with open(config_path, "r", encoding="utf-8") as handle:
            self.config = json.load(handle)
        self.vocab: List[str] = self.config["vocabulary"]
        self.models, self.temperatures = {}, {}
        for name, entry in self.config["models"].items():
            if entry["path"].endswith(".pth"):
                checkpoint = torch.load(entry["path"], map_location="cpu")
                model = DEEP_MODELS[name](input_dim=checkpoint["input_dim"], num_classes=checkpoint["num_classes"])
                model.load_state_dict(checkpoint["model_state_dict"])
                self.models[name] = model.eval()
                self.temperatures[name] = float(checkpoint.get("temperature", 1.0))
            else:
                try:
                    self.models[name] = joblib.load(entry["path"])
                except Exception as error:  # e.g. a scikit-learn version that cannot read the file
                    print(f"[warning] could not load {name} ({type(error).__name__}: {error}); "
                          f"skipping it. Install the versions in requirements.txt to use it.")
        self.ensemble_members = [m for m in self.config["ensemble_members"] if m in self.models]
        self.candidates = list(self.models) + (["ensemble"] if self.ensemble_members else [])
        self.default = self.config["candidate"] if self.config["candidate"] in self.candidates else self.candidates[0]

    def predict(self, features: np.ndarray, candidate: Optional[str] = None) -> np.ndarray:
        """Class probabilities, (num_classes,), for one (30, 126) feature sequence."""
        candidate = candidate or self.default
        if candidate == "ensemble":
            return ensemble_probabilities([self.predict(features, m)[None] for m in self.ensemble_members])[0]
        model = self.models[candidate]
        if isinstance(model, torch.nn.Module):
            with torch.no_grad():
                logits = model(torch.from_numpy(features[None]).float())
            return torch.softmax(logits / self.temperatures[candidate], dim=1).numpy()[0]
        probabilities = np.zeros(len(self.vocab))
        probabilities[model.classes_] = model.predict_proba(extract_trajectory_features_single(features)[None])[0]
        return probabilities

    def classify(self, clip: Dict[str, Any], candidate: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        Classifies a finished clip. Returns None if it contains no sign, else a dict with the
        word, its index and confidence, and the five most likely words.
        """
        features = build_features(clip)
        if features is None:
            return None
        probabilities = self.predict(features, candidate)
        order = np.argsort(probabilities)[::-1][:5]
        return {"word": self.vocab[order[0]], "index": int(order[0]), "confidence": float(probabilities[order[0]]),
                "top": [(self.vocab[i], float(probabilities[i])) for i in order]}


def replay_video(
    video_path: str, extractor, recognizer: SignRecognizer,
    frame_start: int = 1, frame_end: int = -1, candidate: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Runs a video file through the live demo path (frame-by-frame detection, SignSegmenter,
    SignRecognizer) and returns the signs it recognized, in order.
    """
    capture = cv2.VideoCapture(video_path)
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    extractor.reset()
    segmenter = SignSegmenter()
    signs, index = [], 0
    while True:
        index += 1
        if frame_end != -1 and index > frame_end:
            break
        ok, frame = capture.read()
        if not ok:
            break
        if index < frame_start:
            continue
        clip = segmenter.update(extractor.detect(frame), index / fps)
        if clip is not None:
            signs.append(recognizer.classify(clip, candidate))
    capture.release()
    clip = segmenter.flush()
    if clip is not None:
        signs.append(recognizer.classify(clip, candidate))
    return [sign for sign in signs if sign is not None]
