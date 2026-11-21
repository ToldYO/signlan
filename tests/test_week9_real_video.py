"""Tests for Week 9 body-anchored features, sign segmentation, live recognition, and signer splits."""
import json
import os
import sys
import tempfile
import unittest
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.body_extractor import L_SHOULDER, L_WRIST, NOSE, R_SHOULDER, R_WRIST, assign_hands_to_body, stack_frames
from src.live_recognizer import SignRecognizer, SignSegmenter
from src.models import TemporalConvNet
from src.sign_features import (
    REST_LINE, SignAugmentation, body_frame, build_features, fill_short_gaps, mirror_sequence, sign_bounds,
)
from scripts.run_week9_pipeline import CANDIDATES, DEEP_MODELS, group_folds, stratified_folds

NOSE_XY = np.array([0.8, 0.3])
SHOULDER_WIDTH = 0.3


def make_body():
    body = np.zeros((7, 2), dtype=np.float32)
    body[NOSE] = NOSE_XY
    body[L_SHOULDER] = NOSE_XY + [SHOULDER_WIDTH / 2, 0.2]   # signer's left is on the image right
    body[R_SHOULDER] = NOSE_XY + [-SHOULDER_WIDTH / 2, 0.2]
    body[L_WRIST] = NOSE_XY + [0.2, 0.6]
    body[R_WRIST] = NOSE_XY + [-0.2, 0.6]
    return body


def make_hand(wrist_xy, seed=0):
    """A (21, 3) hand with its wrist at wrist_xy and a wrist-to-middle-MCP distance of 0.08."""
    rng = np.random.default_rng(seed)
    hand = rng.uniform(-0.04, 0.04, size=(21, 3))
    hand[0] = 0.0
    hand[9] = [0.0, -0.08, 0.0]
    hand[:, :2] += wrist_xy
    return hand.astype(np.float32)


def make_clip(T=60, start=15, end=45, fps=30.0):
    """The signer's right hand is raised from frame `start` to `end` and moves sideways."""
    frames = []
    for t in range(T):
        hands = np.zeros((2, 21, 3), dtype=np.float32)
        presence = np.zeros(2, dtype=bool)
        if start <= t <= end:
            hands[0] = make_hand(NOSE_XY + [-0.2 + 0.1 * np.sin(t / 5.0), 0.25])
            presence[0] = True
        frames.append({"hands": hands, "presence": presence, "body": make_body(), "body_ok": True, "aspect": 4 / 3})
    return stack_frames(frames, fps)


def mirror_clip(clip):
    """The same clip as signed by a left-handed signer."""
    out = {key: np.array(value, copy=True) for key, value in clip.items()}
    out["hands"] = clip["hands"][:, ::-1].copy()
    out["presence"] = clip["presence"][:, ::-1].copy()
    out["hands"][..., 0] = np.where(out["presence"][:, :, None], 2 * NOSE_XY[0] - out["hands"][..., 0], 0.0)
    out["body"][..., 0] = 2 * NOSE_XY[0] - clip["body"][..., 0]
    out["body"][:, [L_SHOULDER, R_SHOULDER]] = out["body"][:, [R_SHOULDER, L_SHOULDER]]
    out["body"][:, [L_WRIST, R_WRIST]] = out["body"][:, [R_WRIST, L_WRIST]]
    return out


class TestHandAssignment(unittest.TestCase):
    def test_hands_go_to_nearest_pose_wrist(self):
        body = make_body()
        right, left = body[R_WRIST] + 0.01, body[L_WRIST] - 0.01
        self.assertEqual(assign_hands_to_body([left, right], ["Left", "Left"], body), [1, 0])
        self.assertEqual(assign_hands_to_body([right], ["Right"], body), [0])  # position beats the label
        self.assertEqual(assign_hands_to_body([left], ["Left"], body), [1])

    def test_ambiguous_single_hand_uses_label(self):
        body = make_body()
        middle = (body[L_WRIST] + body[R_WRIST]) / 2
        self.assertEqual(assign_hands_to_body([middle], ["Left"], body), [0])   # "Left" = signer's right
        self.assertEqual(assign_hands_to_body([middle], ["Right"], body), [1])

    def test_without_body_uses_labels_then_position(self):
        a, b = np.array([0.3, 0.5]), np.array([0.7, 0.5])
        self.assertEqual(assign_hands_to_body([a, b], ["Right", "Left"], None), [1, 0])
        self.assertEqual(assign_hands_to_body([b, a], ["Left", "Left"], None), [1, 0])
        self.assertEqual(assign_hands_to_body([], [], None), [])


class TestSignFeatures(unittest.TestCase):
    def test_body_frame_is_median_nose_and_shoulder_width(self):
        clip = make_clip()
        clip["body"][3, NOSE] = [5.0, 5.0]  # one bad detection does not move the frame
        origin, scale = body_frame(clip)
        np.testing.assert_allclose(origin, NOSE_XY, atol=1e-6)
        self.assertAlmostEqual(scale, SHOULDER_WIDTH, places=5)
        clip["body_ok"][:] = False
        self.assertIsNone(body_frame(clip))
        self.assertIsNone(build_features(clip))

    def test_sign_bounds_takes_longest_stretch_and_bridges_gaps(self):
        active = np.zeros(50, dtype=bool)
        active[[2, 3]] = True                      # a short false start
        active[20:40] = True
        active[28:31] = False                      # a detector dropout inside the sign
        self.assertEqual(sign_bounds(active, max_gap=5), (20, 39))
        self.assertEqual(sign_bounds(active, max_gap=30), (2, 39))
        self.assertIsNone(sign_bounds(np.zeros(10, dtype=bool), max_gap=5))

    def test_fill_short_gaps_interpolates_only_short_interior_gaps(self):
        hands = np.zeros((12, 21, 3))
        hands[:, :, 0] = np.arange(12)[:, None]
        present = np.ones(12, dtype=bool)
        present[[0, 3, 4, 7, 8, 9, 10]] = False
        raw = np.where(present[:, None, None], hands, 0.0)
        filled, mask = fill_short_gaps(raw, present, max_gap=2)
        self.assertTrue(mask[3] and mask[4])
        np.testing.assert_allclose(filled[3:5, 0, 0], [3.0, 4.0])
        self.assertFalse(mask[0] or mask[8])       # clip start and the 4-frame gap stay absent

    def test_layout_position_and_presence(self):
        features = build_features(make_clip())
        self.assertEqual(features.shape, (30, 126))
        hands = features.reshape(30, 2, 21, 3)
        self.assertTrue(np.all(hands[:, 1] == 0))                       # the left hand never appears
        np.testing.assert_allclose(hands[:, 0, 0, 2], 1.0)              # presence flag
        np.testing.assert_allclose(hands[:, 0, 0, 1], 0.25 / SHOULDER_WIDTH, atol=1e-4)  # below the nose
        self.assertTrue(np.all(hands[:, 0, 0, 0] < 0))                  # on the signer's right side
        np.testing.assert_allclose(np.linalg.norm(hands[:, 0, 9], axis=1), 1.0, atol=1e-4)  # hand-size scaled

    def test_invariant_to_position_and_distance_of_the_signer(self):
        clip = make_clip()
        moved = {key: np.array(value, copy=True) for key, value in clip.items()}
        present = clip["presence"][:, :, None, None]
        moved["hands"] = np.where(present, clip["hands"] * 1.6 + np.array([0.11, -0.07, 0.0]), 0.0).astype(np.float32)
        moved["body"] = clip["body"] * 1.6 + np.array([0.11, -0.07])
        np.testing.assert_allclose(build_features(clip), build_features(moved), atol=1e-4)

    def test_left_handed_signer_is_mirrored_to_the_same_features(self):
        clip = make_clip()
        np.testing.assert_allclose(build_features(clip), build_features(mirror_clip(clip)), atol=1e-4)
        raw_left = build_features(mirror_clip(clip), canonical_hand=False).reshape(30, 2, 21, 3)
        self.assertTrue(np.all(raw_left[:, 0] == 0))

    def test_hands_below_rest_line_are_not_a_sign(self):
        clip = make_clip()
        clip["hands"][..., 1] += np.where(clip["presence"][:, :, None], (REST_LINE + 0.2) * SHOULDER_WIDTH, 0.0)
        self.assertIsNone(build_features(clip))

    def test_sign_is_cut_out_of_the_clip(self):
        """Resting frames before and after the sign do not change the features."""
        np.testing.assert_allclose(build_features(make_clip(T=60, start=15, end=45)),
                                   build_features(make_clip(T=90, start=15, end=45)), atol=1e-5)

    def test_mirror_sequence_is_an_involution(self):
        features = build_features(make_clip())
        np.testing.assert_allclose(mirror_sequence(mirror_sequence(features)), features)


class TestSignAugmentation(unittest.TestCase):
    def test_keeps_shape_absent_hand_and_presence_flag(self):
        features = build_features(make_clip())
        np.random.seed(0)
        out = SignAugmentation()(features)
        self.assertEqual(out.shape, features.shape)
        self.assertEqual(out.dtype, np.float32)
        hands = out.reshape(30, 2, 21, 3)
        self.assertTrue(np.all(hands[:, 1] == 0))
        np.testing.assert_allclose(hands[:, 0, 0, 2], 1.0)
        self.assertFalse(np.allclose(out, features))
        # The sign stays where it was on the body, up to the configured shift and scale.
        self.assertLess(np.abs(hands[:, 0, 0, :2] - features.reshape(30, 2, 21, 3)[:, 0, 0, :2]).max(), 0.6)


class TestSignSegmenter(unittest.TestCase):
    def stream(self, clip, segmenter):
        clips = []
        for t in range(len(clip["presence"])):
            detection = {"hands": clip["hands"][t], "presence": clip["presence"][t], "body": clip["body"][t],
                         "body_ok": bool(clip["body_ok"][t]), "aspect": clip["aspect"]}
            finished = segmenter.update(detection, t / clip["fps"])
            if finished is not None:
                clips.append(finished)
        return clips

    def test_one_clip_per_sign_matching_offline_features(self):
        clip = make_clip(T=90, start=20, end=50)
        segmenter = SignSegmenter()
        clips = self.stream(clip, segmenter)
        self.assertEqual(len(clips), 1)
        self.assertFalse(segmenter.signing)
        np.testing.assert_allclose(build_features(clips[0]), build_features(clip), atol=1e-4)
        self.assertAlmostEqual(clips[0]["fps"], 30.0, delta=0.5)

    def test_two_signs_and_flush(self):
        first, second = make_clip(T=60, start=10, end=30), make_clip(T=50, start=10, end=49)
        clip = {key: np.concatenate([first[key], second[key]]) if isinstance(first[key], np.ndarray) else first[key]
                for key in first}
        segmenter = SignSegmenter()
        self.assertEqual(len(self.stream(clip, segmenter)), 1)   # the second sign is still going on
        self.assertTrue(segmenter.signing)
        self.assertIsNotNone(segmenter.flush())
        self.assertFalse(segmenter.signing)

    def test_no_sign_without_body_or_raised_hand(self):
        clip = make_clip()
        clip["body_ok"][:] = False
        self.assertEqual(self.stream(clip, SignSegmenter()), [])
        clip = make_clip()
        clip["presence"][:] = False
        self.assertEqual(self.stream(clip, SignSegmenter()), [])


class TestSplits(unittest.TestCase):
    def test_group_folds_never_split_a_signer(self):
        rng = np.random.default_rng(0)
        signers = rng.integers(0, 12, size=150)
        fold_of = group_folds(signers, 5, seed=1)
        for signer in np.unique(signers):
            self.assertEqual(len(np.unique(fold_of[signers == signer])), 1)
        self.assertEqual(set(fold_of), set(range(5)))

    def test_stratified_folds_allow_small_classes(self):
        labels = np.array([0] * 10 + [1] * 2 + [2])
        fold_of = stratified_folds(labels, 5, seed=0)
        self.assertEqual(sorted(np.bincount(fold_of[labels == 0], minlength=5)), [2, 2, 2, 2, 2])
        self.assertEqual(len(np.unique(fold_of[labels == 1])), 2)

    def test_candidates_are_the_single_models_and_the_ensemble(self):
        self.assertEqual(CANDIDATES[-1], "ensemble")
        self.assertEqual(len(CANDIDATES), len(DEEP_MODELS) + 3)


class TestSignRecognizer(unittest.TestCase):
    def test_loads_saved_models_and_classifies_a_clip(self):
        vocab = ["hello", "yes", "no"]
        with tempfile.TemporaryDirectory() as tmp:
            torch.manual_seed(0)
            models = {}
            for name, temperature in (("tcn", 2.0), ("bigru", 1.0)):
                path = os.path.join(tmp, f"{name}.pth")
                model = DEEP_MODELS[name](input_dim=126, num_classes=3)
                torch.save({"model_state_dict": model.state_dict(), "input_dim": 126, "num_classes": 3,
                            "temperature": temperature}, path)
                models[name] = {"path": path, "temperature": temperature}
            with open(os.path.join(tmp, "best_model.json"), "w", encoding="utf-8") as handle:
                json.dump({"candidate": "ensemble", "vocabulary": vocab, "models": models,
                           "ensemble_members": ["tcn", "bigru"]}, handle)
            recognizer = SignRecognizer(tmp)
            self.assertEqual(recognizer.candidates, ["tcn", "bigru", "ensemble"])
            self.assertEqual(recognizer.default, "ensemble")
            features = build_features(make_clip())
            single = [recognizer.predict(features, name) for name in ("tcn", "bigru")]
            np.testing.assert_allclose(recognizer.predict(features), np.mean(single, axis=0), atol=1e-6)
            result = recognizer.classify(make_clip())
            self.assertIn(result["word"], vocab)
            self.assertAlmostEqual(sum(score for _, score in result["top"]), 1.0, places=5)
            empty = make_clip()
            empty["presence"][:] = False
            self.assertIsNone(recognizer.classify(empty))

    def test_missing_models_explain_how_to_create_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError) as context:
                SignRecognizer(tmp)
            self.assertIn("run_week9_pipeline.py", str(context.exception))


if __name__ == "__main__":
    unittest.main()
