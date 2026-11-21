"""Tests for Week 7 two-hand slot assignment, interpolation, encoding, data, and models."""
import os
import sys
import tempfile
import unittest
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data_ingestion import TWO_HANDED_GLOSSES, generate_synthetic_two_hand_video, two_hand_motion
from src.dataset import ASLKeypointAugmentation, create_dataloaders
from src.keypoint_extractor import MediaPipeKeypointExtractor, assign_hand_slots
from src.models import (AdaptiveMotionSTGCNClassifier, BiGRUClassifier, STGCNClassifier,
                        TemporalConvNet, TransformerClassifier)
from src.preprocessor import encode_inter_hand_displacement, normalize_spatial_coordinates, preprocess_sequence


def random_hands(T=12, seed=0):
    """Raw (T, 126) two-hand trajectory with distinct wrist positions."""
    rng = np.random.default_rng(seed)
    hands = rng.uniform(0.0, 0.1, size=(T, 2, 21, 3)).astype(np.float32)
    hands[:, 0, :, 0] += 0.3
    hands[:, 1, :, 0] += 0.6
    return hands.reshape(T, -1)


class TestSlotAssignment(unittest.TestCase):
    def test_distinct_labels_use_handedness(self):
        wrists = [np.array([0.7, 0.5]), np.array([0.3, 0.5])]
        self.assertEqual(assign_hand_slots(wrists, ["Right", "Left"], [None, None]), [1, 0])

    def test_identical_labels_fall_back_to_image_position(self):
        wrists = [np.array([0.7, 0.5]), np.array([0.3, 0.5])]
        self.assertEqual(assign_hand_slots(wrists, ["Right", "Right"], [None, None]), [1, 0])

    def test_tracking_keeps_slots_when_detection_order_swaps(self):
        last = [np.array([0.3, 0.5]), np.array([0.7, 0.5])]
        swapped = [np.array([0.72, 0.5]), np.array([0.31, 0.5])]
        self.assertEqual(assign_hand_slots(swapped, ["Right", "Right"], last), [1, 0])

    def test_single_hand_without_history_is_dominant(self):
        self.assertEqual(assign_hand_slots([np.array([0.8, 0.5])], ["Right"], [None, None]), [0])

    def test_single_hand_continues_nearest_track(self):
        last = [np.array([0.3, 0.5]), np.array([0.7, 0.5])]
        self.assertEqual(assign_hand_slots([np.array([0.68, 0.5])], ["Left"], last), [1])

    def test_new_second_hand_opens_free_slot(self):
        last = [np.array([0.3, 0.5]), None]
        wrists = [np.array([0.7, 0.5]), np.array([0.32, 0.5])]
        self.assertEqual(assign_hand_slots(wrists, ["Right", "Right"], last), [1, 0])

    def test_rejects_too_many_detections(self):
        with self.assertRaises(ValueError):
            assign_hand_slots([np.zeros(2)] * 3, ["Left"] * 3, [None, None])


class TestPerHandInterpolation(unittest.TestCase):
    def test_hands_are_interpolated_independently(self):
        T = 5
        per_hand = np.zeros((T, 2, 63), dtype=np.float32)
        per_hand[:, 0] = np.arange(T)[:, None]
        per_hand[0, 1], per_hand[4, 1] = 10.0, 20.0
        presence = np.array([[1, 1], [1, 0], [1, 0], [1, 0], [1, 1]], dtype=bool)
        second = MediaPipeKeypointExtractor.interpolate_missing_frames(
            list(per_hand[:, 1]), presence[:, 1], num_hands=1, warn_if_empty=False)
        np.testing.assert_allclose(second[:, 0], [10.0, 12.5, 15.0, 17.5, 20.0])

    def test_never_seen_hand_stays_zero(self):
        out = MediaPipeKeypointExtractor.interpolate_missing_frames(
            [np.ones(63)] * 4, np.zeros(4, dtype=bool), num_hands=1, warn_if_empty=False)
        self.assertTrue(np.all(out == 0))


class TestInterHandEncoding(unittest.TestCase):
    def test_encodes_scaled_wrist_displacement(self):
        raw = random_hands()
        normalized = normalize_spatial_coordinates(raw, num_hands=2)
        encoded = encode_inter_hand_displacement(raw, normalized).reshape(-1, 2, 21, 3)
        hands = raw.reshape(-1, 2, 21, 3)
        scale = np.linalg.norm(hands[:, 0, 9] - hands[:, 0, 0], axis=1, keepdims=True)
        np.testing.assert_allclose(encoded[:, 1, 0], (hands[:, 1, 0] - hands[:, 0, 0]) / scale, rtol=1e-5)
        # Every other landmark keeps its per-hand normalization.
        np.testing.assert_array_equal(encoded[:, :, 1:], normalized.reshape(-1, 2, 21, 3)[:, :, 1:])

    def test_encoding_is_translation_and_scale_invariant(self):
        raw = random_hands()
        moved = raw.reshape(-1, 42, 3) * 1.7 + np.array([0.2, -0.1, 0.05], dtype=np.float32)
        a = preprocess_sequence(raw, 30, num_hands=2)
        b = preprocess_sequence(moved.reshape(len(raw), -1), 30, num_hands=2)
        np.testing.assert_allclose(a, b, atol=1e-4)

    def test_absent_hand_stays_zero(self):
        raw = random_hands()
        raw[:, 63:] = 0.0
        out = preprocess_sequence(raw, 30, num_hands=2)
        self.assertEqual(out.shape, (30, 126))
        self.assertTrue(np.all(out[:, 63:] == 0))

    def test_relative_and_independent_variants_differ_only_in_second_wrist(self):
        raw = random_hands()
        rel = preprocess_sequence(raw, 30, num_hands=2, inter_hand=True).reshape(30, 2, 21, 3)
        ind = preprocess_sequence(raw, 30, num_hands=2, inter_hand=False).reshape(30, 2, 21, 3)
        self.assertTrue(np.all(ind[:, 1, 0] == 0))
        rel[:, 1, 0] = 0
        np.testing.assert_allclose(rel, ind, atol=1e-6)

    def test_single_hand_pipeline_is_unchanged(self):
        raw = random_hands()[:, :63]
        np.testing.assert_allclose(
            preprocess_sequence(raw, 30, num_hands=1),
            preprocess_sequence(raw, 30, num_hands=1, inter_hand=False))


class TestTwoHandDataPipeline(unittest.TestCase):
    def test_augmentation_keeps_absent_hand_zero(self):
        np.random.seed(0)
        sample = np.random.randn(30, 126).astype(np.float32)
        sample[:, 63:] = 0
        out = ASLKeypointAugmentation()(sample)
        self.assertTrue(np.all(out[:, 63:] == 0))
        self.assertFalse(np.allclose(out[:, :63], sample[:, :63]))

    def test_dataloader_accepts_preprocessed_two_hand_sequences(self):
        sequences = [preprocess_sequence(random_hands(seed=i), 30, num_hands=2) for i in range(6)]
        loaders = create_dataloaders((sequences, [0, 1, 2] * 2), (sequences[:3], [0, 1, 2]),
                                     batch_size=4, num_hands=2, is_preprocessed=True)
        batch, _ = next(iter(loaders["val"]))
        self.assertEqual(tuple(batch.shape), (3, 30, 126))
        np.testing.assert_allclose(batch[0].numpy(), sequences[0])

    def test_motion_has_second_hand_only_for_two_handed_glosses(self):
        self.assertTrue(np.isnan(two_hand_motion("hello", 30, seed=0)["wrists"][:, 1]).all())
        wrists = two_hand_motion("book", 30, seed=0)["wrists"]
        self.assertFalse(np.isnan(wrists).any())
        self.assertTrue(np.all(wrists[:, 0, 0] < wrists[:, 1, 0]))  # dominant hand on image left
        self.assertIn("book", TWO_HANDED_GLOSSES)

    def test_motion_is_deterministic_and_varies_between_clips(self):
        a = two_hand_motion("house", 30, seed=1)["wrists"]
        np.testing.assert_array_equal(a, two_hand_motion("house", 30, seed=1)["wrists"])
        self.assertFalse(np.allclose(a, two_hand_motion("house", 30, seed=2)["wrists"]))

    def test_rendered_video_returns_normalized_ground_truth(self):
        with tempfile.TemporaryDirectory() as tmp:
            gt = generate_synthetic_two_hand_video("more", os.path.join(tmp, "more.mp4"), num_frames=10, seed=0)
            self.assertTrue(os.path.getsize(os.path.join(tmp, "more.mp4")) > 0)
        self.assertEqual(gt.shape, (10, 2, 2))
        self.assertTrue(np.all((gt > 0) & (gt < 1)))


class TestTwoHandModels(unittest.TestCase):
    def test_all_deep_models_accept_126_features(self):
        x = torch.randn(2, 30, 126)
        for model_class in (BiGRUClassifier, TemporalConvNet, STGCNClassifier,
                            TransformerClassifier, AdaptiveMotionSTGCNClassifier):
            model = model_class(input_dim=126, num_classes=30).eval()
            with torch.no_grad():
                self.assertEqual(tuple(model(x).shape), (2, 30), model_class.__name__)


if __name__ == "__main__":
    unittest.main()
