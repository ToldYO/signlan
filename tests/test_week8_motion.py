"""Tests for Week 8 global wrist trajectory, motion stream, per-joint graph models, and fusion."""
import os
import sys
import tempfile
import unittest
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.dataset import ASLKeypointAugmentation
from src.export import ONNXRuntimeClassifier, export_onnx_model
from src.models import AdaptiveMotionSTGCNClassifier, STGCNClassifier, TemporalConvNet
from src.preprocessor import (
    encode_global_wrist_trajectory, motion_channels, motion_stream, normalize_spatial_coordinates,
    preprocess_sequence,
)
from scripts.run_week8_pipeline import (
    DEEP_MODELS, STREAMS, candidate_components, candidate_names, fuse_candidates, stream_models,
)


def moving_hands(T=20, seed=0):
    """Raw (T, 126) two-hand trajectory whose dominant wrist follows a circle."""
    rng = np.random.default_rng(seed)
    hands = rng.uniform(0.0, 0.05, size=(T, 2, 21, 3)).astype(np.float64)
    hands[:, :, 9, 1] -= 0.1  # middle MCP above the wrist: hand size ~0.1
    angle = np.linspace(0, 2 * np.pi, T)
    hands[:, 0, :, 0] += 0.4 + 0.2 * np.cos(angle)[:, None]
    hands[:, 0, :, 1] += 0.5 + 0.1 * np.sin(angle)[:, None]
    hands[:, 1, :, 0] += 0.7
    hands[:, 1, :, 1] += 0.5
    return hands.reshape(T, -1)


class TestGlobalWristTrajectory(unittest.TestCase):
    def test_wrist_slot_holds_centered_trajectory(self):
        raw = moving_hands()
        out = preprocess_sequence(raw, 20, num_hands=2, global_motion=True)
        wrist = out.reshape(20, 2, 21, 3)[:, 0, 0]
        self.assertTrue(np.allclose(wrist.mean(axis=0), 0.0, atol=1e-5))
        self.assertGreater(np.ptp(wrist[:, 0]), 1.0)  # the motion is about 4 hand sizes wide

    def test_off_by_default_keeps_week7_output(self):
        raw = moving_hands()
        np.testing.assert_allclose(preprocess_sequence(raw, 30, num_hands=2),
                                   preprocess_sequence(raw, 30, num_hands=2, global_motion=False))
        wrist = preprocess_sequence(raw, 30, num_hands=2).reshape(30, 2, 21, 3)[:, 0, 0]
        self.assertTrue(np.all(wrist == 0))

    def test_translation_and_scale_invariance(self):
        raw = moving_hands()
        moved = raw.reshape(20, 42, 3) * 1.7 + np.array([0.13, -0.08, 0.02])
        a = preprocess_sequence(raw, 30, num_hands=2, global_motion=True)
        b = preprocess_sequence(moved.reshape(20, -1), 30, num_hands=2, global_motion=True)
        self.assertLess(np.abs(a - b).max(), 1e-4)

    def test_absent_dominant_frames_stay_zero(self):
        raw = moving_hands()
        raw.reshape(20, 2, 21, 3)[5:8, 0] = 0.0
        encoded = encode_global_wrist_trajectory(raw, normalize_spatial_coordinates(raw, 2), num_hands=2)
        hands = encoded.reshape(20, 2, 21, 3)
        self.assertTrue(np.all(hands[5:8, 0] == 0))
        self.assertTrue(np.allclose(hands[[*range(5), *range(8, 20)], 0, 0].mean(axis=0), 0.0, atol=1e-6))

    def test_hand_never_seen_is_unchanged(self):
        normalized = np.zeros((10, 63))
        np.testing.assert_array_equal(encode_global_wrist_trajectory(normalized, normalized), normalized)

    def test_one_hand_input(self):
        raw = moving_hands()[:, :63]
        out = preprocess_sequence(raw, 30, num_hands=1, global_motion=True)
        self.assertEqual(out.shape, (30, 63))
        self.assertGreater(np.abs(out[:, :3]).max(), 0.5)


class TestMotionStream(unittest.TestCase):
    def test_channels(self):
        self.assertEqual(motion_channels(63), [0, 1, 2])
        self.assertEqual(motion_channels(126), [0, 1, 2, 63, 64, 65])
        with self.assertRaises(ValueError):
            motion_channels(10)

    def test_selects_wrist_trajectory_and_displacement(self):
        seq = preprocess_sequence(moving_hands(), 30, num_hands=2, global_motion=True)
        motion = motion_stream(seq)
        self.assertEqual(motion.shape, (30, 6))
        hands = seq.reshape(30, 2, 21, 3)
        np.testing.assert_array_equal(motion[:, :3], hands[:, 0, 0])
        np.testing.assert_array_equal(motion[:, 3:], hands[:, 1, 0])

    def test_jitter_only_augmentation_keeps_amplitude(self):
        seq = motion_stream(preprocess_sequence(moving_hands(), 30, num_hands=2, global_motion=True))
        augmenter = ASLKeypointAugmentation(enable_scale=False, enable_rotation=False)
        np.random.seed(0)
        augmented = augmenter(seq)
        self.assertLess(np.abs(augmented - seq).max(), 0.06)


class TestJointTemporalGraphModels(unittest.TestCase):
    def test_shapes_and_gradients(self):
        for model_class in (STGCNClassifier, AdaptiveMotionSTGCNClassifier):
            for dim in (63, 126):
                model = model_class(input_dim=dim, num_classes=7, hidden_dim=16, joint_temporal=True)
                x = torch.randn(3, 30, dim, requires_grad=True)
                logits = model(x)
                self.assertEqual(tuple(logits.shape), (3, 7))
                logits.sum().backward()
                self.assertIsNotNone(x.grad)

    def test_temporal_order_matters_per_joint(self):
        torch.manual_seed(0)
        model = STGCNClassifier(input_dim=63, num_classes=5, hidden_dim=16, joint_temporal=True).eval()
        x = torch.randn(1, 30, 63)
        with torch.no_grad():
            self.assertFalse(torch.allclose(model(x), model(x.flip(1)), atol=1e-6))

    def test_default_keeps_old_architecture(self):
        state = STGCNClassifier(input_dim=63, num_classes=5).state_dict()
        self.assertEqual(state["temporal.0.weight"].dim(), 3)  # Conv1d: Week 4-7 checkpoints still load
        state = STGCNClassifier(input_dim=63, num_classes=5, joint_temporal=True).state_dict()
        self.assertEqual(state["temporal.0.weight"].dim(), 4)

    def test_onnx_export_matches_pytorch(self):
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            self.skipTest("onnxruntime not installed")
        model = AdaptiveMotionSTGCNClassifier(input_dim=126, num_classes=5, hidden_dim=16, joint_temporal=True).eval()
        x = np.random.default_rng(0).normal(size=(2, 30, 126)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            runtime = ONNXRuntimeClassifier(export_onnx_model(model, os.path.join(tmp, "m.onnx"), 126))
            with torch.no_grad():
                expected = model(torch.from_numpy(x)).numpy()
            self.assertLess(np.abs(runtime.predict(x) - expected).max(), 1e-4)


class TestTwoStreamCandidates(unittest.TestCase):
    def test_graph_models_only_on_full_stream(self):
        self.assertIn("stgcn", stream_models("full"))
        self.assertNotIn("stgcn", stream_models("motion"))
        self.assertTrue(all(m in DEEP_MODELS or m in ("random_forest", "svc") for m in stream_models("motion")))

    def test_fusion_averages_streams(self):
        rng = np.random.default_rng(0)
        outputs = {f"{m}/{s}": rng.dirichlet(np.ones(4), size=3) for s in STREAMS for m in stream_models(s)}
        fuse_candidates(outputs)
        self.assertEqual(set(outputs), set(candidate_names()))
        np.testing.assert_allclose(outputs["tcn/two_stream"], (outputs["tcn/full"] + outputs["tcn/motion"]) / 2)
        for name in candidate_names():
            np.testing.assert_allclose(outputs[name].sum(axis=1), 1.0)
            members = candidate_components(name)
            np.testing.assert_allclose(outputs[name], np.mean([outputs[m] for m in members], axis=0))

    def test_tcn_accepts_motion_stream(self):
        model = TemporalConvNet(input_dim=6, num_classes=30).eval()
        with torch.no_grad():
            self.assertEqual(tuple(model(torch.randn(2, 30, 6)).shape), (2, 30))


if __name__ == "__main__":
    unittest.main()
