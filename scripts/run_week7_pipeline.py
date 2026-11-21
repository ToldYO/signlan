"""
Week 7: two-hand recognition.

1. Generates the two-hand synthetic benchmark (data/raw_two_hand) with ground-truth wrists.
2. Extracts keypoints with a one-hand detector (Week 1-6 pipeline) and a two-hand detector,
   and measures hand detection rates, slot-assignment accuracy, and MediaPipe latency.
3. Runs the Week 6 repeated stratified cross-validation on four input representations:
     one_hand_detector   63-D, MediaPipe num_hands=1 (Week 1-6 pipeline)
     dominant_slot       63-D, dominant hand slot of the two-hand tracker
     two_hand            126-D, both hands normalized independently
     two_hand_relative   126-D, plus the inter-hand wrist displacement
4. Trains final two-hand models on the fixed split for the webcam demo and benchmarks
   their ONNX Runtime latency against the 63-D models.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

if sys.platform == "win32":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.baselines import ASLBaselineBenchmarks
from src.data_ingestion import TWO_HANDED_GLOSSES, generate_two_hand_benchmark_dataset, load_vocabulary
from src.dataset import create_dataloaders
from src.evaluation import classification_metrics, mcnemar_exact
from src.export import ONNXRuntimeClassifier, compare_with_pytorch, export_onnx_model
from src.feature_extraction import extract_trajectory_features_batch
from src.keypoint_extractor import MediaPipeKeypointExtractor
from src.models import count_parameters
from src.preprocessor import preprocess_sequence
from src.profiler import profile_model_latency
from src.trainer import ASLModelTrainer
from scripts.run_week6_pipeline import DEEP_MODELS, ENSEMBLE, cross_validate

DATA_DIR = "data/raw_two_hand"
CACHE_FILE = "data/processed/cached_trajectories_two_hand.npz"
MODEL_DIR = Path("models/week7")
VARIANTS = ("one_hand_detector", "dominant_slot", "two_hand", "two_hand_relative")
EXTRACTORS = {  # cache key -> (num_hands, slot_strategy)
    "one_hand": (1, "tracking"),
    "two_hand": (2, "tracking"),
    "two_hand_detection_order": (2, "detection_order"),
}


def load_or_generate_manifest() -> List[Dict]:
    manifest_path = os.path.join(DATA_DIR, "manifest.json")
    if os.path.exists(manifest_path) and os.path.exists(os.path.join(DATA_DIR, "ground_truth_wrists.npz")):
        with open(manifest_path, encoding="utf-8") as handle:
            return json.load(handle)
    return generate_two_hand_benchmark_dataset(vocab=load_vocabulary("config/vocabulary.json"), output_dir=DATA_DIR)


def load_or_extract(manifest: List[Dict]) -> Dict[str, Dict]:
    """Extracts every clip with every extractor configuration; results are cached."""
    if os.path.exists(CACHE_FILE):
        data = np.load(CACHE_FILE, allow_pickle=True)
        return data["extractions"].item()

    extractions = {}
    for key, (num_hands, strategy) in EXTRACTORS.items():
        extractor = MediaPipeKeypointExtractor(num_hands=num_hands, slot_strategy=strategy)
        trajectories, presence, total_time, total_frames = [], [], 0.0, 0
        for item in manifest:
            start = time.perf_counter()
            result = extractor.extract_from_video(item["video_path"])
            total_time += time.perf_counter() - start
            total_frames += result["original_frame_count"]
            trajectories.append(result["trajectory"])
            presence.append(result["hand_presence"])
        extractor.close()
        extractions[key] = {
            "trajectories": trajectories,
            "presence": presence,
            "ms_per_frame": 1000.0 * total_time / total_frames,
        }
        print(f"Extracted {len(manifest)} clips with {key}: {extractions[key]['ms_per_frame']:.2f} ms/frame")

    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
    np.savez_compressed(CACHE_FILE, extractions=np.array(extractions, dtype=object))
    return extractions


def slot_accuracy(trajectories, presence, ground_truth, manifest, num_hands) -> Dict[str, float]:
    """
    Compares extracted wrists against the ground-truth wrists of two-handed clips.
    slot_accuracy: frames with both hands detected where slot 0 is nearer the true
    dominant wrist than the true non-dominant wrist. slot_swaps: frames where this
    identity changes relative to the previous such frame.
    """
    correct = total = swaps = dominant_frames = dominant_total = 0
    for traj, pres, item in zip(trajectories, presence, manifest):
        if not item["two_handed"]:
            continue
        gt = ground_truth[Path(item["video_path"]).name]
        wrists = traj.reshape(len(traj), num_hands, 21, 3)[:, :, 0, :2]
        previous = None
        for t in range(len(traj)):
            if pres[t, 0]:
                # Is the slot-0 hand the true dominant hand? (Also used for num_hands=1.)
                is_dominant = np.linalg.norm(wrists[t, 0] - gt[t, 0]) < np.linalg.norm(wrists[t, 0] - gt[t, 1])
                dominant_total += 1
                dominant_frames += int(is_dominant)
                if num_hands == 2 and pres[t].all():
                    total += 1
                    correct += int(is_dominant)
                    swaps += int(previous is not None and previous != is_dominant)
                    previous = is_dominant
    result = {"slot0_is_dominant": dominant_frames / max(dominant_total, 1)}
    if num_hands == 2:
        result.update({"slot_accuracy": correct / max(total, 1), "slot_swaps": swaps, "two_hand_frames": total})
    return result


def perception_report(extractions, manifest) -> Dict:
    ground_truth = dict(np.load(os.path.join(DATA_DIR, "ground_truth_wrists.npz")))
    two_handed = np.array([item["two_handed"] for item in manifest])
    report = {}
    for key, (num_hands, _) in EXTRACTORS.items():
        ext = extractions[key]
        presence = ext["presence"]
        entry = {"ms_per_frame": ext["ms_per_frame"]}
        for group, mask in (("two_handed", two_handed), ("one_handed", ~two_handed)):
            frames = np.concatenate([p for p, m in zip(presence, mask) if m])
            entry[f"{group}_detection_rate_per_slot"] = frames.mean(axis=0).tolist()
            entry[f"{group}_both_hands_rate"] = float(frames.all(axis=1).mean()) if num_hands == 2 else 0.0
        entry.update(slot_accuracy(ext["trajectories"], presence, ground_truth, manifest, num_hands))
        report[key] = entry
    return report


def build_variants(extractions) -> Dict[str, List[np.ndarray]]:
    """Preprocessed (30, D) sequences for every input representation."""
    two = extractions["two_hand"]["trajectories"]
    return {
        "one_hand_detector": [preprocess_sequence(x, 30, num_hands=1) for x in extractions["one_hand"]["trajectories"]],
        "dominant_slot": [preprocess_sequence(x[:, :63], 30, num_hands=1) for x in two],
        "two_hand": [preprocess_sequence(x, 30, num_hands=2, inter_hand=False) for x in two],
        "two_hand_relative": [preprocess_sequence(x, 30, num_hands=2, inter_hand=True) for x in two],
    }


def group_accuracy(cv_result, vocab) -> Dict[str, Dict[str, float]]:
    """Mean per-class Top-1 of two-handed versus one-handed glosses."""
    out = {}
    for name, entry in cv_result["models"].items():
        per_class = entry["per_class_top_1"]
        out[name] = {
            "two_handed": float(np.mean([per_class[g] for g in vocab if g in TWO_HANDED_GLOSSES])),
            "one_handed": float(np.mean([per_class[g] for g in vocab if g not in TWO_HANDED_GLOSSES])),
        }
    return out


def paired_tests(cv_results) -> Dict[str, Dict]:
    """McNemar tests of the relative two-hand representation against every other one."""
    tests = {}
    reference = cv_results["two_hand_relative"]["models"]
    for variant in VARIANTS[:-1]:
        for name in ("tcn", "bigru", "random_forest", ENSEMBLE):
            a = np.array(reference[name]["first_repeat_correct"], dtype=bool)
            b = np.array(cv_results[variant]["models"][name]["first_repeat_correct"], dtype=bool)
            tests[f"two_hand_relative_vs_{variant}/{name}"] = mcnemar_exact(a, b)
    return tests


def train_final_models(sequences, labels, splits, vocab, device, epochs) -> Dict:
    """Fixed-split two-hand models for the webcam demo and the deployment benchmark."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    take = lambda part: ([x for x, s in zip(sequences, splits) if s == part], [y for y, s in zip(labels, splits) if s == part])
    train, val, test = take("train"), take("val"), take("test")
    loaders = create_dataloaders(train, val, test, batch_size=16, num_hands=2, is_preprocessed=True)
    results = {}
    for name, model_class in DEEP_MODELS.items():
        torch.manual_seed(42)
        np.random.seed(42)
        model = model_class(input_dim=126, num_classes=len(vocab))
        trainer = ASLModelTrainer(model, num_classes=len(vocab), device=device, lr=1.5e-3)
        path = MODEL_DIR / f"{name}_two_hand_best.pth"
        trainer.fit(loaders["train"], loaders["val"], epochs=epochs, patience=15, save_path=str(path),
                    target_names=vocab, verbose=False)
        model.load_state_dict(torch.load(path, map_location=device)["model_state_dict"])
        model.eval()
        with torch.no_grad():
            probs = torch.softmax(model(torch.from_numpy(np.stack(test[0])).float().to(device)), 1).cpu().numpy()
        results[name] = classification_metrics(probs, np.array(test[1]))
    benchmarks = ASLBaselineBenchmarks(vocab)
    X_train = extract_trajectory_features_batch(train[0])
    X_test = extract_trajectory_features_batch(test[0])
    for name, train_fn in (("random_forest", benchmarks.train_random_forest), ("svc", benchmarks.train_svc)):
        model = train_fn(X_train, np.array(train[1]), random_state=42)
        probs = np.zeros((len(test[1]), len(vocab)))
        probs[:, model.classes_] = model.predict_proba(X_test)
        results[name] = classification_metrics(probs, np.array(test[1]))
        benchmarks.save_model(name, str(MODEL_DIR / f"{name}_two_hand.joblib"))
    for name, metrics in results.items():
        print(f"  fixed split {name:<24} Top-1 {metrics['top_1_accuracy']*100:5.1f}%")
    return results


def deployment_benchmark(sequences_126, sequences_63, vocab, iterations) -> Dict:
    """PyTorch and ONNX Runtime FP32 latency of 126-D models versus the same models at 63-D."""
    results = {}
    for name, model_class in DEEP_MODELS.items():
        checkpoint = MODEL_DIR / f"{name}_two_hand_best.pth"
        if not checkpoint.exists():
            continue
        entry = {}
        for dim, sequences in ((126, sequences_126), (63, sequences_63)):
            batch = np.stack(sequences).astype(np.float32)
            model = model_class(input_dim=dim, num_classes=len(vocab))
            if dim == 126:
                model.load_state_dict(torch.load(checkpoint, map_location="cpu")["model_state_dict"])
            model.eval()
            row = {"parameters": count_parameters(model),
                   "pytorch_fp32": profile_model_latency(model, batch[0], is_pytorch=True, iterations=iterations)}
            path = str(MODEL_DIR / f"{name}_{dim}d.onnx")
            try:
                export_onnx_model(model, path, dim)
                runtime = ONNXRuntimeClassifier(path)
                row["onnx_fp32"] = profile_model_latency(runtime, batch[:1], is_pytorch=False, iterations=iterations)
                row["onnx_fp32"].update(compare_with_pytorch(model, runtime, batch))
            except Exception as error:  # noqa: BLE001 - exporter raises many error types
                row["onnx_fp32"] = {"error": f"{type(error).__name__}: {str(error).splitlines()[0][:200]}"}
            entry[f"{dim}d"] = row
        results[name] = entry
        onnx = entry["126d"]["onnx_fp32"]
        print(f"  {name:<24} ONNX 126-D p50 {onnx.get('median_latency_ms', float('nan')):.2f} ms "
              f"(63-D {entry['63d']['onnx_fp32'].get('median_latency_ms', float('nan')):.2f} ms)")
    return results


def preprocessing_latency(extractions, iterations=200) -> Dict[str, float]:
    sample = extractions["two_hand"]["trajectories"][0]
    timings = {}
    for label, fn in (("63d", lambda: preprocess_sequence(sample[:, :63], 30, num_hands=1)),
                      ("126d_relative", lambda: preprocess_sequence(sample, 30, num_hands=2))):
        start = time.perf_counter()
        for _ in range(iterations):
            fn()
        timings[label] = 1000.0 * (time.perf_counter() - start) / iterations
    return timings


def main():
    parser = argparse.ArgumentParser(description="Run Week 7 two-hand experiments.")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--latency-iterations", type=int, default=300)
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    parser.add_argument("--skip-deployment", action="store_true")
    parser.add_argument("--output", default="data/processed/benchmark_results_week7.json")
    args = parser.parse_args()

    vocab = load_vocabulary("config/vocabulary.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = load_or_generate_manifest()
    labels = [item["label_id"] for item in manifest]
    splits = [item["split"] for item in manifest]
    print(f"Two-hand benchmark: {len(manifest)} clips, "
          f"{sum(item['two_handed'] for item in manifest) // 5} two-handed glosses")

    extractions = load_or_extract(manifest)
    results = {"perception": perception_report(extractions, manifest),
               "preprocessing_ms": preprocessing_latency(extractions)}
    for key, entry in results["perception"].items():
        print(f"  {key:<26} {entry['ms_per_frame']:.2f} ms/frame, slot 0 = dominant hand "
              f"{entry['slot0_is_dominant']*100:.1f}%" +
              (f", slot accuracy {entry['slot_accuracy']*100:.1f}% ({entry['slot_swaps']} swaps)"
               if "slot_accuracy" in entry else ""))

    variants = build_variants(extractions)
    results["cross_validation"] = {}
    for variant in args.variants:
        print(f"\n=== Cross-validation: {variant} ({variants[variant][0].shape[1]}-D) ===")
        results["cross_validation"][variant] = cross_validate(
            variants[variant], labels, vocab, device, args.folds, args.repeats, args.epochs, preprocessed=True)
        results["cross_validation"][variant]["group_top_1"] = group_accuracy(results["cross_validation"][variant], vocab)
    if all(v in results["cross_validation"] for v in VARIANTS):
        results["paired_tests"] = paired_tests(results["cross_validation"])

    print("\n=== Final two-hand models (fixed split) ===")
    results["fixed_split"] = train_final_models(variants["two_hand_relative"], labels, splits, vocab, device, args.epochs)
    if not args.skip_deployment:
        print("\n=== Deployment benchmark ===")
        try:
            results["deployment"] = deployment_benchmark(
                variants["two_hand_relative"], variants["dominant_slot"], vocab, args.latency_iterations)
        except RuntimeError as error:
            print(f"Deployment benchmark skipped: {error}")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    print("\nCross-validated Top-1 (mean ± std over folds):")
    for variant, cv in results["cross_validation"].items():
        print(f"  {variant}")
        for name, entry in cv["models"].items():
            top1 = entry["fold_summary"]["top_1_accuracy"]
            group = cv["group_top_1"][name]
            print(f"    {name:<24} {top1['mean']*100:6.2f}% ± {top1['std']*100:5.2f}%   "
                  f"two-handed {group['two_handed']*100:5.1f}%  one-handed {group['one_handed']*100:5.1f}%")
    print(f"Week 7 complete. Results: {args.output}")


if __name__ == "__main__":
    main()
