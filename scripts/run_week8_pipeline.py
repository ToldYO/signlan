"""
Week 8: global motion, two-stream fusion, and final model selection.

Week 7 accuracy collapsed on the two-hand benchmark because wrist-centering removes where
the hand travels, which is the main cue that separates glosses once clips vary between
signers. Week 8:

1. Restores the dominant hand's global wrist trajectory in its (otherwise zero) wrist slot.
2. Trains every model on two input streams of the same two-hand extraction:
     full     126-D, per-hand normalized hands + inter-hand displacement + wrist trajectory
     motion     6-D, wrist trajectory + inter-hand displacement only
   and fuses the calibrated probabilities of both streams (two-stream fusion).
3. Keeps per-joint features through the temporal layers of the graph models.
4. Runs the Week 6 protocol (5-fold stratified CV, 2 repeats) on every candidate,
   selects the best one by mean cross-validated Top-1, and tests it against the others.
5. Retrains every candidate on the fixed split, reloads all saved artifacts from disk to
   verify them, exports the deep models to ONNX, and checks ONNX/PyTorch agreement.
"""
import argparse
import json
import os
import sys
import tempfile
from functools import partial
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import torch

if sys.platform == "win32":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.baselines import ASLBaselineBenchmarks
from src.calibration import TemperatureScaler, expected_calibration_error
from src.data_ingestion import TWO_HANDED_GLOSSES, load_vocabulary
from src.dataset import ASLKeypointAugmentation, create_dataloaders
from src.evaluation import (
    bootstrap_ci, classification_metrics, ensemble_probabilities, mcnemar_exact,
    stratified_kfold_splits, summarize_runs,
)
from src.export import ONNXRuntimeClassifier, compare_with_pytorch, export_onnx_model
from src.feature_extraction import extract_trajectory_features_batch
from src.models import (
    AdaptiveMotionSTGCNClassifier, BiGRUClassifier, STGCNClassifier, TemporalConvNet,
    TransformerClassifier, count_parameters,
)
from src.preprocessor import motion_stream, preprocess_sequence
from src.profiler import profile_model_latency
from src.trainer import ASLModelTrainer
from scripts.run_week5_pipeline import collect_logits
from scripts.run_week7_pipeline import load_or_extract, load_or_generate_manifest

MODEL_DIR = Path("models/week8")
STREAMS = ("full", "motion")
DEEP_MODELS = {
    "bigru": BiGRUClassifier,
    "tcn": TemporalConvNet,
    "transformer": TransformerClassifier,
    "stgcn": partial(STGCNClassifier, joint_temporal=True),
    "adaptive_motion_stgcn": partial(AdaptiveMotionSTGCNClassifier, joint_temporal=True),
}
GRAPH_MODELS = ("stgcn", "adaptive_motion_stgcn")  # need the 21-joint hand graph: full stream only
CLASSICAL_MODELS = ("random_forest", "svc")
# Two-stream fusion is defined for every family that runs on both streams.
TWO_STREAM_FAMILIES = ("bigru", "tcn", "transformer", "random_forest", "svc")


def stream_models(stream: str) -> List[str]:
    deep = [n for n in DEEP_MODELS if stream == "full" or n not in GRAPH_MODELS]
    return deep + list(CLASSICAL_MODELS)


def candidate_names() -> List[str]:
    """All evaluated predictors: single-stream models, two-stream fusions, and ensembles."""
    names = [f"{m}/{s}" for s in STREAMS for m in stream_models(s)]
    names += [f"{f}/two_stream" for f in TWO_STREAM_FAMILIES]
    names += ["ensemble/motion", "ensemble/two_stream"]
    return names


def training_augmentation() -> ASLKeypointAugmentation:
    """
    Jitter only. Random scaling and rotation change the size and direction of the wrist
    trajectory, which are exactly the cues that separate glosses with similar motion.
    """
    return ASLKeypointAugmentation(enable_scale=False, enable_rotation=False)


def classical_features(sequences: List[np.ndarray], stream: str) -> np.ndarray:
    """Trajectory statistics; the low-dimensional motion stream also keeps its raw samples."""
    stats = extract_trajectory_features_batch(sequences)
    if stream == "full":
        return stats
    return np.concatenate([stats, np.stack([s.ravel() for s in sequences])], axis=1)


def fuse_candidates(outputs: Dict[str, np.ndarray]) -> None:
    """Adds two-stream fusions and ensembles to a {candidate: probabilities} dict in place."""
    for family in TWO_STREAM_FAMILIES:
        outputs[f"{family}/two_stream"] = ensemble_probabilities([outputs[f"{family}/{s}"] for s in STREAMS])
    # Ensemble members are fixed in advance: every deep model of the stream(s).
    outputs["ensemble/motion"] = ensemble_probabilities(
        [outputs[f"{m}/motion"] for m in DEEP_MODELS if m not in GRAPH_MODELS])
    outputs["ensemble/two_stream"] = ensemble_probabilities(
        [outputs[f"{m}/{s}"] for s in STREAMS for m in DEEP_MODELS if m in stream_models(s)])


def train_deep(name, stream, data, labels, split, vocab, device, epochs, seed, save_path):
    """Trains one deep model; returns the model, its temperature scaler, and calibrated test probabilities."""
    take = lambda idx: ([data[stream][i] for i in idx], [labels[i] for i in idx])
    input_dim = data[stream][0].shape[1]
    loaders = create_dataloaders(take(split["train"]), take(split["val"]), take(split["test"]), batch_size=16,
                                 num_hands=max(1, input_dim // 63), is_preprocessed=True,
                                 augmentation=training_augmentation())
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = DEEP_MODELS[name](input_dim=input_dim, num_classes=len(vocab))
    trainer = ASLModelTrainer(model, num_classes=len(vocab), device=device, lr=1.5e-3)
    trainer.fit(loaders["train"], loaders["val"], epochs=epochs, patience=25,
                save_path=str(save_path), target_names=vocab, verbose=False)
    with torch.no_grad():
        val_logits, val_targets = collect_logits(model, loaders["val"], device)
        test_logits, _ = collect_logits(model, loaders["test"], device)
    scaler = TemperatureScaler().fit(val_logits, val_targets)
    return model, scaler, {
        "raw": torch.softmax(test_logits, dim=1).numpy(),
        "calibrated": scaler.probabilities(test_logits).numpy(),
    }


def train_classical(name, features, labels, split, seed):
    benchmarks = ASLBaselineBenchmarks([])
    train_fn = benchmarks.train_random_forest if name == "random_forest" else benchmarks.train_svc
    return train_fn(features[split["train"]], np.asarray(labels)[split["train"]], random_state=seed)


def classical_probabilities(model, features, num_classes) -> np.ndarray:
    probabilities = np.zeros((len(features), num_classes))
    probabilities[:, model.classes_] = model.predict_proba(features)
    return probabilities


def run_fold(data, features, labels, split, vocab, device, epochs, seed, workdir) -> Dict[str, Dict]:
    """Trains every single-stream model on one split; returns raw/calibrated test probabilities."""
    outputs, temperatures = {}, {}
    for stream in STREAMS:
        for name in stream_models(stream):
            key = f"{name}/{stream}"
            if name in DEEP_MODELS:
                _, scaler, probs = train_deep(name, stream, data, labels, split, vocab, device, epochs, seed,
                                              Path(workdir) / f"{name}_{stream}.pth")
                outputs[key] = probs
                temperatures[key] = scaler.temperature
            else:
                model = train_classical(name, features[stream], labels, split, seed)
                probs = classical_probabilities(model, features[stream][split["test"]], len(vocab))
                outputs[key] = {"raw": probs, "calibrated": probs}
    calibrated = {key: out["calibrated"] for key, out in outputs.items()}
    fuse_candidates(calibrated)
    raw = {key: out["raw"] for key, out in outputs.items() if key in temperatures}
    return {"calibrated": calibrated, "raw": raw, "temperatures": temperatures}


def cross_validate(data, labels, vocab, device, folds, repeats, epochs) -> Dict:
    labels_arr = np.array(labels)
    features = {stream: classical_features(data[stream], stream) for stream in STREAMS}
    names = candidate_names()
    fold_metrics = {name: [] for name in names}
    pooled = {name: [np.zeros((len(labels), len(vocab))) for _ in range(repeats)] for name in names}
    pooled_raw, temperatures = {}, {}

    with tempfile.TemporaryDirectory() as workdir:
        for repeat in range(repeats):
            seed = 42 + repeat
            for fold, split in enumerate(stratified_kfold_splits(labels, folds, seed)):
                result = run_fold(data, features, labels, split, vocab, device, epochs, seed * 100 + fold, workdir)
                for name in names:
                    probs = result["calibrated"][name]
                    fold_metrics[name].append(classification_metrics(probs, labels_arr[split["test"]]))
                    pooled[name][repeat][split["test"]] = probs
                for key, probs in result["raw"].items():
                    pooled_raw.setdefault(key, [np.zeros((len(labels), len(vocab))) for _ in range(repeats)])
                    pooled_raw[key][repeat][split["test"]] = probs
                for key, temperature in result["temperatures"].items():
                    temperatures.setdefault(key, []).append(temperature)
                top = sorted(names, key=lambda n: -fold_metrics[n][-1]["top_1_accuracy"])[:4]
                print(f"Repeat {repeat + 1}/{repeats}, fold {fold + 1}/{folds}: " +
                      " | ".join(f"{n} {fold_metrics[n][-1]['top_1_accuracy']*100:.0f}%" for n in top), flush=True)

    results = {"protocol": {"folds": folds, "repeats": repeats, "epochs": epochs, "patience": 25,
                            "augmentation": "jitter only (std 0.01)",
                            "num_samples": len(labels), "num_classes": len(vocab)}, "models": {}}
    first_correct = {name: pooled[name][0].argmax(1) == labels_arr for name in names}
    two_handed = np.array([vocab[c] in TWO_HANDED_GLOSSES for c in range(len(vocab))])
    for name in names:
        mean_correct = np.mean([p.argmax(1) == labels_arr for p in pooled[name]], axis=0)
        per_class = np.array([mean_correct[labels_arr == c].mean() for c in range(len(vocab))])
        entry = {
            "fold_summary": summarize_runs(fold_metrics[name]),
            "top_1_bootstrap_ci95": bootstrap_ci(mean_correct, seed=0),
            "per_class_top_1": {vocab[c]: float(per_class[c]) for c in range(len(vocab))},
            "group_top_1": {"two_handed": float(per_class[two_handed].mean()),
                            "one_handed": float(per_class[~two_handed].mean())},
            "first_repeat_correct": first_correct[name].astype(int).tolist(),
            "ece": float(np.mean([expected_calibration_error(p, labels_arr) for p in pooled[name]])),
        }
        if name in pooled_raw:
            entry["ece_uncalibrated"] = float(np.mean([expected_calibration_error(p, labels_arr) for p in pooled_raw[name]]))
            entry["mean_temperature"] = float(np.mean(temperatures[name]))
        results["models"][name] = entry

    best = max(names, key=lambda n: results["models"][n]["fold_summary"]["top_1_accuracy"]["mean"])
    results["best_candidate"] = best
    # Paired tests use the first repetition only, so every sample appears exactly once.
    results["mcnemar_vs_best"] = {name: mcnemar_exact(first_correct[best], first_correct[name])
                                  for name in names if name != best}
    return results


def candidate_components(candidate: str) -> List[str]:
    """Single-stream models whose calibrated probabilities a candidate averages."""
    family, kind = candidate.split("/")
    if kind in STREAMS and family != "ensemble":
        return [candidate]
    if family != "ensemble":
        return [f"{family}/{s}" for s in STREAMS]
    streams = STREAMS if kind == "two_stream" else (kind,)
    return [f"{m}/{s}" for s in streams for m in DEEP_MODELS if m in stream_models(s)]


def train_final_models(data, labels, splits, vocab, device, epochs) -> Dict:
    """
    Trains every single-stream model on the fixed split (train / val for early stopping and
    temperature scaling / test) and saves it with its temperature to models/week8.
    """
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    split = {part: np.flatnonzero(np.array(splits) == part) for part in ("train", "val", "test")}
    features = {stream: classical_features(data[stream], stream) for stream in STREAMS}
    labels_arr = np.array(labels)
    probabilities, registry = {}, {}
    for stream in STREAMS:
        for name in stream_models(stream):
            key = f"{name}/{stream}"
            if name in DEEP_MODELS:
                path = MODEL_DIR / f"{name}_{stream}.pth"
                model, scaler, probs = train_deep(name, stream, data, labels, split, vocab, device, epochs, 42, path)
                checkpoint = torch.load(path, map_location="cpu")
                checkpoint["temperature"] = scaler.temperature
                checkpoint["input_dim"] = data[stream][0].shape[1]
                torch.save(checkpoint, path)
                registry[key] = {"path": str(path), "input_dim": data[stream][0].shape[1],
                                 "temperature": scaler.temperature, "parameters": count_parameters(model)}
                probabilities[key] = probs["calibrated"]
            else:
                path = MODEL_DIR / f"{name}_{stream}.joblib"
                model = train_classical(name, features[stream], labels, split, 42)
                joblib.dump(model, path)
                registry[key] = {"path": str(path), "temperature": 1.0}
                probabilities[key] = classical_probabilities(model, features[stream][split["test"]], len(vocab))
    fuse_candidates(probabilities)
    metrics = {name: classification_metrics(probs, labels_arr[split["test"]]) for name, probs in probabilities.items()}
    return {"registry": registry, "test_metrics": metrics, "test_probabilities": probabilities}


def load_single_model(key: str, entry: Dict, vocab):
    name, stream = key.split("/")
    if name in DEEP_MODELS:
        checkpoint = torch.load(entry["path"], map_location="cpu")
        model = DEEP_MODELS[name](input_dim=checkpoint["input_dim"], num_classes=len(vocab))
        model.load_state_dict(checkpoint["model_state_dict"])
        return model.eval()
    return joblib.load(entry["path"])


def predict_single(model, key: str, entry: Dict, sequences: List[np.ndarray], num_classes: int) -> np.ndarray:
    """Calibrated probabilities of one saved single-stream model on preprocessed sequences."""
    stream = key.split("/")[1]
    if isinstance(model, torch.nn.Module):
        with torch.no_grad():
            logits = model(torch.from_numpy(np.stack(sequences)).float())
        return torch.softmax(logits / entry["temperature"], dim=1).numpy()
    return classical_probabilities(model, classical_features(sequences, stream), num_classes)


def verify_saved_models(final, data, splits, vocab, iterations) -> Dict:
    """
    Reloads every saved artifact from disk and checks that it reproduces the test-set
    probabilities from training. Deep models are also exported to ONNX, checked for
    agreement with PyTorch, and profiled.
    """
    test_idx = np.flatnonzero(np.array(splits) == "test")
    report = {}
    for key, entry in final["registry"].items():
        stream = key.split("/")[1]
        sequences = [data[stream][i] for i in test_idx]
        model = load_single_model(key, entry, vocab)
        probs = predict_single(model, key, entry, sequences, len(vocab))
        row = {"reload_max_abs_prob_diff": float(np.abs(probs - final["test_probabilities"][key]).max()),
               "reload_top_1_agreement": float(np.mean(probs.argmax(1) == final["test_probabilities"][key].argmax(1)))}
        if isinstance(model, torch.nn.Module):
            batch = np.stack(sequences).astype(np.float32)
            row["pytorch_fp32"] = profile_model_latency(model, batch[0], is_pytorch=True, iterations=iterations)
            path = str(MODEL_DIR / f"{key.replace('/', '_')}.onnx")
            try:
                export_onnx_model(model, path, entry["input_dim"])
                runtime = ONNXRuntimeClassifier(path)
                row["onnx_fp32"] = profile_model_latency(runtime, batch[:1], is_pytorch=False, iterations=iterations)
                row["onnx_fp32"].update(compare_with_pytorch(model, runtime, batch))
                row["onnx_path"] = path
            except Exception as error:  # noqa: BLE001 - exporter raises many error types
                cause = f" (caused by {error.__cause__!r})" if error.__cause__ else ""
                row["onnx_fp32"] = {"error": f"{type(error).__name__}: {str(error).splitlines()[0][:200]}{cause[:300]}"}
        report[key] = row
        onnx = row.get("onnx_fp32", {})
        print(f"  {key:<30} reload agreement {row['reload_top_1_agreement']*100:5.1f}% "
              f"(max |Δp| {row['reload_max_abs_prob_diff']:.1e})" +
              (f", ONNX agreement {onnx['top_1_agreement']*100:5.1f}%, p50 {onnx['median_latency_ms']:.2f} ms"
               if "top_1_agreement" in onnx else (f", ONNX {onnx['error']}" if onnx else "")))
    return report


def build_streams(extractions) -> Dict[str, List[np.ndarray]]:
    full = [preprocess_sequence(x, 30, num_hands=2, inter_hand=True, global_motion=True)
            for x in extractions["two_hand"]["trajectories"]]
    return {"full": full, "motion": [motion_stream(x) for x in full]}


def main():
    parser = argparse.ArgumentParser(description="Run Week 8 two-stream training and model selection.")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--latency-iterations", type=int, default=300)
    parser.add_argument("--output", default="data/processed/benchmark_results_week8.json")
    args = parser.parse_args()

    vocab = load_vocabulary("config/vocabulary.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = load_or_generate_manifest()
    labels = [item["label_id"] for item in manifest]
    splits = [item["split"] for item in manifest]
    data = build_streams(load_or_extract(manifest))
    print(f"Two-hand benchmark: {len(manifest)} clips; streams " +
          ", ".join(f"{s} {data[s][0].shape[1]}-D" for s in STREAMS))

    print("\n=== Cross-validation ===")
    results = {"cross_validation": cross_validate(data, labels, vocab, device, args.folds, args.repeats, args.epochs)}
    best = results["cross_validation"]["best_candidate"]

    print("\n=== Final models (fixed split) ===")
    final = train_final_models(data, labels, splits, vocab, device, args.epochs)
    results["fixed_split"] = final["test_metrics"]
    print("\n=== Verification of saved models ===")
    results["verification"] = verify_saved_models(final, data, splits, vocab, args.latency_iterations)

    cv_entry = results["cross_validation"]["models"][best]
    selection = {
        "candidate": best,
        "components": [{"model": key, **final["registry"][key],
                        "onnx_path": results["verification"][key].get("onnx_path")}
                       for key in candidate_components(best)],
        "fusion": "mean of temperature-scaled probabilities",
        "preprocessing": {"num_hands": 2, "inter_hand": True, "global_motion": True, "target_frames": 30},
        "cv_top_1": cv_entry["fold_summary"]["top_1_accuracy"],
        "cv_top_1_ci95": cv_entry["top_1_bootstrap_ci95"],
    }
    results["selected_model"] = selection
    with open(MODEL_DIR / "best_model.json", "w", encoding="utf-8") as handle:
        json.dump(selection, handle, indent=2)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    print("\nCross-validated Top-1 (mean ± std over folds):")
    ranked = sorted(results["cross_validation"]["models"].items(),
                    key=lambda item: -item[1]["fold_summary"]["top_1_accuracy"]["mean"])
    for name, entry in ranked:
        top1 = entry["fold_summary"]["top_1_accuracy"]
        test = results["cross_validation"]["mcnemar_vs_best"].get(name)
        print(f"  {name:<30} {top1['mean']*100:6.2f}% ± {top1['std']*100:5.2f}%   "
              f"fixed split {results['fixed_split'][name]['top_1_accuracy']*100:5.1f}%" +
              (f"   McNemar vs best p={test['p_value']:.3f}" if test else "   <- selected"))
    print(f"Week 8 complete. Results: {args.output}; selected model: {MODEL_DIR / 'best_model.json'}")


if __name__ == "__main__":
    main()
