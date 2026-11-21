"""Week 6: repeated cross-validation, calibrated ensembling, and ONNX deployment verification."""
import argparse
import json
import os
import sys
import tempfile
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
from src.calibration import TemperatureScaler, expected_calibration_error
from src.data_ingestion import load_vocabulary
from src.dataset import create_dataloaders
from src.evaluation import (
    bootstrap_ci, classification_metrics, ensemble_probabilities, mcnemar_exact,
    stratified_kfold_splits, summarize_runs,
)
from src.export import ONNXRuntimeClassifier, compare_with_pytorch, export_onnx_model, quantize_onnx_dynamic
from src.feature_extraction import extract_trajectory_features_batch
from src.models import (
    AdaptiveMotionSTGCNClassifier, BiGRUClassifier, STGCNClassifier, TemporalConvNet,
    TransformerClassifier, count_parameters,
)
from src.preprocessor import preprocess_sequence
from src.profiler import profile_model_latency
from src.trainer import ASLModelTrainer
from scripts.run_week4_pipeline import load_cached_sequences
from scripts.run_week5_pipeline import collect_logits

DEEP_MODELS = {
    "bigru": BiGRUClassifier,
    "tcn": TemporalConvNet,
    "stgcn": STGCNClassifier,
    "transformer": TransformerClassifier,
    "adaptive_motion_stgcn": AdaptiveMotionSTGCNClassifier,
}
CLASSICAL_MODELS = ("random_forest", "svc")
ENSEMBLE = "ensemble"


def run_fold(
    sequences, features, labels, split, vocab, device, epochs, seed, workdir, preprocessed=False,
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Trains every model on one split; returns raw and calibrated test probabilities.
    With preprocessed=True, sequences are already (30, D) outputs of preprocess_sequence.
    """
    take = lambda idx: ([sequences[i] for i in idx], [labels[i] for i in idx])
    input_dim = sequences[0].shape[1]
    loaders = create_dataloaders(take(split["train"]), take(split["val"]), take(split["test"]), batch_size=16,
                                 num_hands=input_dim // 63, is_preprocessed=preprocessed)
    outputs = {}

    for name, model_class in DEEP_MODELS.items():
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = model_class(input_dim=input_dim, num_classes=len(vocab))
        trainer = ASLModelTrainer(model, num_classes=len(vocab), device=device, lr=1.5e-3)
        trainer.fit(loaders["train"], loaders["val"], epochs=epochs, patience=15,
                    save_path=os.path.join(workdir, f"{name}.pth"), target_names=vocab, verbose=False)
        val_logits, val_targets = collect_logits(model, loaders["val"], device)
        test_logits, _ = collect_logits(model, loaders["test"], device)
        scaler = TemperatureScaler().fit(val_logits, val_targets)
        outputs[name] = {
            "raw": torch.softmax(test_logits, dim=1).numpy(),
            "calibrated": scaler.probabilities(test_logits).numpy(),
            "temperature": scaler.temperature,
        }

    y_train = np.array(labels)[split["train"]]
    benchmarks = ASLBaselineBenchmarks(vocab)
    classical = {
        "random_forest": benchmarks.train_random_forest(features[split["train"]], y_train, random_state=seed),
        "svc": benchmarks.train_svc(features[split["train"]], y_train, random_state=seed),
    }
    for name, model in classical.items():
        probabilities = np.zeros((len(split["test"]), len(vocab)))
        probabilities[:, model.classes_] = model.predict_proba(features[split["test"]])
        outputs[name] = {"raw": probabilities, "calibrated": probabilities, "temperature": 1.0}

    # The ensemble members are fixed in advance (all deep models) so that no test-set
    # information leaks into model selection.
    fused = ensemble_probabilities([outputs[name]["calibrated"] for name in DEEP_MODELS])
    outputs[ENSEMBLE] = {"raw": fused, "calibrated": fused, "temperature": 1.0}
    return outputs


def cross_validate(sequences, labels, vocab, device, folds, repeats, epochs, preprocessed=False) -> Dict:
    labels_arr = np.array(labels)
    input_dim = sequences[0].shape[1]
    features = extract_trajectory_features_batch(
        sequences if preprocessed else [preprocess_sequence(x, target_frames=30) for x in sequences])
    names = list(DEEP_MODELS) + list(CLASSICAL_MODELS) + [ENSEMBLE]
    fold_metrics = {name: [] for name in names}
    # pooled[name][repeat] holds out-of-fold probabilities for every sample.
    pooled = {name: [np.zeros((len(labels), len(vocab))) for _ in range(repeats)] for name in names}
    pooled_raw = {name: [np.zeros((len(labels), len(vocab))) for _ in range(repeats)] for name in DEEP_MODELS}
    temperatures = {name: [] for name in DEEP_MODELS}

    with tempfile.TemporaryDirectory() as workdir:
        for repeat in range(repeats):
            seed = 42 + repeat
            for fold, split in enumerate(stratified_kfold_splits(labels, folds, seed)):
                print(f"Repeat {repeat + 1}/{repeats}, fold {fold + 1}/{folds}: "
                      f"{len(split['train'])} train / {len(split['val'])} val / {len(split['test'])} test")
                outputs = run_fold(sequences, features, labels, split, vocab, device, epochs,
                                   seed * 100 + fold, workdir, preprocessed)
                for name, output in outputs.items():
                    metrics = classification_metrics(output["calibrated"], labels_arr[split["test"]])
                    fold_metrics[name].append(metrics)
                    pooled[name][repeat][split["test"]] = output["calibrated"]
                    if name in DEEP_MODELS:
                        pooled_raw[name][repeat][split["test"]] = output["raw"]
                        temperatures[name].append(output["temperature"])
                print("   " + " | ".join(f"{n}: {fold_metrics[n][-1]['top_1_accuracy']*100:.0f}%" for n in names))

    results = {"protocol": {"folds": folds, "repeats": repeats, "epochs": epochs,
                            "num_samples": len(labels), "num_classes": len(vocab)}, "models": {}}
    first_correct = {name: pooled[name][0].argmax(1) == labels_arr for name in names}
    for name in names:
        mean_correct = np.mean([p.argmax(1) == labels_arr for p in pooled[name]], axis=0)
        entry = {
            "fold_summary": summarize_runs(fold_metrics[name]),
            "top_1_bootstrap_ci95": bootstrap_ci(mean_correct, seed=0),
            "per_class_top_1": {vocab[c]: float(mean_correct[labels_arr == c].mean()) for c in range(len(vocab))},
            # Out-of-fold correctness of the first repetition, for paired tests across runs.
            "first_repeat_correct": first_correct[name].astype(int).tolist(),
        }
        if name in DEEP_MODELS:
            entry["parameter_count"] = count_parameters(DEEP_MODELS[name](input_dim=input_dim, num_classes=len(vocab)))
            entry["mean_temperature"] = float(np.mean(temperatures[name]))
            entry["ece_before"] = float(np.mean([expected_calibration_error(p, labels_arr) for p in pooled_raw[name]]))
            entry["ece_after"] = float(np.mean([expected_calibration_error(p, labels_arr) for p in pooled[name]]))
        results["models"][name] = entry

    best_single = max(DEEP_MODELS, key=lambda n: results["models"][n]["fold_summary"]["top_1_accuracy"]["mean"])
    results["best_single_model"] = best_single
    # Paired tests use the first repetition only, so every sample appears exactly once.
    results["mcnemar_vs_ensemble"] = {
        name: mcnemar_exact(first_correct[ENSEMBLE], first_correct[name]) for name in names if name != ENSEMBLE
    }
    results["mcnemar_best_vs_random_forest"] = mcnemar_exact(first_correct[best_single], first_correct["random_forest"])
    return results


def deployment_benchmark(sequences, vocab, iterations) -> Dict:
    """Compares PyTorch FP32, ONNX FP32, and ONNX dynamic INT8 for the saved checkpoints."""
    batch = np.stack([preprocess_sequence(x, target_frames=30) for x in sequences]).astype(np.float32)
    output_dir = Path("models/week6")
    results = {}
    for name, model_class in DEEP_MODELS.items():
        checkpoint = Path(f"models/{name}_best.pth")
        if not checkpoint.exists():
            print(f"Skipping {name}: {checkpoint} not found")
            continue
        model = model_class(input_dim=63, num_classes=len(vocab))
        state = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(state.get("model_state_dict", state))
        model.eval()

        entry = {"pytorch_fp32": profile_model_latency(model, batch[0], is_pytorch=True, iterations=iterations)}
        entry["pytorch_fp32"]["size_mb"] = count_parameters(model) * 4 / 2**20
        fp32_path = str(output_dir / f"{name}.onnx")
        int8_path = str(output_dir / f"{name}_int8.onnx")
        for variant, path in (("onnx_fp32", fp32_path), ("onnx_int8", int8_path)):
            # Each stage is recorded independently: an unsupported INT8 graph should not
            # discard the FP32 measurements of the same model.
            for stale in output_dir.glob(Path(path).name + "*"):
                stale.unlink()  # avoid counting external-data files left by earlier exports
            try:
                if variant == "onnx_fp32":
                    export_onnx_model(model, path, 63)
                else:
                    quantize_onnx_dynamic(fp32_path, path)
                runtime = ONNXRuntimeClassifier(path)
                entry[variant] = profile_model_latency(runtime, batch[:1], is_pytorch=False, iterations=iterations)
                entry[variant].update(compare_with_pytorch(model, runtime, batch))
                entry[variant]["size_mb"] = sum(p.stat().st_size for p in output_dir.glob(Path(path).name + "*")) / 2**20
            except Exception as error:  # noqa: BLE001 - exporter/quantizer raise many error types
                entry[variant] = {"error": f"{type(error).__name__}: {str(error).splitlines()[0][:200]}"}
            status = entry[variant].get("error") or (
                f"{entry[variant]['median_latency_ms']:.2f} ms, agreement {entry[variant]['top_1_agreement']*100:.1f}%")
            print(f"{name} {variant}: {status}")
        results[name] = entry
    return results


def main():
    parser = argparse.ArgumentParser(description="Run Week 6 cross-validation and deployment experiments.")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--latency-iterations", type=int, default=300)
    parser.add_argument("--skip-deployment", action="store_true")
    parser.add_argument("--output", default="data/processed/benchmark_results_week6.json")
    args = parser.parse_args()

    vocab = load_vocabulary("config/vocabulary.json")
    sequences, labels, _ = load_cached_sequences()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results = {"cross_validation": cross_validate(sequences, labels, vocab, device,
                                                  args.folds, args.repeats, args.epochs)}
    if not args.skip_deployment:
        try:
            results["deployment"] = deployment_benchmark(sequences, vocab, args.latency_iterations)
        except RuntimeError as error:
            print(f"Deployment benchmark skipped: {error}")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    print("\nCross-validated Top-1 (mean ± std over folds):")
    for name, entry in results["cross_validation"]["models"].items():
        top1 = entry["fold_summary"]["top_1_accuracy"]
        print(f"  {name:<24} {top1['mean']*100:6.2f}% ± {top1['std']*100:5.2f}%")
    print(f"Week 6 complete. Results: {args.output}")


if __name__ == "__main__":
    main()
