"""
Week 9: real sign video, body-anchored features, and the final demo models.

Weeks 1-8 trained and tested on rendered hands whose motion was derived from a hash of the
gloss, so no model had ever seen a real sign and the webcam demo could not work. Week 9:

1. Uses the real WLASL clips of the 30 glosses (scripts/download_wlasl_subset.py).
2. Extracts hands and body with src.body_extractor and builds body-anchored (30, 126)
   features with src.sign_features (the sign is cut out where the hands are raised).
3. Evaluates every model with two protocols on the real clips:
     stratified          5-fold, folds balanced by gloss (signers may repeat across folds)
     signer_independent  5-fold, all clips of a signer are in the same fold
   Deep models train for a fixed number of epochs on all training folds, because there
   are too few clips per gloss to hold out a validation fold.
4. Trains the final models on all real clips (plus the user's own recordings from
   scripts/record_samples.py, if there are any), calibrates them with the out-of-fold
   logits, saves them to models/week9, and reloads them to verify the saved files.
5. Replays the original videos through the live demo's streaming code and checks that
   the demo path gives the same answer as the offline path.
"""
import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import torch
from torch.utils.data import DataLoader

if sys.platform == "win32":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", line_buffering=True)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.baselines import ASLBaselineBenchmarks
from src.calibration import TemperatureScaler, expected_calibration_error
from src.data_ingestion import TWO_HANDED_GLOSSES, load_vocabulary
from src.dataset import ASLKeypointDataset
from src.evaluation import (
    bootstrap_ci, classification_metrics, ensemble_probabilities, mcnemar_exact, summarize_runs,
)
from src.feature_extraction import extract_trajectory_features_batch
from src.models import (
    AdaptiveMotionSTGCNClassifier, BiGRUClassifier, STGCNClassifier, TemporalConvNet,
    TransformerClassifier, count_parameters,
)
from src.sign_features import SignAugmentation, build_features
from src.trainer import ASLModelTrainer

MODEL_DIR = Path("models/week9")
LANDMARK_CACHE = "data/processed/wlasl_landmarks.npz"
USER_SAMPLE_DIR = "data/user_samples"
CLIP_KEYS = ("hands", "presence", "body", "body_ok", "fps", "aspect")

DEEP_MODELS = {
    "bigru": BiGRUClassifier,
    "tcn": TemporalConvNet,
    "transformer": TransformerClassifier,
    "stgcn": partial(STGCNClassifier, joint_temporal=True),
    "adaptive_motion_stgcn": partial(AdaptiveMotionSTGCNClassifier, joint_temporal=True),
}
CLASSICAL_MODELS = ("random_forest", "svc")
SINGLE_MODELS = list(DEEP_MODELS) + list(CLASSICAL_MODELS)
# Fixed in advance: the ensemble averages every deep model.
CANDIDATES = SINGLE_MODELS + ["ensemble"]
PROTOCOLS = ("stratified", "signer_independent")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _extract_chunk(items: List[Dict]) -> List[Tuple[str, Dict]]:
    from src.body_extractor import SignLandmarkExtractor

    extractor = SignLandmarkExtractor()
    clips = []
    for item in items:
        try:
            clips.append((item["video_id"], extractor.extract_from_video(
                item["video_path"], item["frame_start"], item["frame_end"])))
        except ValueError as error:
            print(f"  skipped {item['video_id']}: {error}")
    extractor.close()
    return clips


def load_or_extract(manifest: List[Dict], cache_path: str = LANDMARK_CACHE, workers: int = 8) -> Dict[str, Dict]:
    """Raw hand + body landmarks per video id, extracted in parallel and cached."""
    clips = {}
    if os.path.exists(cache_path):
        with np.load(cache_path) as cache:
            for key in cache.files:
                video_id, field = key.split("/")
                clips.setdefault(video_id, {})[field] = cache[key]
    missing = [item for item in manifest if item["video_id"] not in clips]
    if missing:
        print(f"Extracting landmarks from {len(missing)} clips...")
        chunks = [missing[i::workers] for i in range(workers) if missing[i::workers]]
        with ProcessPoolExecutor(len(chunks)) as pool:
            for result in pool.map(_extract_chunk, chunks):
                clips.update(dict(result))
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.savez_compressed(cache_path, **{f"{vid}/{k}": v for vid, clip in clips.items() for k, v in clip.items()})
    return clips


def load_user_samples(vocab: List[str], sample_dir: str = USER_SAMPLE_DIR) -> Tuple[List[np.ndarray], List[int]]:
    """Features and labels of the clips recorded with scripts/record_samples.py."""
    sequences, labels = [], []
    for path in sorted(glob.glob(os.path.join(sample_dir, "*.npz"))):
        with np.load(path) as data:
            gloss = str(data["gloss"])
            if gloss not in vocab:
                continue
            features = build_features({key: data[key] for key in CLIP_KEYS})
        if features is not None:
            sequences.append(features)
            labels.append(vocab.index(gloss))
    return sequences, labels


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

def stratified_folds(labels: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Fold index per sample, balanced by class. Classes smaller than n_folds are allowed."""
    rng = np.random.default_rng(seed)
    fold_of = np.empty(len(labels), dtype=np.int64)
    for cls in np.unique(labels):
        members = rng.permutation(np.flatnonzero(labels == cls))
        fold_of[members] = (np.arange(len(members)) + rng.integers(n_folds)) % n_folds
    return fold_of


def group_folds(groups: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """
    Fold index per sample such that a group (signer) never spans two folds. Groups are
    placed largest first into the currently smallest fold, in a seeded random order for ties.
    """
    rng = np.random.default_rng(seed)
    unique, counts = np.unique(groups, return_counts=True)
    order = np.lexsort((rng.random(len(unique)), -counts))
    sizes = np.zeros(n_folds)
    fold_of = np.empty(len(groups), dtype=np.int64)
    for index in order:
        smallest = np.flatnonzero(sizes == sizes.min())
        fold = int(rng.choice(smallest))
        fold_of[groups == unique[index]] = fold
        sizes[fold] += counts[index]
    return fold_of


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def train_deep(name: str, sequences: np.ndarray, labels: np.ndarray, num_classes: int, epochs: int, seed: int):
    """Trains one deep model for a fixed number of epochs with sign augmentation."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dataset = ASLKeypointDataset(list(sequences), list(labels), num_hands=2, is_preprocessed=True,
                                 augment=True, augmentation_cfg=SignAugmentation())
    # drop_last: the batch-norm layers cannot train on a final batch of one sample.
    loader = DataLoader(dataset, batch_size=16, shuffle=True, drop_last=True)
    model = DEEP_MODELS[name](input_dim=sequences.shape[2], num_classes=num_classes)
    trainer = ASLModelTrainer(model, num_classes=num_classes, device=torch.device("cpu"), lr=1.5e-3)
    trainer.fit(loader, None, epochs=epochs, verbose=False)
    return model.eval()


def deep_logits(model: torch.nn.Module, sequences: np.ndarray) -> torch.Tensor:
    with torch.no_grad():
        return model(torch.from_numpy(np.asarray(sequences, dtype=np.float32)))


def classical_features(sequences: np.ndarray) -> np.ndarray:
    return extract_trajectory_features_batch(list(sequences))


def augmented_copies(sequences: np.ndarray, labels: np.ndarray, copies: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """The original sequences plus `copies` augmented versions of each, for the classical models."""
    np.random.seed(seed)
    augment = SignAugmentation()
    extra = [augment(seq) for _ in range(copies) for seq in sequences]
    return np.concatenate([sequences, np.stack(extra)]) if extra else sequences, np.tile(labels, copies + 1)


def train_classical(name: str, sequences: np.ndarray, labels: np.ndarray, copies: int, seed: int):
    train_x, train_y = augmented_copies(sequences, labels, copies, seed)
    benchmarks = ASLBaselineBenchmarks([])
    fit = benchmarks.train_random_forest if name == "random_forest" else benchmarks.train_svc
    return fit(classical_features(train_x), train_y, random_state=seed)


def classical_probabilities(model, sequences: np.ndarray, num_classes: int) -> np.ndarray:
    probabilities = np.zeros((len(sequences), num_classes))
    probabilities[:, model.classes_] = model.predict_proba(classical_features(sequences))
    return probabilities


def run_fold(job: Dict) -> Dict:
    """Trains every single model on one training set; returns test logits / probabilities."""
    import logging
    logging.disable(logging.INFO)
    torch.set_num_threads(job["threads"])
    x, y = job["sequences"], job["labels"]
    train, test, classes = job["train"], job["test"], job["num_classes"]
    out = {"logits": {}, "probabilities": {}}
    for name in DEEP_MODELS:
        model = train_deep(name, x[train], y[train], classes, job["epochs"], job["seed"])
        out["logits"][name] = deep_logits(model, x[test]).numpy()
    for name in CLASSICAL_MODELS:
        model = train_classical(name, x[train], y[train], job["copies"], job["seed"])
        out["probabilities"][name] = classical_probabilities(model, x[test], classes)
    return out


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    return torch.softmax(torch.from_numpy(logits) / temperature, dim=1).numpy()


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------

def cross_validate(sequences, labels, signers, vocab, folds, repeats, epochs, copies, workers) -> Tuple[Dict, Dict]:
    """Runs both protocols; returns metrics per candidate and the out-of-fold logits."""
    num_classes = len(vocab)
    jobs, index = [], []
    for protocol in PROTOCOLS:
        for repeat in range(repeats):
            seed = 42 + repeat
            fold_of = (stratified_folds(labels, folds, seed) if protocol == "stratified"
                       else group_folds(signers, folds, seed))
            for fold in range(folds):
                jobs.append({"sequences": sequences, "labels": labels, "num_classes": num_classes,
                             "train": np.flatnonzero(fold_of != fold), "test": np.flatnonzero(fold_of == fold),
                             "epochs": epochs, "copies": copies, "seed": seed * 100 + fold, "threads": 1})
                index.append((protocol, repeat, fold))

    started = time.time()
    with ProcessPoolExecutor(workers) as pool:
        outputs = list(pool.map(run_fold, jobs))
    print(f"Trained {len(jobs)} folds x {len(SINGLE_MODELS)} models in {time.time() - started:.0f} s")

    results = {"protocol": {"folds": folds, "repeats": repeats, "epochs": epochs,
                            "classical_augmented_copies": copies, "num_samples": int(len(labels)),
                            "num_classes": num_classes, "num_signers": int(len(np.unique(signers)))}}
    two_handed = np.array([vocab[c] in TWO_HANDED_GLOSSES for c in range(num_classes)])
    oof_logits = {}
    for protocol in PROTOCOLS:
        fold_metrics = {name: [] for name in CANDIDATES}
        pooled = {name: [np.zeros((len(labels), num_classes)) for _ in range(repeats)] for name in CANDIDATES}
        logits = {name: [np.zeros((len(labels), num_classes), dtype=np.float32) for _ in range(repeats)]
                  for name in DEEP_MODELS}
        for job, (job_protocol, repeat, fold), out in zip(jobs, index, outputs):
            if job_protocol != protocol:
                continue
            test = job["test"]
            probabilities = {name: softmax(out["logits"][name]) for name in DEEP_MODELS}
            probabilities.update(out["probabilities"])
            probabilities["ensemble"] = ensemble_probabilities([probabilities[name] for name in DEEP_MODELS])
            for name in CANDIDATES:
                fold_metrics[name].append(classification_metrics(probabilities[name], labels[test]))
                pooled[name][repeat][test] = probabilities[name]
            for name in DEEP_MODELS:
                logits[name][repeat][test] = out["logits"][name]
        oof_logits[protocol] = {name: np.concatenate(parts) for name, parts in logits.items()}

        entries = {}
        first_correct = {name: pooled[name][0].argmax(1) == labels for name in CANDIDATES}
        for name in CANDIDATES:
            mean_correct = np.mean([p.argmax(1) == labels for p in pooled[name]], axis=0)
            per_class = np.array([mean_correct[labels == c].mean() if np.any(labels == c) else np.nan
                                  for c in range(num_classes)])
            top5 = np.mean([[labels[i] in np.argsort(p[i])[-5:] for i in range(len(labels))] for p in pooled[name]], axis=0)
            entries[name] = {
                "fold_summary": summarize_runs(fold_metrics[name]),
                "top_1_bootstrap_ci95": bootstrap_ci(mean_correct, seed=0),
                "top_5_pooled": float(top5.mean()),
                "per_class_top_1": {vocab[c]: float(per_class[c]) for c in range(num_classes)},
                "group_top_1": {"two_handed": float(np.nanmean(per_class[two_handed])),
                                "one_handed": float(np.nanmean(per_class[~two_handed]))},
                "ece": float(np.mean([expected_calibration_error(p, labels) for p in pooled[name]])),
            }
        best = max(CANDIDATES, key=lambda n: entries[n]["fold_summary"]["top_1_accuracy"]["mean"])
        confusion = np.zeros((num_classes, num_classes), dtype=int)
        for p in pooled[best]:
            np.add.at(confusion, (labels, p.argmax(1)), 1)
        results[protocol] = {
            "models": entries, "best_candidate": best,
            "mcnemar_vs_best": {name: mcnemar_exact(first_correct[best], first_correct[name])
                                for name in CANDIDATES if name != best},
            "best_confusion_matrix": confusion.tolist(),
        }
    return results, oof_logits


# ---------------------------------------------------------------------------
# Diagnosis: the Week 7 demo models on real clips
# ---------------------------------------------------------------------------

def synthetic_models_on_real_clips(clips: Dict[str, Dict], items: List[Dict], vocab: List[str],
                                   model_dir: str = "models/week7") -> Dict:
    """
    Top-1 / Top-5 accuracy on the real clips of the Week 7 checkpoints, which were trained
    on rendered hands and were what the webcam demo loaded before Week 9. The clips go
    through the Week 7 input path: whole clip, per-hand interpolation, wrist-centering
    and inter-hand displacement, without the body.
    """
    from src.keypoint_extractor import MediaPipeKeypointExtractor
    from src.preprocessor import preprocess_sequence

    week7_models = {"bigru": BiGRUClassifier, "tcn": TemporalConvNet, "transformer": TransformerClassifier,
                    "stgcn": STGCNClassifier, "adaptive_motion_stgcn": AdaptiveMotionSTGCNClassifier}
    sequences = []
    for item in items:
        clip = clips[item["video_id"]]
        hands = clip["hands"].copy()
        hands[..., [0, 2]] /= float(clip["aspect"])  # back to MediaPipe's normalized image coordinates
        frames = len(hands)
        trajectory = np.concatenate([
            MediaPipeKeypointExtractor.interpolate_missing_frames(
                list(hands[:, slot].reshape(frames, 63)), clip["presence"][:, slot], warn_if_empty=False)
            for slot in range(2)], axis=1)
        sequences.append(preprocess_sequence(trajectory, 30, num_hands=2))
    sequences = np.stack(sequences).astype(np.float32)
    labels = np.array([item["label_id"] for item in items])

    report = {}
    for name, architecture in week7_models.items():
        path = os.path.join(model_dir, f"{name}_two_hand_best.pth")
        if not os.path.exists(path):
            continue
        checkpoint = torch.load(path, map_location="cpu")
        model = architecture(input_dim=126, num_classes=len(vocab))
        model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
        metrics = classification_metrics(softmax(deep_logits(model.eval(), sequences).numpy()), labels)
        report[name] = {"top_1_accuracy": metrics["top_1_accuracy"], "top_5_accuracy": metrics["top_5_accuracy"]}
    for name in CLASSICAL_MODELS:
        path = os.path.join(model_dir, f"{name}_two_hand.joblib")
        if not os.path.exists(path):
            continue
        metrics = classification_metrics(classical_probabilities(joblib.load(path), sequences, len(vocab)), labels)
        report[name] = {"top_1_accuracy": metrics["top_1_accuracy"], "top_5_accuracy": metrics["top_5_accuracy"]}
    return report


# ---------------------------------------------------------------------------
# Final models
# ---------------------------------------------------------------------------

def _train_final_deep(job: Dict):
    import logging
    logging.disable(logging.INFO)
    torch.set_num_threads(job["threads"])
    model = train_deep(job["name"], job["sequences"], job["labels"], job["num_classes"], job["epochs"], 42)
    return job["name"], model.state_dict(), count_parameters(model)


def train_final_models(sequences, labels, vocab, epochs, copies, temperatures, workers) -> Dict:
    """Trains every model on all given clips and saves it with its temperature to models/week9."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    num_classes = len(vocab)
    registry = {}
    jobs = [{"name": name, "sequences": sequences, "labels": labels, "num_classes": num_classes,
             "epochs": epochs, "threads": max(1, (os.cpu_count() or 4) // (2 * len(DEEP_MODELS)))}
            for name in DEEP_MODELS]
    with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
        for name, state, parameters in pool.map(_train_final_deep, jobs):
            path = MODEL_DIR / f"{name}.pth"
            torch.save({"model_state_dict": state, "input_dim": int(sequences.shape[2]), "num_classes": num_classes,
                        "temperature": temperatures[name], "epochs": epochs}, path)
            registry[name] = {"path": path.as_posix(), "temperature": temperatures[name], "parameters": parameters}
    for name in CLASSICAL_MODELS:
        path = MODEL_DIR / f"{name}.joblib"
        joblib.dump(train_classical(name, sequences, labels, copies, 42), path)
        registry[name] = {"path": path.as_posix(), "temperature": 1.0}
    return registry


def main():
    parser = argparse.ArgumentParser(description="Run the Week 9 real-video evaluation and train the demo models.")
    parser.add_argument("--manifest", default="data/wlasl_videos/manifest.json")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--classical-copies", type=int, default=8)
    parser.add_argument("--workers", type=int, default=max(1, min(20, (os.cpu_count() or 4) - 2)),
                        help="Parallel training processes (one thread each)")
    parser.add_argument("--skip-cv", action="store_true",
                        help="Only retrain the final models (e.g. after recording your own samples).")
    parser.add_argument("--output", default="data/processed/benchmark_results_week9.json")
    args = parser.parse_args()

    vocab = load_vocabulary("config/vocabulary.json")
    with open(args.manifest, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    clips = load_or_extract(manifest)

    sequences, labels, signers, kept = [], [], [], []
    for item in manifest:
        features = build_features(clips[item["video_id"]]) if item["video_id"] in clips else None
        if features is None:
            print(f"  no sign found in {item['video_id']} ({item['gloss']}); skipped")
            continue
        sequences.append(features)
        labels.append(item["label_id"])
        signers.append(item["signer_id"])
        kept.append(item)
    sequences, labels, signers = np.stack(sequences), np.array(labels), np.array(signers)
    per_gloss = np.bincount(labels, minlength=len(vocab))
    print(f"Real WLASL clips: {len(labels)} from {len(np.unique(signers))} signers; "
          f"{per_gloss.min()}-{per_gloss.max()} clips per gloss")

    results = {}
    if os.path.exists(args.output):
        with open(args.output, "r", encoding="utf-8") as handle:
            results = json.load(handle)
    results["data"] = {"clips": int(len(labels)), "signers": int(len(np.unique(signers))),
                       "clips_per_gloss": {vocab[c]: int(per_gloss[c]) for c in range(len(vocab))}}

    print("\n=== Week 7 demo models (trained on rendered hands) on the real clips ===")
    results["synthetic_models_on_real_clips"] = synthetic_models_on_real_clips(clips, kept, vocab)
    for name, entry in results["synthetic_models_on_real_clips"].items():
        print(f"  {name:<24} Top-1 {entry['top_1_accuracy']*100:5.1f}%   Top-5 {entry['top_5_accuracy']*100:5.1f}%"
              f"   (chance: {100 / len(vocab):.1f}% / {500 / len(vocab):.1f}%)")

    temperatures = {name: results.get("temperatures", {}).get(name, 1.0) for name in DEEP_MODELS}
    if not args.skip_cv:
        print("\n=== Cross-validation on real clips ===")
        cv, oof_logits = cross_validate(sequences, labels, signers, vocab, args.folds, args.repeats,
                                        args.epochs, args.classical_copies, args.workers)
        results.update(cv)
        # Calibrate on signer-independent out-of-fold logits: the demo user is a new signer.
        repeated_labels = torch.from_numpy(np.tile(labels, args.repeats))
        for name in DEEP_MODELS:
            scaler = TemperatureScaler().fit(torch.from_numpy(oof_logits["signer_independent"][name]), repeated_labels)
            temperatures[name] = scaler.temperature
        results["temperatures"] = temperatures
        for protocol in PROTOCOLS:
            print(f"\n{protocol} Top-1 (mean ± std over {args.folds * args.repeats} folds):")
            entries = results[protocol]["models"]
            for name in sorted(entries, key=lambda n: -entries[n]["fold_summary"]["top_1_accuracy"]["mean"]):
                top1 = entries[name]["fold_summary"]["top_1_accuracy"]
                test = results[protocol]["mcnemar_vs_best"].get(name)
                print(f"  {name:<24} {top1['mean']*100:6.2f}% ± {top1['std']*100:5.2f}%   "
                      f"Top-5 {entries[name]['top_5_pooled']*100:5.1f}%" +
                      (f"   McNemar vs best p={test['p_value']:.3f}" if test else "   <- best"))

    print("\n=== Final models ===")
    user_sequences, user_labels = load_user_samples(vocab)
    train_x, train_y = sequences, labels
    if user_sequences:
        train_x = np.concatenate([sequences, np.stack(user_sequences)])
        train_y = np.concatenate([labels, np.array(user_labels)])
        print(f"Adding {len(user_labels)} of your own recordings from {USER_SAMPLE_DIR}")
    registry = train_final_models(train_x, train_y, vocab, args.epochs, args.classical_copies, temperatures, args.workers)

    from src.live_recognizer import SignRecognizer, replay_video

    selected = results.get("signer_independent", {}).get("best_candidate", "ensemble")
    selection = {
        "candidate": selected, "vocabulary": vocab, "models": registry,
        "ensemble_members": list(DEEP_MODELS),
        "fusion": "mean of temperature-scaled probabilities",
        "features": "body-anchored (30, 126), src.sign_features.build_features",
        "training_clips": {"wlasl": int(len(labels)), "user": int(len(user_labels))},
    }
    if "signer_independent" in results:
        entry = results["signer_independent"]["models"][selected]
        selection["signer_independent_top_1"] = entry["fold_summary"]["top_1_accuracy"]
        selection["signer_independent_top_5"] = entry["top_5_pooled"]
    with open(MODEL_DIR / "best_model.json", "w", encoding="utf-8") as handle:
        json.dump(selection, handle, indent=2)

    print("\n=== Verification of saved models ===")
    recognizer = SignRecognizer(str(MODEL_DIR))
    verification = {"training_set_top_1": {}}
    for name in recognizer.candidates:
        probabilities = np.stack([recognizer.predict(seq, name) for seq in train_x])
        verification["training_set_top_1"][name] = float(np.mean(probabilities.argmax(1) == train_y))
        print(f"  {name:<24} reloaded from disk; training-set Top-1 {verification['training_set_top_1'][name]*100:5.1f}%")

    print("\n=== Replay of the videos through the live demo code ===")
    from src.body_extractor import SignLandmarkExtractor
    extractor = SignLandmarkExtractor(pose_every=2)
    rng = np.random.default_rng(0)
    replay = [kept[i] for i in rng.choice(len(kept), size=min(60, len(kept)), replace=False)]
    found = agree = correct = 0
    for item in replay:
        offline = int(recognizer.predict(build_features(clips[item["video_id"]])).argmax())
        live = replay_video(item["video_path"], extractor, recognizer, item["frame_start"], item["frame_end"])
        if live:
            found += 1
            agree += int(live[-1]["index"] == offline)
            correct += int(live[-1]["index"] == item["label_id"])
    extractor.close()
    verification["live_replay"] = {"videos": len(replay), "sign_detected": found,
                                   "same_as_offline": agree, "correct": correct}
    print(f"  {found}/{len(replay)} videos produced a sign; {agree} gave the same word as the offline path; "
          f"{correct} correct (these clips were in the training set)")
    results["verification"] = verification
    results["selected_model"] = selection

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(f"\nWeek 9 complete. Results: {args.output}; demo models: {MODEL_DIR}")


if __name__ == "__main__":
    main()
