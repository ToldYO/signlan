"""
Week 10: more signers. Trains the demo models on WLASL + ASL Citizen (+ your own recordings).

Week 9 trained on 149 WLASL clips (about 5 per word). Week 10 adds the ASL Citizen clips of
the vocabulary (scripts/download_asl_citizen_subset.py): about 30 webcam recordings per
word by 46 everyday signers, which is much closer to the live demo.

1. Cross-dataset test: the Week 9 models (WLASL only) on every ASL Citizen clip. No ASL
   Citizen signer was seen in training, so this measures accuracy on new webcam users.
2. Signer-independent cross-validation on the combined data: 5 folds repeated twice, all
   clips of a signer in the same fold. Accuracy is also reported per dataset.
3. Final models on all clips, calibrated on the out-of-fold logits, saved to models/week10.

EAT and FOOD are the same sign in ASL, so by default they are merged into one class,
"eat / food" (--keep-food-eat-separate restores 30 classes).

The ASL Citizen data may not be redistributed (Microsoft Research License): its landmark
cache is stored next to the videos, outside the repository.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from scripts import run_week9_pipeline as week9
from scripts.run_week9_pipeline import (
    CANDIDATES, CLASSICAL_MODELS, DEEP_MODELS, LANDMARK_CACHE, group_folds, load_or_extract, run_fold, softmax,
)
from src.calibration import TemperatureScaler, expected_calibration_error
from src.data_ingestion import load_vocabulary
from src.evaluation import bootstrap_ci, classification_metrics, ensemble_probabilities, mcnemar_exact, summarize_runs
from src.sign_features import build_features

MODEL_DIR = Path("models/week10")
WLASL_MANIFEST = "data/wlasl_videos/manifest.json"
ASL_CITIZEN_MANIFEST = str(Path.home() / "datasets" / "asl_citizen" / "manifest.json")
MERGED = {"eat": "eat / food", "food": "eat / food"}


def build_vocabulary(merge_food_eat: bool) -> Tuple[List[str], Dict[str, int]]:
    """Class names and a word -> class index map (several words can share a class)."""
    words = load_vocabulary("config/vocabulary.json")
    classes, index = [], {}
    for word in words:
        name = MERGED.get(word, word) if merge_food_eat else word
        if name not in classes:
            classes.append(name)
        index[word] = classes.index(name)
    return classes, index


def cache_for(manifest_path: str) -> str:
    """WLASL keeps the Week 9 cache; other datasets cache next to their manifest."""
    if Path(manifest_path).resolve() == Path(WLASL_MANIFEST).resolve():
        return LANDMARK_CACHE
    return str(Path(manifest_path).with_name("landmarks.npz"))


def load_dataset(manifests: List[str], word_index: Dict[str, int], workers: int):
    """Features, labels, signer ids (prefixed by dataset), sources, items and raw clips."""
    sequences, labels, signers, sources, items, clips = [], [], [], [], [], {}
    for path in manifests:
        if not os.path.exists(path):
            print(f"  {path} not found; skipped")
            continue
        with open(path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        source = manifest[0].get("source", "wlasl") if manifest else "wlasl"
        source = "asl_citizen" if source == "asl_citizen" else "wlasl"
        dataset_clips = load_or_extract(manifest, cache_for(path), workers)
        skipped = 0
        for item in manifest:
            clip = dataset_clips.get(item["video_id"])
            features = build_features(clip) if clip is not None else None
            if features is None:
                skipped += 1
                continue
            clips[item["video_id"]] = clip
            sequences.append(features)
            labels.append(word_index[item["gloss"]])
            signers.append(f"{source}-{item['signer_id']}" if source == "wlasl" else str(item["signer_id"]))
            sources.append(source)
            items.append(item)
        print(f"  {source}: {len(manifest) - skipped} clips used, {skipped} without a detectable sign")
    return (np.stack(sequences), np.array(labels), np.array(signers), np.array(sources), items, clips)


def cross_dataset_test(sequences, labels, sources, word_index, classes, model_dir="models/week9") -> Dict:
    """The WLASL-only Week 9 models on the ASL Citizen clips (all signers unseen)."""
    from src.live_recognizer import SignRecognizer

    if not os.path.exists(os.path.join(model_dir, "best_model.json")):
        return {}
    recognizer = SignRecognizer(model_dir)
    # Week 9 classes are the original 30 words; map them onto the (possibly merged) classes.
    to_class = np.array([word_index[word] for word in recognizer.vocab])
    test = np.flatnonzero(sources == "asl_citizen")
    report = {}
    for name in recognizer.candidates:
        word_probabilities = np.stack([recognizer.predict(sequences[i], name) for i in test])
        probabilities = np.zeros((len(test), len(classes)))
        for word, cls in enumerate(to_class):
            probabilities[:, cls] += word_probabilities[:, word]
        metrics = classification_metrics(probabilities, labels[test])
        report[name] = {"top_1_accuracy": metrics["top_1_accuracy"], "top_5_accuracy": metrics["top_5_accuracy"],
                        "macro_f1": metrics["macro_f1"], "clips": int(len(test))}
    return report


def cross_validate(sequences, labels, signers, sources, classes, folds, repeats, epochs, copies, workers):
    """Signer-independent CV over both datasets; metrics overall and per dataset."""
    num_classes = len(classes)
    jobs = []
    for repeat in range(repeats):
        fold_of = group_folds(signers, folds, 42 + repeat)
        for fold in range(folds):
            jobs.append({"sequences": sequences, "labels": labels, "num_classes": num_classes,
                         "train": np.flatnonzero(fold_of != fold), "test": np.flatnonzero(fold_of == fold),
                         "epochs": epochs, "copies": copies, "seed": (42 + repeat) * 100 + fold,
                         "threads": max(1, (os.cpu_count() or 4) // min(workers, folds * repeats)),
                         "repeat": repeat})
    started = time.time()
    with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
        outputs = list(pool.map(run_fold, jobs))
    print(f"Trained {len(jobs)} folds x {len(DEEP_MODELS) + len(CLASSICAL_MODELS)} models in {time.time() - started:.0f} s")

    pooled = {name: [np.zeros((len(labels), num_classes)) for _ in range(repeats)] for name in CANDIDATES}
    logits = {name: [np.zeros((len(labels), num_classes), dtype=np.float32) for _ in range(repeats)] for name in DEEP_MODELS}
    fold_metrics = {name: [] for name in CANDIDATES}
    for job, out in zip(jobs, outputs):
        test, repeat = job["test"], job["repeat"]
        probabilities = {name: softmax(out["logits"][name]) for name in DEEP_MODELS}
        probabilities.update(out["probabilities"])
        probabilities["ensemble"] = ensemble_probabilities([probabilities[name] for name in DEEP_MODELS])
        for name in CANDIDATES:
            fold_metrics[name].append(classification_metrics(probabilities[name], labels[test]))
            pooled[name][repeat][test] = probabilities[name]
        for name in DEEP_MODELS:
            logits[name][repeat][test] = out["logits"][name]

    entries = {}
    first_correct = {name: pooled[name][0].argmax(1) == labels for name in CANDIDATES}
    for name in CANDIDATES:
        correct = np.mean([p.argmax(1) == labels for p in pooled[name]], axis=0)
        top5 = np.mean([[labels[i] in np.argsort(p[i])[-5:] for i in range(len(labels))] for p in pooled[name]], axis=0)
        per_class = np.array([correct[labels == c].mean() for c in range(num_classes)])
        entries[name] = {
            "fold_summary": summarize_runs(fold_metrics[name]),
            "top_1": float(correct.mean()), "top_1_bootstrap_ci95": bootstrap_ci(correct, seed=0),
            "top_5": float(top5.mean()),
            "by_dataset": {source: {"top_1": float(correct[sources == source].mean()),
                                    "top_5": float(top5[sources == source].mean()),
                                    "clips": int(np.sum(sources == source))}
                           for source in np.unique(sources)},
            "per_class_top_1": {classes[c]: float(per_class[c]) for c in range(num_classes)},
            "ece": float(np.mean([expected_calibration_error(p, labels) for p in pooled[name]])),
        }
    best = max(CANDIDATES, key=lambda n: entries[n]["top_1"])
    confusion = np.zeros((num_classes, num_classes), dtype=int)
    for p in pooled[best]:
        np.add.at(confusion, (labels, p.argmax(1)), 1)
    results = {
        "protocol": {"folds": folds, "repeats": repeats, "epochs": epochs, "classical_augmented_copies": copies,
                     "grouping": "signer", "num_samples": int(len(labels)), "num_signers": int(len(np.unique(signers)))},
        "models": entries, "best_candidate": best,
        "mcnemar_vs_best": {name: mcnemar_exact(first_correct[best], first_correct[name])
                            for name in CANDIDATES if name != best},
        "best_confusion_matrix": confusion.tolist(),
    }
    return results, {name: np.concatenate(parts) for name, parts in logits.items()}


def main():
    parser = argparse.ArgumentParser(description="Week 10: train the demo models on WLASL + ASL Citizen.")
    parser.add_argument("--manifests", nargs="+", default=[WLASL_MANIFEST, ASL_CITIZEN_MANIFEST])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--classical-copies", type=int, default=2)
    parser.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 4) // 3)))
    parser.add_argument("--keep-food-eat-separate", action="store_true")
    parser.add_argument("--skip-cv", action="store_true",
                        help="Only retrain the final models (e.g. after recording your own samples).")
    parser.add_argument("--output", default="data/processed/benchmark_results_week10.json")
    args = parser.parse_args()

    classes, word_index = build_vocabulary(not args.keep_food_eat_separate)
    print(f"{len(classes)} classes" + ("" if args.keep_food_eat_separate else " (EAT and FOOD merged)"))
    sequences, labels, signers, sources, items, clips = load_dataset(args.manifests, word_index, workers=16)
    per_class = np.bincount(labels, minlength=len(classes))
    print(f"Total: {len(labels)} clips from {len(np.unique(signers))} signers; {per_class.min()}-{per_class.max()} per class")

    results = {}
    if os.path.exists(args.output):
        with open(args.output, "r", encoding="utf-8") as handle:
            results = json.load(handle)
    results["data"] = {"classes": classes, "clips": int(len(labels)), "signers": int(len(np.unique(signers))),
                       "clips_by_dataset": {s: int(np.sum(sources == s)) for s in np.unique(sources)},
                       "clips_per_class": {classes[c]: int(per_class[c]) for c in range(len(classes))}}

    if "asl_citizen" in sources:
        print("\n=== Week 9 models (WLASL only) on the ASL Citizen signers ===")
        results["cross_dataset"] = cross_dataset_test(sequences, labels, sources, word_index, classes)
        for name, entry in results["cross_dataset"].items():
            print(f"  {name:<24} Top-1 {entry['top_1_accuracy']*100:5.1f}%   Top-5 {entry['top_5_accuracy']*100:5.1f}%")

    temperatures = {name: results.get("temperatures", {}).get(name, 1.0) for name in DEEP_MODELS}
    if not args.skip_cv:
        print("\n=== Signer-independent cross-validation on all clips ===")
        cv, oof = cross_validate(sequences, labels, signers, sources, classes, args.folds, args.repeats,
                                 args.epochs, args.classical_copies, args.workers)
        results["signer_independent"] = cv
        repeated = torch.from_numpy(np.tile(labels, args.repeats))
        temperatures = {name: TemperatureScaler().fit(torch.from_numpy(oof[name]), repeated).temperature
                        for name in DEEP_MODELS}
        results["temperatures"] = temperatures
        entries = cv["models"]
        print(f"Top-1 on unseen signers (pooled over {args.repeats} repeats):")
        for name in sorted(entries, key=lambda n: -entries[n]["top_1"]):
            test = cv["mcnemar_vs_best"].get(name)
            by = entries[name]["by_dataset"]
            print(f"  {name:<24} {entries[name]['top_1']*100:5.1f}%  Top-5 {entries[name]['top_5']*100:5.1f}%  " +
                  "  ".join(f"{s} {v['top_1']*100:5.1f}%" for s, v in by.items()) +
                  (f"   McNemar vs best p={test['p_value']:.3f}" if test else "   <- best"))

    print("\n=== Final models ===")
    week9.MODEL_DIR = MODEL_DIR  # train_final_models saves to week9.MODEL_DIR
    train_x, train_y = sequences, labels
    user_sequences, user_words = week9.load_user_samples(load_vocabulary("config/vocabulary.json"))
    if user_sequences:
        vocab30 = load_vocabulary("config/vocabulary.json")
        user_labels = [word_index[vocab30[w]] for w in user_words]
        train_x = np.concatenate([sequences, np.stack(user_sequences)])
        train_y = np.concatenate([labels, np.array(user_labels)])
        print(f"Adding {len(user_labels)} of your own recordings from {week9.USER_SAMPLE_DIR}")
    registry = week9.train_final_models(train_x, train_y, classes, args.epochs, args.classical_copies,
                                        temperatures, args.workers)
    selected = results.get("signer_independent", {}).get("best_candidate", "ensemble")
    selection = {
        "candidate": selected, "vocabulary": classes, "models": registry, "ensemble_members": list(DEEP_MODELS),
        "fusion": "mean of temperature-scaled probabilities",
        "features": "body-anchored (30, 126), src.sign_features.build_features",
        "training_clips": {**results["data"]["clips_by_dataset"], "user": int(len(train_y) - len(labels))},
    }
    if "signer_independent" in results:
        selection["signer_independent_top_1"] = results["signer_independent"]["models"][selected]["top_1"]
    with open(MODEL_DIR / "best_model.json", "w", encoding="utf-8") as handle:
        json.dump(selection, handle, indent=2)

    print("\n=== Verification ===")
    from src.body_extractor import SignLandmarkExtractor
    from src.live_recognizer import SignRecognizer, replay_video
    recognizer = SignRecognizer(str(MODEL_DIR))
    training_top1 = float(np.mean([recognizer.predict(x).argmax() == y for x, y in zip(train_x, train_y)]))
    print(f"  {selected} reloaded from disk; training-set Top-1 {training_top1*100:.1f}%")
    extractor = SignLandmarkExtractor(pose_every=2)
    rng = np.random.default_rng(0)
    replay = [items[i] for i in rng.choice(len(items), size=min(40, len(items)), replace=False)]
    found = agree = 0
    for item in replay:
        offline = int(recognizer.predict(build_features(clips[item["video_id"]])).argmax())
        live = replay_video(item["video_path"], extractor, recognizer, item["frame_start"], item["frame_end"])
        found += int(bool(live))
        agree += int(bool(live) and live[-1]["index"] == offline)
    extractor.close()
    results["verification"] = {"training_set_top_1": training_top1,
                               "live_replay": {"videos": len(replay), "sign_detected": found, "same_as_offline": agree}}
    print(f"  live replay: {found}/{len(replay)} videos produced a sign; {agree} matched the offline prediction")
    results["selected_model"] = selection

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(f"\nWeek 10 complete. Results: {args.output}; demo models: {MODEL_DIR}")


if __name__ == "__main__":
    main()
