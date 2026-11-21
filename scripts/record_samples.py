"""
Records your own examples of the 30 signs, to adapt the demo models to you.

The script shows one word at a time. Start with your hands down, raise them, make the
sign once, and lower them again; the recording is cut and saved automatically and the
next repetition (or word) comes up. Only hand and body landmarks are stored, never video.

Afterwards run:   python scripts/run_week9_pipeline.py --skip-cv
which retrains the demo models on the WLASL clips plus your recordings (about 5 minutes).

Keys:  'r' redo the last recording | 's' skip this word | 'q' save and quit
You can stop at any time and continue later; finished words are skipped.
"""

import argparse
import glob
import os
import sys
import time
from typing import List

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from scripts.demo_webcam import draw_tracking
from scripts.run_week9_pipeline import CLIP_KEYS, USER_SAMPLE_DIR
from src.body_extractor import SignLandmarkExtractor
from src.data_ingestion import load_vocabulary
from src.live_recognizer import SignSegmenter
from src.sign_features import build_features

WINDOW_TITLE = "Record your signs"


def sample_files(word: str, sample_dir: str) -> List[str]:
    return sorted(glob.glob(os.path.join(sample_dir, f"{word.replace(' ', '_')}__*.npz")))


def save_sample(clip, word: str, sample_dir: str) -> str:
    os.makedirs(sample_dir, exist_ok=True)
    path = os.path.join(sample_dir, f"{word.replace(' ', '_')}__{int(time.time() * 1000)}.npz")
    np.savez_compressed(path, gloss=word, **{key: clip[key] for key in CLIP_KEYS})
    return path


def main():
    parser = argparse.ArgumentParser(description="Record your own examples of the vocabulary signs.")
    parser.add_argument("--reps", type=int, default=5, help="Recordings per word")
    parser.add_argument("--words", nargs="*", default=None, help="Only these words (default: all 30)")
    parser.add_argument("--cam", type=int, default=0)
    parser.add_argument("--sample-dir", default=USER_SAMPLE_DIR)
    args = parser.parse_args()

    vocab = load_vocabulary("config/vocabulary.json")
    words = [w for w in (args.words or vocab) if w in vocab]
    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        print(f"Error: Could not open camera device {args.cam}.")
        return

    extractor = SignLandmarkExtractor(pose_every=2)
    segmenter = SignSegmenter(frame_floor=0.9)
    font = cv2.FONT_HERSHEY_SIMPLEX
    last_saved, message, message_until = None, "", 0.0
    word_index, quit_requested = 0, False

    while word_index < len(words) and not quit_requested:
        word = words[word_index]
        done = len(sample_files(word, args.sample_dir))
        if done >= args.reps:
            word_index += 1
            continue

        ret, frame = cap.read()
        if not ret:
            break
        now = time.perf_counter()
        detection = extractor.detect(frame)
        clip = segmenter.update(detection, now)
        if clip is not None:
            if build_features(clip) is not None:
                last_saved = save_sample(clip, word, args.sample_dir)
                message, message_until = "Saved", now + 1.0
            else:
                message, message_until = "Too short, try again", now + 1.5

        frame = cv2.flip(frame, 1)
        draw_tracking(frame, detection, segmenter)
        h, w, _ = frame.shape
        cv2.rectangle(frame, (0, 0), (w, 92), (20, 20, 20), -1)
        cv2.putText(frame, f"Sign:  {word.upper()}", (16, 42), font, 1.1, (0, 255, 255), 2)
        cv2.putText(frame, f"recording {min(done + 1, args.reps)} of {args.reps}   |   word {word_index + 1} of {len(words)}",
                    (16, 76), font, 0.55, (220, 220, 220), 1)
        if segmenter.signing:
            status, color = "RECORDING... lower your hands when done", (80, 80, 255)
        elif now < message_until:
            status, color = message, (120, 255, 120)
        elif segmenter.body_frame() is None:
            status, color = "Show your face and shoulders", (0, 165, 255)
        else:
            status, color = "Hands down, then raise them and sign once", (255, 255, 255)
        cv2.putText(frame, status, (16, h - 16), font, 0.65, color, 2)
        cv2.putText(frame, "r = redo last   s = skip word   q = quit", (w - 330, 76), font, 0.45, (170, 170, 170), 1)

        cv2.imshow(WINDOW_TITLE, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            quit_requested = True
        elif key == ord('s'):
            word_index += 1
            segmenter.reset()
        elif key == ord('r') and last_saved and os.path.exists(last_saved):
            os.remove(last_saved)
            redo_word = os.path.basename(last_saved).split("__")[0].replace("_", " ")
            word_index = words.index(redo_word) if redo_word in words else word_index
            last_saved = None
            segmenter.reset()
            message, message_until = "Removed the last recording", now + 1.5

    cap.release()
    extractor.close()
    cv2.destroyAllWindows()
    total = sum(len(sample_files(w, args.sample_dir)) for w in vocab)
    print(f"{total} recordings in {args.sample_dir}.")
    print("Now retrain the demo models:  python scripts/run_week9_pipeline.py --skip-cv")


if __name__ == "__main__":
    main()
