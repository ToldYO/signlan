"""
Downloads the real WLASL video clips of the 30-gloss vocabulary.

Reads data/annotations/wlasl_30_subset.json (written by the Week 1 pipeline), fetches every
clip that is hosted as a plain video file, checks that OpenCV can decode it, and writes
data/wlasl_videos/manifest.json with the gloss, official split and signer of each clip.

YouTube clips are fetched only if the optional yt-dlp package is installed. Flash (.swf)
clips are skipped. WLASL is released for academic and computational use only.
"""
import argparse
import json
import os
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import cv2

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data_ingestion import load_vocabulary

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
MIN_FRAMES = 8


def is_youtube(url: str) -> bool:
    host = urllib.parse.urlparse(url).netloc
    return "youtube.com" in host or "youtu.be" in host


def decodable_frames(path: Path) -> int:
    """Number of frames OpenCV can read from a video file (0 if it cannot be opened)."""
    capture = cv2.VideoCapture(str(path))
    count = 0
    while capture.isOpened() and capture.grab():
        count += 1
    capture.release()
    return count


def fetch_direct(url: str, path: Path, timeout: float) -> None:
    parts = urllib.parse.urlparse(url)
    request = urllib.request.Request(url, headers={
        "User-Agent": USER_AGENT, "Referer": f"{parts.scheme}://{parts.netloc}/",
    })
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read()
    path.write_bytes(data)


def fetch_youtube(url: str, path: Path) -> None:
    import yt_dlp  # optional dependency

    options = {"format": "18/best[height<=480][ext=mp4]/best[ext=mp4]", "outtmpl": str(path),
               "quiet": True, "no_warnings": True, "noprogress": True, "max_filesize": 150 * 2 ** 20}
    with yt_dlp.YoutubeDL(options) as downloader:
        downloader.download([url])


def download_instance(instance: Dict, output_dir: Path, timeout: float, youtube: bool) -> Optional[str]:
    """Downloads one clip; returns None on success or a short reason for the failure."""
    path = output_dir / f"{instance['video_id']}.mp4"
    if path.exists() and decodable_frames(path) >= MIN_FRAMES:
        return None
    url = instance["url"]
    try:
        if url.lower().endswith(".swf"):
            return "flash clip"
        if is_youtube(url):
            if not youtube:
                return "youtube (yt-dlp not installed)"
            fetch_youtube(url, path)
        else:
            fetch_direct(url, path, timeout)
    except Exception as error:  # noqa: BLE001 - dead links raise many error types
        path.unlink(missing_ok=True)
        return f"{type(error).__name__}: {str(error)[:80]}"
    if not path.exists() or decodable_frames(path) < MIN_FRAMES:
        path.unlink(missing_ok=True)
        return "not a decodable video"
    return None


def signer_ids(full_annotations: str) -> Dict[str, int]:
    """video_id -> signer_id from the full WLASL annotation file (empty if it is missing)."""
    if not os.path.exists(full_annotations):
        return {}
    with open(full_annotations, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    return {inst["video_id"]: inst.get("signer_id", -1) for item in data for inst in item["instances"]}


def main():
    parser = argparse.ArgumentParser(description="Download the real WLASL clips of the 30-gloss vocabulary.")
    parser.add_argument("--subset", default="data/annotations/wlasl_30_subset.json")
    parser.add_argument("--full-annotations", default="data/annotations/WLASL_v0.3.json")
    parser.add_argument("--output-dir", default="data/wlasl_videos")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--timeout", type=float, default=40.0)
    args = parser.parse_args()

    try:
        import yt_dlp  # noqa: F401
        youtube = True
    except ImportError:
        youtube = False
        print("yt-dlp is not installed: YouTube clips are skipped (pip install yt-dlp to include them).")

    vocab = load_vocabulary("config/vocabulary.json")
    with open(args.subset, "r", encoding="utf-8") as handle:
        subset = json.load(handle)
    signers = signer_ids(args.full_annotations)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    instances: List[Dict] = []
    for item in subset["data"]:
        for inst in item["instances"]:
            instances.append({**inst, "gloss": item["gloss"], "label_id": vocab.index(item["gloss"])})

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        failures = list(pool.map(lambda inst: download_instance(inst, output_dir, args.timeout, youtube), instances))

    manifest, by_host = [], {}
    for inst, failure in zip(instances, failures):
        host = urllib.parse.urlparse(inst["url"]).netloc
        ok, total = by_host.get(host, (0, 0))
        by_host[host] = (ok + (failure is None), total + 1)
        if failure is None:
            manifest.append({
                "gloss": inst["gloss"], "label_id": inst["label_id"], "video_id": inst["video_id"],
                "video_path": str(output_dir / f"{inst['video_id']}.mp4"), "split": inst["split"],
                "signer_id": signers.get(inst["video_id"], -1),
                "frame_start": inst["frame_start"], "frame_end": inst["frame_end"],
                "source": host,
            })
    with open(output_dir / "manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    print(f"Downloaded {len(manifest)}/{len(instances)} clips to {output_dir}")
    for host, (ok, total) in sorted(by_host.items(), key=lambda kv: -kv[1][1]):
        print(f"  {host:<36} {ok:>3}/{total}")
    reasons = {}
    for failure in failures:
        if failure:
            reasons[failure.split(":")[0]] = reasons.get(failure.split(":")[0], 0) + 1
    print("Failures:", reasons)
    per_gloss = {word: sum(m["gloss"] == word for m in manifest) for word in vocab}
    print("Clips per gloss:", per_gloss)


if __name__ == "__main__":
    main()
