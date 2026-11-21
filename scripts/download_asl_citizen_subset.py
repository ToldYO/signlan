"""
Downloads the ASL Citizen clips of the 30-word vocabulary (Week 10).

ASL Citizen (Desai et al., 2023; Microsoft Research) has 83,399 webcam videos of 2,731
signs by 52 signers, recorded at home on ordinary webcams, which is much closer to the live
demo than the dictionary-style WLASL clips. It is distributed as one 43 GB zip. This
script reads the zip's index over HTTP and fetches only the videos of our words (about
0.5 MB each), using HTTP range requests, so the full archive is never downloaded.

License: Microsoft Research License Terms (see use.txt in the archive): non-commercial
research use only, and the data and anything derived from it must NOT be redistributed.
The videos are therefore saved OUTSIDE the project folder by default (they also stay out of
OneDrive), and the derived landmark cache is git-ignored. Do not commit either.
"""
import argparse
import csv
import io
import json
import os
import re
import sys
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data_ingestion import load_vocabulary

ARCHIVE_URL = "https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip"
DEFAULT_OUTPUT = Path.home() / "datasets" / "asl_citizen"
USER_AGENT = {"User-Agent": "Mozilla/5.0"}

# Vocabulary word -> ASL Citizen glosses. Numbered glosses are different sign variants;
# both are fetched, and scripts/run_week9_pipeline.py keeps only the variants that match
# how the word is signed in WLASL (see --asl-citizen-variants there).
# FOOD has no ASL Citizen entry: in ASL it is the same sign as EAT.
GLOSS_MAP: Dict[str, List[str]] = {
    "hello": ["HELLO"], "thank you": ["THANKYOU"], "please": ["PLEASE"], "yes": ["YES"], "no": ["NO"],
    "sorry": ["SORRY"], "goodbye": ["BYE"], "drink": ["DRINK1", "DRINK2"], "eat": ["EAT1", "EAT2"],
    "help": ["HELP"], "want": ["WANT1", "WANT2"], "like": ["LIKE"], "stop": ["STOP"], "go": ["GO"],
    "see": ["SEE"], "come": ["COME"], "need": ["NEED"], "water": ["WATER"], "food": [],
    "friend": ["FRIEND"], "family": ["FAMILY"], "house": ["HOUSE"], "school": ["SCHOOL"], "book": ["BOOK"],
    "computer": ["COMPUTER"], "good": ["GOOD"], "bad": ["BAD"], "happy": ["HAPPY"], "sad": ["SAD"],
    "more": ["MORE"],
}


class HTTPRangeFile(io.RawIOBase):
    """Read-only, seekable file over HTTP range requests (enough for zipfile's index)."""

    def __init__(self, url: str, timeout: float = 120.0):
        self.url, self.timeout, self.pos = url, timeout, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers=USER_AGENT),
                                    timeout=timeout) as response:
            self.size = int(response.headers["Content-Length"])
            if response.headers.get("Accept-Ranges") != "bytes":
                raise IOError("The server does not support range requests.")

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: offset, io.SEEK_CUR: self.pos + offset, io.SEEK_END: self.size + offset}[whence]
        return self.pos

    def read_range(self, start: int, length: int) -> bytes:
        end = min(self.size, start + length) - 1
        request = urllib.request.Request(self.url, headers={**USER_AGENT, "Range": f"bytes={start}-{end}"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    if response.status != 206:
                        raise IOError(f"range request ignored (HTTP {response.status})")
                    return response.read()
            except (OSError, IOError):
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        return b""

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        data = self.read_range(self.pos, n)
        self.pos += len(data)
        return data

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


def fetch_member(remote: HTTPRangeFile, info: zipfile.ZipInfo) -> bytes:
    """Downloads and decompresses one archive member, checking its CRC."""
    # Local file header: 30 fixed bytes, then the file name and an extra field.
    header = remote.read_range(info.header_offset, 30)
    name_length = int.from_bytes(header[26:28], "little")
    extra_length = int.from_bytes(header[28:30], "little")
    data = remote.read_range(info.header_offset + 30 + name_length + extra_length, info.compress_size)
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompressobj(-zlib.MAX_WBITS).decompress(data)
    elif info.compress_type != zipfile.ZIP_STORED:
        raise IOError(f"unsupported compression {info.compress_type}")
    if zlib.crc32(data) != info.CRC:
        raise IOError("CRC mismatch")
    return data


def safe_id(video_file: str) -> str:
    return "aslc_" + re.sub(r"[^A-Za-z0-9_-]", "_", Path(video_file).stem)


def main():
    parser = argparse.ArgumentParser(description="Download the ASL Citizen clips of the 30-word vocabulary.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    vocab = load_vocabulary("config/vocabulary.json")
    output_dir = Path(args.output_dir)
    (output_dir / "videos").mkdir(parents=True, exist_ok=True)

    print("Reading the archive index (about 10 MB)...")
    remote = HTTPRangeFile(ARCHIVE_URL)
    archive = zipfile.ZipFile(io.BufferedReader(remote, buffer_size=1 << 20))
    members = {info.filename.rsplit("/", 1)[-1]: info for info in archive.infolist()}
    (output_dir / "use.txt").write_bytes(archive.read("ASL_Citizen/use.txt"))

    gloss_to_word = {gloss: word for word, glosses in GLOSS_MAP.items() for gloss in glosses}
    rows = []
    for split in ("train", "val", "test"):
        text = archive.read(f"ASL_Citizen/splits/{split}.csv").decode("utf-8-sig")
        for row in csv.DictReader(io.StringIO(text)):
            if row["Gloss"] in gloss_to_word:
                rows.append({**row, "split": split})
    print(f"{len(rows)} clips of {len({gloss_to_word[r['Gloss']] for r in rows})} words "
          f"by {len({r['Participant ID'] for r in rows})} signers")

    def download(row) -> str:
        path = output_dir / "videos" / f"{safe_id(row['Video file'])}.mp4"
        if path.exists() and path.stat().st_size == members[row["Video file"]].file_size:
            return ""
        try:
            path.write_bytes(fetch_member(remote, members[row["Video file"]]))
            return ""
        except (OSError, IOError, KeyError) as error:
            path.unlink(missing_ok=True)
            return f"{row['Video file']}: {error}"

    started = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        failures = [f for f in pool.map(download, rows) if f]
    print(f"Downloaded in {time.time() - started:.0f} s; {len(failures)} failures")
    for failure in failures[:10]:
        print("  ", failure)

    failed = {f.split(":")[0] for f in failures}
    manifest = [{
        "gloss": gloss_to_word[row["Gloss"]], "label_id": vocab.index(gloss_to_word[row["Gloss"]]),
        "video_id": safe_id(row["Video file"]),
        "video_path": str(output_dir / "videos" / f"{safe_id(row['Video file'])}.mp4"),
        "split": row["split"], "signer_id": f"aslc-{row['Participant ID']}",
        "frame_start": 1, "frame_end": -1, "source": "asl_citizen",
        "asl_citizen_gloss": row["Gloss"], "asl_lex_code": row["ASL-LEX Code"],
    } for row in rows if row["Video file"] not in failed]
    with open(output_dir / "manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    per_word = {word: sum(m["gloss"] == word for m in manifest) for word in vocab}
    print(f"Manifest: {output_dir / 'manifest.json'} ({len(manifest)} clips)")
    print("Clips per word:", per_word)


if __name__ == "__main__":
    main()
