"""Tests for Week 10: ASL Citizen subset download helpers and the merged vocabulary."""
import io
import os
import sys
import unittest
import zipfile
import zlib

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from scripts.download_asl_citizen_subset import GLOSS_MAP, fetch_member, safe_id
from scripts.run_week10_pipeline import LANDMARK_CACHE, WLASL_MANIFEST, build_vocabulary, cache_for
from src.data_ingestion import load_vocabulary


class FakeRemote:
    """Serves byte ranges of an in-memory zip, like HTTPRangeFile."""

    def __init__(self, data: bytes):
        self.data = data

    def read_range(self, start: int, length: int) -> bytes:
        return self.data[start:start + length]


class TestDownloadHelpers(unittest.TestCase):
    def test_every_vocabulary_word_is_mapped(self):
        self.assertEqual(set(GLOSS_MAP), set(load_vocabulary("config/vocabulary.json")))
        self.assertEqual(GLOSS_MAP["goodbye"], ["BYE"])
        self.assertEqual(GLOSS_MAP["food"], [])  # FOOD is the same sign as EAT

    def test_fetch_member_reads_stored_and_deflated_entries(self):
        buffer = io.BytesIO()
        payload = os.urandom(5000) + b"sign" * 2000
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("a/stored.mp4", payload, compress_type=zipfile.ZIP_STORED)
            archive.writestr("a/deflated.mp4", payload, compress_type=zipfile.ZIP_DEFLATED)
        data = buffer.getvalue()
        infos = {i.filename: i for i in zipfile.ZipFile(io.BytesIO(data)).infolist()}
        for name in ("a/stored.mp4", "a/deflated.mp4"):
            self.assertEqual(fetch_member(FakeRemote(data), infos[name]), payload)
        broken = zipfile.ZipFile(io.BytesIO(data)).getinfo("a/stored.mp4")
        broken.CRC ^= 1
        with self.assertRaises(IOError):
            fetch_member(FakeRemote(data), broken)

    def test_safe_id_has_no_separators(self):
        self.assertEqual(safe_id("8563900568328626-SCAR MEMORY.mp4"), "aslc_8563900568328626-SCAR_MEMORY")
        self.assertNotIn("/", safe_id("a/b c.mp4"))


class TestVocabulary(unittest.TestCase):
    def test_food_and_eat_share_one_class(self):
        classes, index = build_vocabulary(merge_food_eat=True)
        self.assertEqual(len(classes), 29)
        self.assertEqual(index["food"], index["eat"])
        self.assertEqual(classes[index["eat"]], "eat / food")
        self.assertEqual(len(set(index.values())), 29)

    def test_separate_keeps_thirty_classes(self):
        classes, index = build_vocabulary(merge_food_eat=False)
        self.assertEqual(classes, load_vocabulary("config/vocabulary.json"))
        self.assertNotEqual(index["food"], index["eat"])

    def test_asl_citizen_cache_stays_next_to_its_manifest(self):
        self.assertEqual(cache_for(WLASL_MANIFEST), LANDMARK_CACHE)
        outside = os.path.join(os.path.expanduser("~"), "datasets", "asl_citizen", "manifest.json")
        self.assertEqual(cache_for(outside), os.path.join(os.path.dirname(outside), "landmarks.npz"))


if __name__ == "__main__":
    unittest.main()
