"""Check data integrity and refusal to overwrite existing task data."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from scripts.prepare_contest_data import collect, digest, PACKAGES
from test_official_ab import prepare


def source(root, key):
    directory = root / PACKAGES[key]
    directory.mkdir()
    prepare(directory, key)
    (directory / "public").mkdir()
    for split in ("train", "validation"):
        (directory / (split + ".jsonl")).rename(directory / "public" / (split + ".jsonl"))
    configs = directory / "baselines/configs"
    configs.mkdir(parents=True)
    (configs / (key + ".json")).write_text("{}")
    report = {"profile": key, "checkpoint_sha256": digest(directory / "checkpoint.npz"),
              "train_sha256": digest(directory / "public/train.jsonl"),
              "validation_sha256": digest(directory / "public/validation.jsonl"),
              "profile_sha256": digest(configs / (key + ".json")), "train_rows": 8, "validation_rows": 4}
    (directory / "training.json").write_text(json.dumps(report))
    (directory / "baseline-info.json").write_text(json.dumps(
        {"id": PACKAGES[key], "dataset_key": key, "checkpoint_sha256": report["checkpoint_sha256"]}))
    return directory


class CollectionTests(unittest.TestCase):
    def test_import_is_idempotent_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as location:
            root = Path(location)
            src = source(root, "A")
            before = digest(src / "checkpoint.npz")
            first = collect(root, root / "out", "A")
            self.assertEqual(first, collect(root, root / "out", "A"))
            self.assertEqual(before, digest(src / "checkpoint.npz"))

    def test_tampered_data_are_rejected_without_writing(self):
        with tempfile.TemporaryDirectory() as location:
            root = Path(location); src = source(root, "A")
            with (src / "public/train.jsonl").open("a") as stream:
                stream.write("{}\n")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                collect(root, root / "out", "A")
            self.assertFalse((root / "out").exists())

    def test_all_destinations_are_checked_before_copying_any_task(self):
        with tempfile.TemporaryDirectory() as location:
            root = Path(location); source(root, "A"); source(root, "B")
            dest = root / "out/B"
            dest.mkdir(parents=True)
            (dest / "checkpoint.npz").write_bytes(b"existing backup")
            with self.assertRaisesRegex(ValueError, "refusing to overwrite"):
                collect(root, root / "out", "AB")
            self.assertFalse((root / "out/A").exists())
            self.assertEqual((dest / "checkpoint.npz").read_bytes(), b"existing backup")
