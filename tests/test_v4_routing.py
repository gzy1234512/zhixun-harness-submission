"""v4 module ownership and exact supplied-source preservation."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import ab_submission
import contest_submission as entry
from legacy_c import contest_submission as c_entry

ROOT = Path(__file__).resolve().parents[1]


class RoutingTests(unittest.TestCase):
    def test_training_and_prediction_routes(self):
        for dataset, module in (("A", ab_submission), ("B", ab_submission), ("C", c_entry)):
            with self.subTest(dataset=dataset), patch.object(module, "train", return_value="trained") as train:
                rnd = SimpleNamespace(dataset_key=dataset)
                self.assertEqual(entry.train(rnd), "trained")
                train.assert_called_once_with(rnd)
            with self.subTest(dataset=dataset), patch.object(module, "predict", return_value="predicted") as predict:
                sample = SimpleNamespace(dataset_key=dataset)
                self.assertEqual(entry.predict(sample, "/model"), "predicted")
                predict.assert_called_once_with(sample, "/model")

    def test_unsupported_dataset_is_rejected(self):
        with self.assertRaises(ValueError):
            entry.implementation("D")

    def test_supplied_a_b_sources_are_unchanged(self):
        originals = json.loads((ROOT / "docs/supplied-ab-sha256.json").read_text(encoding="utf-8"))
        for label, files in originals.items():
            for name, digest in files.items():
                target = ROOT / ("ab_submission.py" if name == "contest_submission.py" else name)
                self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(), digest, f"{label}/{name}")
