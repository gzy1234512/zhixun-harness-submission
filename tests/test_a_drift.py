"""Check that the A drift classifier survives candidate serialization and ratio refits."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from contest_engine.a_drift import DRIFT_WEIGHT, probabilities
from contest_engine.model import EXTENSION, NATIVE, available_actions, load, save, sha256_file, source_rows, train_action


REFERENCE = Path(__file__).resolve().parents[1] / "vendor/reference/A"


class DriftTest(unittest.TestCase):
    def test_blend_keeps_frozen_parent_and_survives_reload(self):
        baseline = REFERENCE / NATIVE
        official = load(baseline, dataset="A")
        self.assertNotIn("drift_blend", available_actions(official))
        with (REFERENCE / "public/train.jsonl").open(encoding="utf-8") as stream:
            x, y = source_rows((json.loads(line) for line in stream if line.strip()), official.native)
        parent, _ = train_action(official, "ratio_ensemble", x, y)
        self.assertIn("drift_blend", available_actions(parent))
        before = parent.predict(x[:32])
        child, _ = train_action(parent, "drift_blend", x, y)

        np.testing.assert_array_equal(parent.predict(x[:32]), before)
        np.testing.assert_allclose(child.predict(x[:32]),
                                   (1 - DRIFT_WEIGHT) * before + DRIFT_WEIGHT * probabilities(x[:32], child.extension))
        with tempfile.TemporaryDirectory() as location:
            folder = Path(location)
            save(child, folder, frozen_native=baseline)
            self.assertEqual(sha256_file(folder / NATIVE), sha256_file(baseline))
            restored = load(folder / NATIVE, folder / EXTENSION, dataset="A")
            np.testing.assert_array_equal(child.predict(x[:32]), restored.predict(x[:32]))
            refitted, _ = train_action(restored, "ratio_ensemble", x, y)
            np.testing.assert_array_equal(refitted.predict(x[:32]), restored.predict(x[:32]))

        keep = y != 5
        with self.assertRaisesRegex(ValueError, "needs all configured gas classes"):
            train_action(parent, "drift_blend", x[keep], y[keep])


if __name__ == "__main__":
    unittest.main()
