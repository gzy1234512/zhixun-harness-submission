"""Kernel-head lineage, conservative class changes, and portable prediction."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from contest_engine import a_kernel
from contest_engine.model import NATIVE, EXTENSION, available_actions, load, save, sha256_file, train_action
from scripts.experiment_a_half import DATA, original, read_rows
from contest_engine.model import source_rows


class KernelTests(unittest.TestCase):
    def test_kernel_can_build_guard_when_logistic_candidate_was_not_accepted(self):
        parent = load(DATA / NATIVE, dataset="A")
        x, y = source_rows(read_rows(DATA / "public/train.jsonl"), parent.native)
        parent, _ = train_action(parent, "ratio_ensemble", x, y)
        self.assertIn("drift_kernel", available_actions(parent))
        before = parent.predict(x[:16])
        child, recipe = train_action(parent, "drift_kernel", x, y)
        self.assertEqual(recipe["solver_fits"], 7)
        self.assertIn("drift_weights", child.extension)
        np.testing.assert_array_equal(parent.predict(x[:16]), before)
        self.assertTrue(np.isfinite(child.predict(x[:16])).all())

    def test_portable_head_preserves_parent_and_ratio_refits(self):
        native_path = DATA / NATIVE
        official = load(native_path, dataset="A")
        x, y = source_rows(read_rows(DATA / "public/train.jsonl"), official.native)
        self.assertNotIn("drift_kernel", available_actions(official))
        parent = original(official, x, y)
        before = parent.predict(x[:32])
        self.assertIn("drift_kernel", available_actions(parent))
        child, recipe = train_action(parent, "drift_kernel", x, y)
        np.testing.assert_array_equal(parent.predict(x[:32]), before)
        self.assertEqual(recipe["kernel_config"], a_kernel.DEFAULT_CONFIG)
        self.assertEqual(recipe["epochs"], 0)
        with tempfile.TemporaryDirectory() as location:
            folder = Path(location)
            parent_dir = folder / "parent"; parent_dir.mkdir()
            save(parent, parent_dir)
            save(child, folder, frozen_native=parent_dir / NATIVE)
            self.assertEqual(sha256_file(folder / NATIVE), sha256_file(parent_dir / NATIVE))
            restored = load(folder / NATIVE, folder / EXTENSION, dataset="A")
            np.testing.assert_array_equal(restored.predict(x[:32]), child.predict(x[:32]))
            refitted, _ = train_action(restored, "ratio_ensemble", x, y)
            np.testing.assert_array_equal(refitted.predict(x[:32]), restored.predict(x[:32]))
        keep = y != 5
        with self.assertRaisesRegex(ValueError, "needs all configured gas classes"):
            a_kernel.fit(x[keep], y[keep], 6)

    def test_contrast_disagreement_blocks_a_new_class(self):
        before = np.array([[.51, .49], [.51, .49]])
        kernel = np.array([[0., 1.], [0., 1.]])
        contrast = np.array([[.6, .4], [.4, .6]])
        with patch.object(a_kernel, "probabilities", return_value=kernel), \
             patch("contest_engine.a_drift.probabilities", return_value=contrast):
            result = a_kernel.blend(np.zeros((2, 128)), before, {"kernel_weight": .35})
        np.testing.assert_array_equal(result[0], before[0])
        self.assertEqual(result[1].argmax(), 1)
        np.testing.assert_allclose(result.sum(axis=1), 1.)


if __name__ == "__main__":
    unittest.main()
