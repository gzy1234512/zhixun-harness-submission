"""B correction lineage, portable prediction, stage scheduling and risk gates."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import contest_submission as submission
from contest_engine.b_correction import ACTION, MAX_CHANGE
from contest_engine.model import (EXTENSION, NATIVE, available_actions, load, save,
                                 sha256_file, source_rows, train_action)
from test_a_p0 import LocalRound, rows


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "vendor/reference/B"
TEMP = tempfile.TemporaryDirectory


class LocalBRound(LocalRound):
    def __init__(self, root, metrics, *, stage="b-stage-1", attempted=False,
                 validation_available=True, invalid_reply=False):
        super().__init__(root)
        self.dataset_key, self.task, self.stage_id = "B", {"task": "regression"}, stage
        self.parent.descriptor["checkpoint_paths"] = [NATIVE, EXTENSION]
        self.data = SimpleNamespace(
            train_path=REFERENCE / "public/train.jsonl",
            validation_path=REFERENCE / "public/validation.jsonl",
            training_rows=lambda: rows(REFERENCE / "public/train.jsonl"),
            validation_rows=lambda: rows(REFERENCE / "public/validation.jsonl"))
        if not validation_available:
            def unavailable():
                raise OSError("public validation not mounted")
            self.data.validation_rows = unavailable
        self.old_memory = {"dataset": "B", "round": 1, "next_action": "hold",
                           "attempts": ([{"parent": ["old", None], "train": "old",
                                          "action": ACTION, "stage": "b-stage-1"}]
                                        if attempted else [])}
        self.metrics, self.invalid_reply = metrics, invalid_reply

    def submit_candidate(self, folder, **kwargs):
        self.submissions.append((folder, kwargs))
        role = "parent" if kwargs["configuration"].get("role") == "paired_parent" else "child"
        return {"artifact_id": "test-b-" + role,
                "summary": {"metrics": self.metrics[role]}}

    def model(self, messages, **kwargs):
        self.facts = json.loads(messages[-1]["content"])
        self.call_ids.append("local-b-test-call")
        # Deliberately demand child even when the program's guard rejects it.
        content = json.dumps({"selection": "child", "next_action": "hold", "reason": "B gate test"})
        return SimpleNamespace(text="{invalid" if self.invalid_reply else content,
                               response={"usage": {}})


class BCorrectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = load(REFERENCE / NATIVE, dataset="B")
        cls.x, cls.y = source_rows(rows(REFERENCE / "public/train.jsonl"), cls.original.native)
        cls.parent, _ = train_action(cls.original, "residual", cls.x, cls.y)
        cls.child, cls.recipe = train_action(cls.parent, ACTION, cls.x, cls.y)

    def test_action_requires_legacy_residual_and_is_B_only(self):
        self.assertNotIn(ACTION, available_actions(self.original))
        self.assertIn(ACTION, available_actions(self.parent))
        self.assertNotIn(ACTION, available_actions(self.child))
        for dataset in "AC":
            model = load(ROOT / "vendor/reference" / dataset / NATIVE, dataset=dataset)
            self.assertNotIn(ACTION, available_actions(model))
        with self.assertRaisesRegex(ValueError, "existing residual head"):
            train_action(self.original, ACTION, self.x, self.y)

    def test_bounded_prediction_frozen_native_and_exact_reload(self):
        before = self.parent.predict(self.x)
        snapshots = {k: v.copy() for k, v in self.parent.extension.items()}
        child, recipe = train_action(self.parent, ACTION, self.x, self.y)
        np.testing.assert_array_equal(self.parent.predict(self.x), before)
        for key, value in snapshots.items():
            np.testing.assert_array_equal(self.parent.extension[key], value)
        predicted = child.predict(self.x)
        self.assertTrue(np.isfinite(predicted).all())
        self.assertTrue((predicted >= 0).all())
        self.assertLessEqual(float(np.max(abs(predicted - before))), MAX_CHANGE + 1e-10)
        self.assertEqual(recipe["epochs"], 0)
        with TEMP() as location:
            folder = Path(location)
            save(child, folder, frozen_native=REFERENCE / NATIVE)
            self.assertEqual(sha256_file(folder / NATIVE), sha256_file(REFERENCE / NATIVE))
            restored = load(folder / NATIVE, folder / EXTENSION, dataset="B")
            np.testing.assert_array_equal(restored.predict(self.x), predicted)

    def exercise(self, metrics=None, *, near_worse=False, **options):
        metrics = metrics or {"parent": {"rmse": 100., "mae": 80.},
                              "child": {"rmse": 98., "mae": 79.}}
        with TEMP() as location:
            folder = Path(location)
            save(self.parent, folder, frozen_native=REFERENCE / NATIVE)
            rnd = LocalBRound(folder, metrics, **options)
            child = self.child
            if near_worse:
                vx, vy = source_rows(rnd.data.validation_rows(), self.parent.native)
                self.assertGreater(int(np.sum(vy <= 60)), 0)
                class UnsafeChild:
                    native, extension = child.native, child.extension
                    def predict(inner, x):
                        # Only the post-upload risk replay should see the unsafe prediction.
                        return self.parent.predict(x) + 1000.
                # save/load consistency needs the real child; inject the unsafe replay only
                # after the host has returned both measurements.
                submit = rnd.submit_candidate
                def measured(folder, **kwargs):
                    result = submit(folder, **kwargs)
                    if kwargs["configuration"].get("role") != "paired_parent":
                        child.predict = UnsafeChild().predict
                    return result
                rnd.submit_candidate = measured
            predict = child.predict
            try:
                with patch.object(submission.tempfile, "TemporaryDirectory",
                                  side_effect=lambda prefix, dir: TEMP(prefix=prefix)), \
                     patch.object(submission, "train_action", return_value=(child, self.recipe)):
                    submission.train(rnd)
            finally:
                child.predict = predict
            return rnd

    def test_good_measurements_and_valid_decision_accept_child(self):
        rnd = self.exercise()
        self.assertEqual(rnd.facts["action"], ACTION)
        self.assertTrue(rnd.facts["b_correction_guard"]["near_failure_ok"])
        self.assertEqual(rnd.finished["selected_artifact_id"], "test-b-child")
        self.assertEqual(rnd.saved["attempts"][-1]["stage"], "b-stage-1")
        self.assertEqual(len(rnd.call_ids), 1)

    def test_insufficient_rmse_gain_or_worse_mae_blocks_child(self):
        for child in ({"rmse": 99.5, "mae": 79.}, {"rmse": 98., "mae": 81.},
                      {"rmse": 101., "mae": 79.}, {"rmse": 98.}):
            with self.subTest(child=child):
                rnd = self.exercise({"parent": {"rmse": 100., "mae": 80.}, "child": child})
                self.assertFalse(rnd.facts["eligible_child"])
                self.assertEqual(rnd.finished["selected_artifact_id"], "mounted-parent")

    def test_near_failure_regression_blocks_child(self):
        rnd = self.exercise(near_worse=True)
        self.assertFalse(rnd.facts["b_correction_guard"]["near_failure_ok"])
        self.assertEqual(rnd.finished["selected_artifact_id"], "mounted-parent")

    def test_missing_validation_or_invalid_decision_keeps_parent(self):
        for options in ({"validation_available": False}, {"invalid_reply": True}):
            with self.subTest(options=options):
                rnd = self.exercise(**options)
                self.assertEqual(rnd.finished["selected_artifact_id"], "mounted-parent")

    def test_same_stage_does_not_repeat_and_new_stage_reopens(self):
        same = self.exercise(attempted=True)
        self.assertEqual(same.facts["action"], "hold")
        self.assertEqual(len(same.submissions), 0)
        changed = self.exercise(attempted=True, stage="b-stage-2")
        self.assertEqual(changed.facts["action"], ACTION)
        self.assertEqual(len(changed.submissions), 2)


if __name__ == "__main__":
    unittest.main()
