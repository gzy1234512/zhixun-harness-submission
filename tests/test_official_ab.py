"""Exercise the active SDK A/B route with real official continuation code."""
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import contest_submission as entry
from contest_engine import official_ab as ab
from contest_engine.model import CLASSES, NATIVE, sha256_file
from vendor.reference.A.baselines.data import flatten

TemporaryDirectory = tempfile.TemporaryDirectory


class Round:
    def __init__(self, root, dataset, *, worse=False, invalid_reply=False):
        self.dataset_key, self.round_index, self.stage_id = dataset, 1, "official-test"
        self.task = {"task": "classification" if dataset == "A" else "regression"}
        self.wall_seconds, self.model_name, self.max_output_tokens = 240, "fixture", 224
        self.parent = SimpleNamespace(descriptor={"checkpoint_paths": [NATIVE]}, path=lambda name: root / name,
            artifact_id="parent", checkpoint_sha256=sha256_file(root / NATIVE))
        self.data = SimpleNamespace(train_path=root / "train.jsonl", validation_path=root / "validation.jsonl")
        self.call_ids, self.submissions, self.worse, self.invalid_reply = [], [], worse, invalid_reply

    def history(self):
        return []

    def state_workspace(self, path):
        path.mkdir()
        return path

    def submit_candidate(self, folder, **kwargs):
        self.submissions.append(kwargs)
        if len(self.submissions) == 2:
            self.child = (folder / NATIVE).read_bytes()
        is_parent = kwargs["configuration"].get("role") == "paired_parent"
        value = .8 if is_parent else .79 if self.worse else .81
        metrics = {"macro_f1": value} if self.dataset_key == "A" else {"rmse": 100 - value, "mae": 50.0}
        return {"artifact_id": "artifact-" + str(len(self.submissions)), "summary": {"metrics": metrics}}

    def model(self, messages, **kwargs):
        self.facts = json.loads(messages[-1]["content"])
        self.call_ids.append("fixture-call")
        # Deliberately asks for the child even if the measured child is worse.
        text = "invalid" if self.invalid_reply else json.dumps(
            {"selection": "child", "next_action": "hold", "reason": "measured fixture"})
        return SimpleNamespace(text=text, response={"usage": {}})

    def save_state(self, path):
        self.state = json.loads((path / "memory.json").read_text())

    def finish(self, **kwargs):
        self.result = kwargs


def prepare(root, dataset):
    width = 128 if dataset == "A" else 34
    x = np.random.default_rng(1).normal(size=(12, width))
    paths, _ = flatten({"features": x[0].tolist()})
    classes = list(CLASSES) if dataset == "A" else []
    y = np.arange(12) % 6 if dataset == "A" else np.arange(12, dtype=float)
    model = ab.package(dataset).Model("classification" if dataset == "A" else "regression", paths, classes,
        x, y, hidden=32 if dataset == "A" else 24)
    model.meta["profile"] = dataset
    if dataset == "B":
        model.meta["target_unit"] = "minutes"
    model.save(root / NATIVE)
    for split, indices in (("train", range(8)), ("validation", range(8, 12))):
        rows = [{"id": str(i), "inputs": {"features": x[i].tolist()},
                 "answer": classes[int(y[i])] if classes else float(y[i])} for i in indices]
        (root / (split + ".jsonl")).write_text("\n".join(json.dumps(row) for row in rows) + "\n")


class OfficialAdapterTests(unittest.TestCase):
    def run_round(self, rnd):
        with patch.object(ab.tempfile, "TemporaryDirectory", side_effect=lambda prefix, dir: TemporaryDirectory(prefix=prefix)):
            entry.train(rnd)

    def test_sdk_continuation_matches_official_train_run_and_preserves_parent(self):
        for dataset in "AB":
            with self.subTest(dataset=dataset), TemporaryDirectory() as location:
                root = Path(location)
                prepare(root, dataset)
                before = (root / NATIVE).read_bytes()
                rnd = Round(root, dataset)
                self.run_round(rnd)
                ab.package(dataset).train_run(dataset, rnd.data.train_path, rnd.data.validation_path,
                    root / "expected", resume=root / NATIVE, epochs=1, stage_id=rnd.stage_id)
                self.assertEqual(rnd.child, (root / "expected" / NATIVE).read_bytes())
                self.assertEqual(before, (root / NATIVE).read_bytes())
                self.assertEqual(rnd.result["selected_artifact_id"], "artifact-2")
                self.assertEqual(rnd.result["configuration"]["implementation"], ab.IMPLEMENTATION)
                self.assertEqual(rnd.submissions[1]["checkpoint_paths"], [NATIVE])
                # Prediction uses the same official checkpoint as the CLI.
                (root / "child.npz").write_bytes(rnd.child)
                predicted = entry.predictor(root / "child.npz", None, dataset)
                expected = ab.package(dataset).Model.load(root / "expected" / NATIVE)
                np.testing.assert_array_equal(predicted.predict(np.zeros((1, len(expected.meta["paths"])))),
                                              expected.predict(np.zeros((1, len(expected.meta["paths"])))))

    def test_worse_child_is_blocked_even_when_model_selects_child(self):
        for dataset in "AB":
            with self.subTest(dataset=dataset), TemporaryDirectory() as location:
                root = Path(location); prepare(root, dataset)
                rnd = Round(root, dataset, worse=True)
                self.run_round(rnd)
                self.assertFalse(rnd.facts["eligible_child"])
                self.assertEqual(rnd.result["selected_artifact_id"], "parent")

    def test_invalid_reply_retains_parent_and_saves_state(self):
        with TemporaryDirectory() as location:
            root = Path(location); prepare(root, "A")
            rnd = Round(root, "A", invalid_reply=True)
            self.run_round(rnd)
            self.assertEqual(rnd.result["selected_artifact_id"], "parent")
            self.assertEqual(rnd.state["next_action"], "hold")

    def test_legacy_extension_cannot_enter_active_baseline_prediction(self):
        with self.assertRaises(ValueError):
            entry.predictor(Path("checkpoint.npz"), Path("extension.npz"), "A")

    def test_b_rejects_wrong_label_unit(self):
        with TemporaryDirectory() as location:
            root = Path(location); prepare(root, "B")
            model = ab.package("B").Model.load(root / NATIVE)
            model.meta["target_unit"] = "cycles"
            model.save(root / "wrong.npz")
            with self.assertRaises(ValueError):
                ab.load_baseline(root / "wrong.npz", "B")
