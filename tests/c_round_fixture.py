"""A-only regression tests; model calls are local stubs and never use a provider."""
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

import legacy_c.contest_submission as submission
from legacy_c.contest_engine.model import CLASSES, EXTENSION, NATIVE, load, save, sha256_file, source_rows, train_action


ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "vendor/reference/A/public"
CHECKPOINT = ROOT / "vendor/reference/A" / NATIVE
TemporaryDirectory = tempfile.TemporaryDirectory


def rows(path):
    with path.open(encoding="utf-8") as stream:
        yield from (json.loads(line) for line in stream if line.strip())


class LocalRound:
    """Only the SDK surface used by train(), with deliberately separate host metrics."""

    def __init__(self, root, action="adam_small", measured=None):
        self.dataset_key, self.round_index, self.stage_id = "A", 2, "test-stage"
        self.task, self.wall_seconds = {"task": "classification"}, 240
        self.model_name, self.max_output_tokens = "local-test", 224
        self.parent = SimpleNamespace(
            descriptor={"checkpoint_paths": [NATIVE]}, path=lambda name: root / name,
            artifact_id="mounted-parent", checkpoint_sha256=sha256_file(root / NATIVE))
        self.data = SimpleNamespace(
            train_path=PUBLIC / "train.jsonl", validation_path=PUBLIC / "validation.jsonl",
            training_rows=lambda: rows(PUBLIC / "train.jsonl"),
            validation_rows=lambda: rows(PUBLIC / "validation.jsonl"))
        # P1 binds the next plan to this context; P1's old-state migration is covered in test_a_p1.
        self.context = {"stage": self.stage_id,
                        "train_sha256": sha256_file(self.data.train_path),
                        "validation_sha256": sha256_file(self.data.validation_path)}
        self.old_memory = {"dataset": "A", "round": 1, "attempts": [], "next_action": action,
                           "policy_context": self.context}
        if measured is not None:
            self.old_memory["measured_artifacts"] = measured
        self.call_ids, self.submissions = [], []

    def history(self):
        return []

    def state_workspace(self, path):
        path.mkdir()
        (path / "memory.json").write_text(json.dumps(self.old_memory), encoding="utf-8")
        return path

    def submit_candidate(self, folder, **kwargs):
        self.submissions.append((folder, kwargs))
        score = .8 if kwargs["configuration"].get("role") == "paired_parent" else .81
        return {"artifact_id": "test-artifact-" + str(len(self.submissions)),
                "summary": {"metrics": {"macro_f1": score}}}

    def model(self, messages, **kwargs):
        self.facts = json.loads(messages[-1]["content"])
        self.call_ids.append("local-test-call")
        proposal = {"selection": "child" if self.facts["eligible_child"] else "parent",
                    "next_action": "hold", "reason": "local A regression test"}
        return SimpleNamespace(text=json.dumps(proposal), response={"usage": {}})

    def save_state(self, path):
        self.saved = json.loads((path / "memory.json").read_text(encoding="utf-8"))

    def finish(self, **kwargs):
        self.finished = kwargs
