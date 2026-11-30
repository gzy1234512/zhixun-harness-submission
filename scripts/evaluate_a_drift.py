"""Replay Task A on its real public batch and held-out training rows with synthetic drift."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from contest_engine.a_drift import perturb
from contest_engine.model import CLASSES, EXTENSION, NATIVE, Model, Predictor, load, save, sha256_file, source_rows, train_action
from sklearn.metrics import confusion_matrix, f1_score


ROOT = Path(__file__).resolve().parents[1] / "vendor/reference/A"
SCENARIOS = {
    "unperturbed": (0, 0, 0, 0),
    "common_gain": (.69, .06, .037, .025),
    "sensor_gain": (.34, .46, .063, .047),
    "transient_gain": (.31, .195, .38, .078),
    "combined": (.53, .41, .31, .067),
}
TEST_SEED = 21000
FOLDS = 5
REPEATS = 5
LABELS = np.arange(len(CLASSES))


def read_rows(path, native):
    with path.open(encoding="utf-8") as stream:
        return source_rows((json.loads(line) for line in stream if line.strip()), native)


def previous_version(parent, x, y):
    for action in ("decay_pair", "ratio_ensemble", "adam_small", "adam_small", "adam_small"):
        parent, _ = train_action(parent, action, x, y)
    return parent


def macro_f1(truth, predicted):
    return float(f1_score(truth, predicted, labels=LABELS, average="macro", zero_division=0))


def cross_validate(x, y, meta):
    """Train both versions independently of each test fold, including the native MLP."""
    per_class = [np.array_split(np.flatnonzero(y == label), FOLDS) for label in LABELS]
    scores = defaultdict(lambda: defaultdict(list))
    for fold in range(FOLDS):
        test = np.sort(np.concatenate([splits[fold] for splits in per_class]))
        train = np.setdiff1d(np.arange(len(y)), test)
        train_x, train_y = x[train], y[train]
        native = Model(meta["task"], meta["paths"], meta["classes"], train_x, train_y, hidden=meta["hidden"],
                       seed=meta["seed"], learning_rate=meta["learning_rate"], batch_size=meta["batch_size"])
        native.fit(train_x, train_y, meta["epochs"])
        previous = previous_version(Predictor("A", native), train_x, train_y)
        candidate, _ = train_action(previous, "drift_blend", train_x, train_y)
        for scenario, settings in SCENARIOS.items():
            for repeat in range(1 if scenario == "unperturbed" else REPEATS):
                features = perturb(x[test], TEST_SEED + fold * 17 + repeat, *settings)
                for name, version in (("previous", previous), ("candidate", candidate)):
                    scores[name][scenario].append(macro_f1(y[test], version.predict(features).argmax(axis=1)))
    result = {}
    for name, by_scenario in scores.items():
        averages = {scenario: float(np.mean(values)) for scenario, values in by_scenario.items()}
        shifted = [averages[scenario] for scenario in SCENARIOS if scenario != "unperturbed"]
        result[name] = {"scenarios": averages, "shifted_average": float(np.mean(shifted)),
                        "worst_shifted_scenario": min(shifted)}
    return result


def public_metrics(truth, scores):
    predicted = scores.argmax(axis=1)
    per_class = f1_score(truth, predicted, labels=LABELS, average=None, zero_division=0)
    return {"macro_f1": macro_f1(truth, predicted), "accuracy": float(np.mean(predicted == truth)),
            "per_class_f1": dict(zip(CLASSES, per_class.tolist())),
            "confusion_matrix": confusion_matrix(truth, predicted, labels=LABELS).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, help="Write the candidate into a new checkpoint directory.")
    args = parser.parse_args()
    native_path = ROOT / NATIVE
    train_path = ROOT / "public/train.jsonl"
    validation_path = ROOT / "public/validation.jsonl"
    official = load(native_path, dataset="A")
    x, y = read_rows(train_path, official.native)
    stress = cross_validate(x, y, official.native.meta)
    previous = previous_version(load(native_path, dataset="A"), x, y)
    candidate, recipe = train_action(previous, "drift_blend", x, y)
    validation_x, validation_y = read_rows(validation_path, official.native)
    result = {
        "train_rows": len(y), "validation_rows": len(validation_y), "classes": CLASSES,
        "hashes": {path.name: sha256_file(path) for path in (native_path, train_path, validation_path)},
        "recipe": recipe,
        "synthetic": {"seed": TEST_SEED, "folds": FOLDS, "repeats_per_shift_and_fold": REPEATS,
                      "scenario_parameters": SCENARIOS, "results": stress},
        "public": {name: public_metrics(validation_y, model.predict(validation_x)) for name, model in
                   (("official", official), ("previous", previous), ("candidate", candidate))},
    }
    if args.checkpoint_dir:
        args.checkpoint_dir.mkdir(parents=True)
        save(candidate, args.checkpoint_dir)
        native, extension = (args.checkpoint_dir / name for name in (NATIVE, EXTENSION))
        restored = load(native, extension, dataset="A")
        np.testing.assert_array_equal(restored.predict(validation_x), candidate.predict(validation_x))
        result["candidate_checkpoint"] = {path.name: {"sha256": sha256_file(path), "bytes": path.stat().st_size}
                                          for path in (native, extension)}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
