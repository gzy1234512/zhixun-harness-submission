"""Choose an A candidate on development folds, freeze it, then evaluate a sealed half."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from contest_engine import a_kernel
from contest_engine.model import CLASSES, Model, Predictor, load, sha256_file, source_rows, train_action
from scripts.evaluate_a_drift import previous_version, public_metrics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "vendor/reference/A"
OUT = ROOT / os.environ.get("A_HALF_EXPERIMENT_DIR", "runs/a-half-20261130")
SPLIT_SEED = 20261130


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def fresh(meta, x, y):
    native = Model(meta["task"], meta["paths"], meta["classes"], x, y, hidden=meta["hidden"],
        seed=meta["seed"], learning_rate=meta["learning_rate"], batch_size=meta["batch_size"])
    native.fit(x, y, meta["epochs"])
    return Predictor("A", native)


def original(parent, x, y):
    parent = previous_version(parent, x, y)
    return train_action(parent, "drift_blend", x, y)[0]


def prepare():
    OUT.mkdir(parents=True, exist_ok=False)
    rows = read_rows(DATA / "public/train.jsonl")
    labels = np.array([CLASSES.index(row["answer"]) for row in rows])
    development, hidden = next(StratifiedShuffleSplit(n_splits=1, test_size=.5, random_state=SPLIT_SEED).split(labels, labels))
    parts = {}
    for name, indices in (("development", development), ("hidden", hidden)):
        path = OUT / (name + ".jsonl")
        path.write_text("".join(json.dumps(rows[int(i)],ensure_ascii=False) + "\n" for i in indices), encoding="utf-8")
        parts[name] = {"rows": len(indices), "sha256": sha256_file(path),
                       "per_class": dict(Counter(rows[int(i)]["answer"] for i in indices)),
                       "ids": [rows[int(i)]["id"] for i in indices]}
    assert set(parts["development"]["ids"]).isdisjoint(parts["hidden"]["ids"])
    dump(OUT / "split.json", {"seed": SPLIT_SEED, "original_sha256": sha256_file(DATA / "public/train.jsonl"),
        "protocol": "development folds only for tuning; fresh native for both versions; hidden opened after freeze", **parts})
    print(json.dumps({name: part["rows"] for name,part in parts.items()}))


def develop():
    if (OUT / "frozen.json").exists():
        raise ValueError("configuration is frozen; use saved evidence")
    template = load(DATA / "checkpoint.npz", dataset="A").native
    x, y = source_rows(read_rows(OUT / "development.jsonl"), template)
    records = []
    for fold, (train, test) in enumerate(StratifiedKFold(3, shuffle=True, random_state=1701).split(x, y)):
        baseline = original(fresh(template.meta, x[train], y[train]), x[train], y[train])
        parent_scores = baseline.predict(x[test])
        records.append({"fold": fold, "original": public_metrics(y[test], parent_scores), "candidates": {}})
        for copies in (0, 2):
            for c in (.5, 2., 8.):
                for gamma in (.25, 1.):
                    config = {"c": c, "gamma_factor": gamma, "copies": copies}
                    side = a_kernel.fit(x[train], y[train], len(CLASSES), **config)
                    scores = a_kernel.probabilities(x[test], side)
                    for weight in (.35, .65, 1.):
                        key = json.dumps({**config,"weight":weight},sort_keys=True)
                        combined = (1-weight)*parent_scores + weight*scores
                        records[-1]["candidates"][key] = public_metrics(y[test], combined)["macro_f1"]
        print(json.dumps({"fold":fold,"original":records[-1]["original"]["macro_f1"],
                          "best":max(records[-1]["candidates"].values())}),flush=True)
    averages = {key: float(np.mean([record["candidates"][key] for record in records])) for key in records[0]["candidates"]}
    best = max(averages, key=lambda key:(averages[key], -json.loads(key)["copies"], -json.loads(key)["c"]))
    original_mean = float(np.mean([record["original"]["macro_f1"] for record in records]))
    frozen = {"config":json.loads(best),"development_cv_original":original_mean,
              "development_cv_candidate":averages[best], "development_sha256":sha256_file(OUT/"development.jsonl"),
              "hidden_opened":False,"selection_basis":"mean development-only 3-fold Macro-F1"}
    dump(OUT/"development-results.json",{"folds":records,"averages":averages})
    dump(OUT/"frozen.json",frozen)
    print(json.dumps(frozen),flush=True)


def evaluate(revision=""):
    suffix = "-" + revision if revision else ""
    target = OUT / ("final-evaluation" + suffix + ".json")
    if target.exists():
        raise ValueError("the sealed holdout has already been evaluated")
    frozen = json.loads((OUT/("frozen" + suffix + ".json")).read_text(encoding="utf-8"))
    template = load(DATA / "checkpoint.npz", dataset="A").native
    x, y = source_rows(read_rows(OUT/"development.jsonl"),template)
    baseline = original(fresh(template.meta,x,y),x,y)
    config = dict(frozen["config"]); weight = config.pop("weight")
    side = a_kernel.fit(x,y,len(CLASSES),**config)
    hx,hy = source_rows(read_rows(OUT/"hidden.jsonl"),template)
    old = baseline.predict(hx)
    combined_side = {**baseline.extension, **side, "kernel_weight": np.array(weight)}
    new = a_kernel.blend(hx, old, combined_side) if frozen.get("guard") else (1-weight)*old + weight*a_kernel.probabilities(hx,side)
    hidden = {"original":public_metrics(hy,old),"candidate":public_metrics(hy,new),"rows":len(hy)}
    # Independent full-data replay uses the actual mounted official parent for both versions.
    tx,ty = source_rows(read_rows(DATA/"public/train.jsonl"),template)
    full = original(load(DATA/"checkpoint.npz",dataset="A"),tx,ty)
    full_side = a_kernel.fit(tx,ty,len(CLASSES),**config)
    vx,vy = source_rows(read_rows(DATA/"public/validation.jsonl"),template)
    old=full.predict(vx)
    combined_side = {**full.extension, **full_side, "kernel_weight": np.array(weight)}
    new=a_kernel.blend(vx,old,combined_side) if frozen.get("guard") else (1-weight)*old+weight*a_kernel.probabilities(vx,full_side)
    result={"frozen":frozen,"hidden":hidden,"public":{"rows":len(vy),"original":public_metrics(vy,old),
        "candidate":public_metrics(vy,new)},"limitations":"same-batch simulated hidden; public batch2 is a separate drift check"}
    dump(target,result)
    print(json.dumps(result),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","develop","evaluate"))
    parser.add_argument("--revision", default="", choices=("", "v2", "v3"))
    args=parser.parse_args()
    if args.phase == "evaluate":
        evaluate(args.revision)
    else:
        {"prepare":prepare,"develop":develop}[args.phase]()


if __name__=="__main__":
    main()
