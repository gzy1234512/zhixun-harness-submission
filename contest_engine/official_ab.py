"""SDK adapter for the unmodified cpu-a-guide and cpu-b-rul sources."""
from dataclasses import dataclass
from functools import lru_cache
import importlib
from pathlib import Path
import shutil
import tempfile
from time import monotonic, process_time

from .model import NATIVE, TASKS, WIDTHS, CLASSES, sha256_file

IMPLEMENTATION = "official-ab-20261130-v1"
ACTIONS = ("baseline_1_epoch", "baseline_2_epochs", "baseline_4_epochs")


@lru_cache(maxsize=2)
def package(dataset):
    if dataset not in ("A", "B"):
        raise ValueError("official adapter supports A/B only")
    return importlib.import_module(f"vendor.reference.{dataset}.baselines.train")


@dataclass
class BaselinePredictor:
    dataset: str
    native: object

    def predict(self, x):
        return self.native.predict(x)


def load_baseline(path, dataset):
    native = package(dataset).Model.load(path)
    if (native.meta.get("profile") != dataset or native.meta["task"] != TASKS[dataset]
            or len(native.meta["paths"]) != WIDTHS[dataset]):
        raise ValueError("checkpoint does not match the official A/B profile")
    if dataset == "A" and tuple(native.meta["classes"]) != CLASSES:
        raise ValueError("checkpoint class order differs from cpu-a-guide")
    if dataset == "B" and native.meta.get("target_unit") != "minutes":
        raise ValueError("cpu-b-rul must predict remaining life in minutes")
    return BaselinePredictor(dataset, native)


def train_baseline(rnd):
    import contest_submission as entry

    started, cpu_started = monotonic(), process_time()
    dataset = rnd.dataset_key
    if rnd.task.get("task") != TASKS[dataset]:
        raise ValueError("frozen task contract conflicts with official baseline")
    paths = entry.parent_files(rnd)
    if len(paths) != 1:
        raise ValueError("start a new A/B run with the platform's native baseline checkpoint")
    parent = load_baseline(paths[0], dataset)
    history = rnd.history()
    train_hash = sha256_file(rnd.data.train_path)
    context = {"implementation": IMPLEMENTATION, "stage": rnd.stage_id,
               "train_sha256": train_hash, "validation_sha256": sha256_file(rnd.data.validation_path)}
    parent_key = [sha256_file(paths[0]), None]
    metric, seed = entry.METRICS[dataset], parent.native.meta["seed"]
    with tempfile.TemporaryDirectory(prefix="official-ab-", dir="/workspace") as location:
        work = Path(location)
        state_dir = rnd.state_workspace(work / "state")
        state, existed = entry.state_for(state_dir, dataset, rnd.round_index)
        migration = entry.migrate_plan_state(state, context, existed, rnd.round_index)
        choices = entry.remaining_actions(ACTIONS, state, parent_key, train_hash, context)
        action, resolution = entry.resolve_action(choices, state, context)
        if rnd.wall_seconds <= 8:
            action = None
        phase = {"dataset": dataset, "round": rnd.round_index, "stage": rnd.stage_id,
                 "implementation": IMPLEMENTATION, "action": action, "train_sha256": train_hash,
                 "parent_artifact_id": rnd.parent.artifact_id,
                 "parent_checkpoint_sha256": rnd.parent.checkpoint_sha256,
                 "parent_files_sha256": parent_key, "policy_context": context,
                 "state_migration": migration, "action_resolution": resolution}
        error = "hold_by_policy" if action == "hold" else "no_untried_action" if action is None else None
        anchor_metrics, child_metrics, recipe, uploads = {}, {}, {}, []
        candidate = None
        hypothesis = "Continue the official CPU MLP using only this round's public training projection."
        change = "Retain the mounted parent."
        if error is None:
            try:
                epochs = int(action.split("_")[1])
                report = package(dataset).train_run(dataset, rnd.data.train_path, rnd.data.validation_path,
                    work / "fit", resume=paths[0], epochs=epochs, stage_id=rnd.stage_id)
                recipe = {"epochs": epochs, "steps": report["final_steps"] - report["initial_steps"],
                          "source_sha256": report["source_sha256"], "train_rows": report["train_rows"],
                          "validation_rows": report["validation_rows"],
                          "initial_steps": report["initial_steps"], "final_steps": report["final_steps"],
                          "training_seconds": report["training_seconds"]}
                phase["train_rows"] = report["train_rows"]
                anchor, child = work / "anchor", work / "candidate"
                anchor.mkdir()
                child.mkdir()
                shutil.copyfile(paths[0], anchor / NATIVE)
                shutil.copyfile(work / "fit" / NATIVE, child / NATIVE)
                load_baseline(child / NATIVE, dataset)
                phase["changed_native_sha256"] = sha256_file(child / NATIVE)
                change = f"Official {dataset} baseline train_run: {epochs} additional epoch(s) from mounted parent."
            except (ValueError, ArithmeticError, AssertionError) as exc:
                error = "fit_" + type(exc).__name__
        if error is None:
            reference = entry.submit(rnd, anchor, hypothesis, "Identical mounted parent for paired measurement.",
                                     {**phase, "role": "paired_parent"}, seed)
            anchor_metrics = entry.official_metric(reference, metric)
            candidate = entry.submit(rnd, child, hypothesis, change, {**phase, "recipe": recipe}, seed)
            child_metrics = entry.official_metric(candidate, metric)
            uploads = [reference["artifact_id"], candidate["artifact_id"]]
        gain = None
        if metric in anchor_metrics and metric in child_metrics:
            gain = child_metrics[metric] - anchor_metrics[metric] if dataset == "A" else anchor_metrics[metric] - child_metrics[metric]
        eligible = error is None and gain is not None and gain > max(1e-10, anchor_metrics[metric] * 1e-8)
        facts = {**phase, "metric": metric, "direction": "maximize" if dataset == "A" else "minimize",
                 "paired_parent": anchor_metrics, "child": child_metrics, "positive_is_better_gain": gain,
                 "eligible_child": eligible, "failure": error, "candidate_actions_for_next_round": list(ACTIONS),
                 "next_if_parent": [item for item in choices if item != action],
                 "next_if_child": list(ACTIONS) if eligible else [], "history_checkpoint_count": len(history),
                 "recent_host_history": entry.history_facts(history), "recent_attempts": state["attempts"][-4:]}
        proposal, tokens = entry.decision(rnd, facts, ACTIONS)
        accept = eligible and proposal is not None and proposal["selection"] == "child"
        selected = candidate["artifact_id"] if accept else rnd.parent.artifact_id
        next_action, next_validation = entry.validate_next_action(proposal, facts, accept)
        status = "accepted" if accept else "held" if action == "hold" else "kept_parent"
        config = {**phase, "recipe": recipe, "eligible_child": eligible, "measurement_ids": uploads,
                  "paired_parent": anchor_metrics, "measured_child": child_metrics,
                  "positive_is_better_gain": gain, "error": error, "selection": status,
                  "proposal": proposal, "selected_artifact_id": selected, "model_name": rnd.model_name,
                  "gateway_token_usage": tokens, "next_action_validation": next_validation,
                  "cpu_seconds": process_time() - cpu_started, "participant_wall_seconds": monotonic() - started}
        if action is not None:
            state["attempts"].append({"parent": parent_key, "train": train_hash, "action": action,
                "evaluation_context": context, "gain": gain, "decision": status, "failure": error})
        record = {"dataset": dataset, "round": rnd.round_index, "next_action": next_action,
                  "attempts": state["attempts"][-20:], "last": config, "policy_context": context,
                  "legacy": state.get("legacy"), "plan_invalidation": state.get("plan_invalidation")}
        (state_dir / "memory.json").write_text(entry.json_text(record), encoding="utf-8")
        rnd.save_state(state_dir)
        rnd.finish(selected_artifact_id=selected, hypothesis=hypothesis, change_summary=change,
            reason=f"{status}; paired {metric} gain={gain}; model call {rnd.call_ids[-1]}; failure={error}.",
            configuration=config, seed=seed, history_ids=[item["id"] for item in history], model_call_ids=list(rnd.call_ids))
