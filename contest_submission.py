"""v4: supplied A/B implementations, with the previously verified C isolated."""
import ab_submission
from legacy_c import contest_submission as c_submission

TASKS = ("classification", "regression")


def implementation(dataset):
    if dataset in ("A", "B"):
        return ab_submission
    if dataset == "C":
        return c_submission
    raise ValueError("unsupported dataset")


def train(rnd):
    return implementation(rnd.dataset_key).train(rnd)


def predict(sample, model_dir):
    return implementation(sample.dataset_key).predict(sample, model_dir)
