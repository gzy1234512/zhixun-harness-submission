"""Portable six-class RBF head fitted only on the current authorized training rows."""
import numpy as np

from .a_drift import contrast_view, perturb

DEFAULT_CONFIG = {"c": 32.0, "gamma_factor": 1.0, "copies": 0, "view": "signed_log", "weight": .35}


def feature_view(x, floor, view):
    if view == "contrast":
        return contrast_view(x, floor)
    reference = np.maximum(floor.reshape(-1) * 1e6, 1e-8)
    raw = np.sign(x) * np.log1p(np.abs(x) / reference)
    if view == "signed_log":
        return raw
    if view == "hybrid":
        return np.column_stack((contrast_view(x, floor), raw))
    raise ValueError("unknown kernel feature view")


def fit(x, y, class_count, *, c=32., gamma_factor=1., copies=0, view="signed_log"):
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.svm import SVC

    if not np.array_equal(np.unique(y), np.arange(class_count)):
        raise ValueError("kernel head needs all configured gas classes in authorized train")
    floor = np.maximum(np.median(np.abs(x), axis=0).reshape(16, 8), 1e-8) * 1e-6
    original = feature_view(x, floor, view)
    center, scale = original.mean(axis=0), np.maximum(original.std(axis=0), .08)
    transform = lambda values: np.clip((feature_view(values, floor, view) - center) / scale, -4, 4)
    views = [transform(x)]
    for index in range(copies):
        views.append(transform(perturb(x, 4100 + index, .30, .26, .19, .035)))
    features, targets = np.concatenate(views), np.tile(y, copies + 1)
    gamma = gamma_factor / features.shape[1]
    classifier = OneVsRestClassifier(SVC(C=c / (copies + 1), gamma=gamma, class_weight="balanced",
                                         cache_size=64)).fit(features, targets)
    dual = np.zeros((len(features), class_count))
    for index, binary in enumerate(classifier.estimators_):
        dual[binary.support_, index] = binary.dual_coef_[0]
    keep = np.any(dual != 0, axis=1)
    side = {"kernel_floor": floor, "kernel_center": center, "kernel_scale": scale,
            "kernel_support": features[keep], "kernel_dual": dual[keep],
            "kernel_bias": np.array([model.intercept_[0] for model in classifier.estimators_]),
            "kernel_gamma": np.array(gamma), "kernel_view": np.array(view)}
    np.testing.assert_allclose(margins(x[:32], side), classifier.decision_function(features[:32]),
                               rtol=1e-10, atol=1e-10)
    return side


def margins(x, side):
    view = str(side.get("kernel_view", "contrast"))
    features = np.clip((feature_view(x, side["kernel_floor"], view) - side["kernel_center"])
                       / side["kernel_scale"], -4, 4)
    support = side["kernel_support"]
    result = []
    for offset in range(0, len(features), 512):
        batch = features[offset:offset + 512]
        distance = (batch * batch).sum(axis=1)[:, None] + (support * support).sum(axis=1) - 2 * batch @ support.T
        result.append(np.exp(-float(side["kernel_gamma"]) * np.maximum(distance, 0.)) @ side["kernel_dual"]
                      + side["kernel_bias"])
    return np.concatenate(result) if result else np.empty((0, len(side["kernel_bias"])))


def probabilities(x, side):
    logits = margins(x, side) * 3.
    logits -= logits.max(axis=1, keepdims=True)
    values = np.exp(logits)
    return values / values.sum(axis=1, keepdims=True)


def blend(x, before, side):
    """Require independent contrast evidence before changing a parent's predicted class."""
    from .a_drift import probabilities as drift_probabilities

    weight = float(side.get("kernel_weight", DEFAULT_CONFIG["weight"]))
    scores = (1 - weight) * before + weight * probabilities(x, side)
    old, proposed = before.argmax(axis=1), scores.argmax(axis=1)
    contrast = drift_probabilities(x, side)
    indices = np.arange(len(x))
    allowed = contrast[indices, proposed] >= contrast[indices, old]
    scores[~allowed] = before[~allowed]
    return scores
