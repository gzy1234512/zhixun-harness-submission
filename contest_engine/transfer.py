"""Candidate corrections for transfer to unobserved sensors or equipment."""
import numpy as np


ACTION = {"A": "sensor_vote", "B": "device_median", "C": "lower_pair"}


def _add(side, index, values):
    side.update({f"member{index}_{k}": v for k, v in values.items()})


def _member(side, index):
    prefix = f"member{index}_"
    return {k[len(prefix):]: v for k, v in side.items() if k.startswith(prefix)}


def bearing_blocks(groups):
    names = np.unique(groups)
    if len(names) < 3:
        raise ValueError("device_median needs at least three training bearings")
    # Sorted names keep the bearings of each condition adjacent. Rotate within conditions.
    return np.searchsorted(names, groups) % 3


def fit(parent, x, y, groups=None, anchor=None):
    from .model import Predictor, decay_view, fit_decay, fit_residual

    task, native = parent.dataset, parent.native
    if anchor is None:
        anchor = fit_decay(x, y, [0, 3]) if task == "A" else fit_residual(native, x, y, False)
    state = {**anchor, "transfer_kind": np.array(ACTION[task])}
    if task == "A":
        from sklearn.svm import SVC

        keep = np.isin(y, [0, 3])
        view = (decay_view(x[keep], anchor["floor"]) - anchor["mean"]) / anchor["scale"]
        for i in range(4):
            cols = np.flatnonzero(np.repeat(np.arange(16) % 4 != i, 3))
            model = SVC(C=2., gamma=1 / len(cols), class_weight="balanced", cache_size=64).fit(view[:, cols], y[keep] == 3)
            _add(state, i, {"cols": cols, "support": model.support_vectors_, "dual": model.dual_coef_[0],
                            "bias": np.array(model.intercept_[0])})
        fits = 5
    elif task == "B":
        if groups is None:
            raise ValueError("device_median needs authorized bearing groups")
        blocks = bearing_blocks(groups)
        for i in range(3):
            keep = blocks != i
            _add(state, i, fit_residual(native, x[keep], y[keep], False))
        fits = 4
    else:
        _add(state, 0, fit_residual(native, x, y, False, target_view="C"))
        fits = 2
    return Predictor(task, native, state), {"epochs": 0, "solver_fits": fits, "action_family": ACTION[task]}


def predict(predictor, x):
    from .model import Predictor, decay_view, tree_output
    from .robust_views import regression_view

    native, side, task = predictor.native, predictor.extension, predictor.dataset
    if str(side["transfer_kind"]) != ACTION[task]:
        raise ValueError("transfer action and task differ")
    if task == "A":
        base = {k: v for k, v in side.items() if not k.startswith("member") and k != "transfer_kind"}
        native_labels = native.predict(x).argmax(1)
        scores = Predictor(task, native, base).predict(x)
        anchor = scores.argmax(1)
        votes = (anchor == 3).astype(int)
        view = (decay_view(x, side["floor"]) - side["mean"]) / side["scale"]
        for i in range(4):
            m = _member(side, i)
            v, support = view[:, m["cols"]], m["support"]
            d2 = np.square(v).sum(1)[:, None] + np.square(support).sum(1) - 2 * v @ support.T
            votes += (np.exp(-np.maximum(d2, 0.) / v.shape[1]) @ m["dual"] + float(m["bias"])) > 0
        chosen = np.where(np.isin(native_labels, [0, 3]), np.where(votes >= 3, 3, 0), anchor)
        ix = np.flatnonzero(chosen != anchor)
        scores[ix, chosen[ix]], scores[ix, anchor[ix]] = scores[ix, anchor[ix]], scores[ix, chosen[ix]].copy()
        return scores
    hidden, logits = native.forward(native.normalized(x))
    base = logits[:, 0]
    view = np.column_stack((x, hidden))
    anchor = base + float(side["strength"]) * tree_output(view, side)
    if task == "B":
        members = [_member(side, i) for i in range(3)]
        alternate = base + np.median([float(m["strength"]) * tree_output(view, m) for m in members], axis=0)
    else:
        m = _member(side, 0)
        strength = float(m["strength"])
        estimate = (1 - strength) * base + strength * tree_output(regression_view(task, x, hidden, m), m)
        alternate = np.minimum(anchor, estimate)
    return np.maximum(0., .5 * (anchor + alternate) * native.meta["target_scale"] + native.meta["target_mean"])
