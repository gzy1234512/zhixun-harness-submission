"""Training-only estimates and single-snapshot transformations for each task."""
import numpy as np


def gas_shape(x, floor):
    readings = x.reshape(-1, 16, 8)
    logs = np.log(np.maximum(np.abs(readings), floor))
    rise, decay = logs[:, :, 2:5], logs[:, :, 5:8]
    static = logs[:, :, 0]
    return np.column_stack((static - static.mean(1, keepdims=True),
                            (rise - rise.mean(2, keepdims=True)).reshape(len(x), -1),
                            (decay - decay.mean(2, keepdims=True)).reshape(len(x), -1)))


def radial_features(view, centers):
    dist = (view * view).sum(1)[:, None] + (centers * centers).sum(1) - 2 * view @ centers.T
    return np.exp(-np.maximum(dist, 0.) / view.shape[1])


def fit_gases(x, y, seed):
    floor = np.maximum(np.median(np.abs(x), axis=0).reshape(16, 8) * 1e-6, 1e-12)
    features = gas_shape(x, floor)
    mean, scale = features.mean(0), np.maximum(features.std(0), 1e-6)
    view = np.clip((features - mean) / scale, -8., 8.)
    counts = np.bincount(y, minlength=6)
    if np.any(counts == 0):
        raise ValueError("six-class branch needs all classes")
    rng = np.random.default_rng(seed)
    centers = view[np.concatenate([rng.choice(np.flatnonzero(y == k), min(48, n), replace=False)
                                   for k, n in enumerate(counts)])]
    design = np.column_stack((np.ones(len(y)), radial_features(view, centers)))
    weights = len(y) / (6 * counts[y])
    gram = (design.T * weights) @ design + .25 * np.eye(design.shape[1])
    coefs = np.linalg.solve(gram, (design.T * weights) @ np.eye(6)[y])
    return {"shape_centers": centers, "shape_mean": mean, "shape_scale": scale,
            "shape_floor": floor, "shape_coef": coefs}


def blend_gases(x, scores, state):
    view = np.clip((gas_shape(x, state["shape_floor"]) - state["shape_mean"]) / state["shape_scale"], -8., 8.)
    kernels = radial_features(view, state["shape_centers"])
    logits = 6 * (kernels @ state["shape_coef"][1:] + state["shape_coef"][0])
    probabilities = np.exp(logits - logits.max(1, keepdims=True))
    probabilities /= probabilities.sum(1, keepdims=True)
    weight = .65 * np.minimum(1., 2 * kernels.max(1, keepdims=True))
    return (1. - weight) * scores + weight * probabilities


def nearest(settings, centers):
    return sum((settings[:, i, None] - centers[None, :, i]) ** 2 for i in range(3)).argmin(1)


def regression_stats(task, x):
    if task == "B":
        channel_scale = np.maximum(np.median(np.abs(x.reshape(-1, 17)), axis=0), 1e-8)
        return {"target_view": np.array(task), "channel_scale": channel_scale}
    center = x[:, 21:].mean(0)
    scale = np.maximum(x[:, 21:].std(0), [1., .01, 1.])
    settings = (x[:, 21:] - center) / scale
    sample = settings[np.linspace(0, len(x) - 1, min(4096, len(x)), dtype=int)]
    centers = [sample[0]]
    dist = np.full(len(sample), np.inf)
    for _ in range(5):
        dist = np.minimum(dist, ((sample - centers[-1]) ** 2).sum(1))
        if dist.max() < .1:
            break
        centers.append(sample[dist.argmax()])
    centers = np.asarray(centers)
    for _ in range(6):
        group = nearest(sample, centers)
        centers = np.array([sample[group == k].mean(0) if np.any(group == k) else centers[k]
                            for k in range(len(centers))])
    group = nearest(settings, centers)
    sensors = x[:, :21]
    local = [sensors[group == k] for k in range(len(centers))]
    return {"target_view": np.array(task), "setting_mean": center, "setting_scale": scale,
            "centers": centers, "sensor_mean": np.asarray([v.mean(0) for v in local]),
            "sensor_scale": np.asarray([np.maximum(v.std(0), np.maximum(.01 * sensors.std(0), 1e-6)) for v in local])}


def regression_view(task, x, hidden, state):
    if task == "B":
        channels = x.reshape(-1, 2, 17)
        transformed = np.arcsinh(channels / state["channel_scale"])
        energy = np.maximum(channels[:, :, :3], 0.)
        fractions = energy / np.maximum(energy.sum(2, keepdims=True), 1e-12)
        return np.column_stack((x, hidden, transformed[:, 0] - transformed[:, 1], fractions.reshape(len(x), -1)))
    group = nearest((x[:, 21:] - state["setting_mean"]) / state["setting_scale"], state["centers"])
    within = np.clip((x[:, :21] - state["sensor_mean"][group]) / state["sensor_scale"][group], -8., 8.)
    return np.column_stack((x, hidden, within))
