"""Regularized gas classifier trained with simulated sensor and transient drift."""
import numpy as np

DRIFT_WEIGHT = .35
AUGMENTED_COPIES = 8
FIRST_AUGMENTATION_SEED = 3100
REGULARIZATION_C = .1


def perturb(x, seed, amplitude, channel, kinetics, noise):
    """Apply shared sensor/family gains and independent measurement noise."""
    rng = np.random.default_rng(seed)
    sample_gain = rng.normal(0, amplitude, size=(len(x), 1, 1))
    sensor_gain = rng.normal(0, channel, size=(1, 16, 1))
    family_gain = rng.normal(0, kinetics, size=(1, 16, 4))[:, :, [0, 1, 2, 2, 2, 3, 3, 3]]
    feature_gain = rng.normal(0, kinetics * .35, size=(1, 16, 8))
    sample_noise = rng.normal(0, noise, size=(len(x), 16, 8))
    gain = np.exp(sample_gain + sensor_gain + family_gain + feature_gain + sample_noise)
    return (x.reshape(-1, 16, 8) * gain).reshape(x.shape)


def contrast_view(x, floor):
    sensors = np.log(np.maximum(np.abs(x.reshape(-1, 16, 8)), floor))
    steady = sensors[:, :, :2]
    response = steady[:, :, :1]
    rise, decay = sensors[:, :, 2:5], sensors[:, :, 5:8]
    features = np.concatenate((
        rise - rise.mean(axis=2, keepdims=True),
        decay - decay.mean(axis=2, keepdims=True),
        steady - steady.mean(axis=1, keepdims=True),
        rise - response,
        decay - response,
    ), axis=2)
    return features.reshape(len(x), 16 * 14)


def design(x, floor, center, scale):
    return np.clip((contrast_view(x, floor) - center) / scale, -4, 4)


def fit(x, y, class_count):
    from sklearn.linear_model import LogisticRegression

    if not np.array_equal(np.unique(y), np.arange(class_count)):
        raise ValueError("drift calibration needs all configured gas classes in authorized train")

    floor = np.maximum(np.median(np.abs(x), axis=0).reshape(16, 8), 1e-8) * 1e-6
    original = contrast_view(x, floor)
    center = original.mean(axis=0)
    scale = np.maximum(original.std(axis=0), .08)
    perturbed = [design(perturb(x, FIRST_AUGMENTATION_SEED + index, .30, .26, .19, .035),
                        floor, center, scale) for index in range(AUGMENTED_COPIES)]
    features = np.concatenate([np.clip((original - center) / scale, -4, 4), *perturbed])
    targets = np.tile(y, AUGMENTED_COPIES + 1)
    # Training copies increase coverage while the penalty keeps the original sample scale.
    model = LogisticRegression(C=REGULARIZATION_C / (AUGMENTED_COPIES + 1),
                               class_weight="balanced", max_iter=300).fit(features, targets)
    side = {"drift_floor": floor, "drift_center": center, "drift_scale": scale,
            "drift_weights": model.coef_, "drift_bias": model.intercept_}
    np.testing.assert_allclose(probabilities(x[:32], side), model.predict_proba(features[:32]),
                               rtol=1e-12, atol=1e-12)
    return side


def probabilities(x, side):
    features = design(x, side["drift_floor"], side["drift_center"], side["drift_scale"])
    logits = features @ side["drift_weights"].T + side["drift_bias"]
    logits -= logits.max(axis=1, keepdims=True)
    probabilities = np.exp(logits)
    return probabilities / probabilities.sum(axis=1, keepdims=True)
