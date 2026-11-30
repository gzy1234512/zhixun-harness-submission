"""Bounded vibration correction for a legacy B residual model."""
import json

import numpy as np

ACTION = 'b_vibration_correction'
KIND = 'b.rul.vibration.v1'
BLEND = .35
MAX_CHANGE = 90.


def available(side):
    return side is not None and 'kind' not in side and 'children' in side


def view(native, x, side):
    hidden, logits = native.forward(native.normalized(x))
    logged = np.sign(x) * np.log1p(abs(x) / side['log_scale'])
    pieces = [x, hidden, logits, logged]
    for key in ('horizontal_bands', 'vertical_bands'):
        energy = np.maximum(x[:, side[key]], 0.)
        pieces.append(energy / np.maximum(energy.sum(axis=1, keepdims=True), 1e-12))
    pieces.append(logged[:, side['horizontal_indices']] - logged[:, side['vertical_indices']])
    return np.column_stack(pieces), logits[:, 0]


def fit_correction(parent, x, y):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from .model import Predictor, tree_output

    if not available(parent.extension):
        raise ValueError('B correction requires the existing residual head')
    native = parent.native
    paths = [json.loads(path) for path in native.meta['paths']]
    horizontal = {p[-1][1]: i for i, p in enumerate(paths) if p[-2] == ['key', 'horizontal']}
    vertical = {p[-1][1]: i for i, p in enumerate(paths) if p[-2] == ['key', 'vertical']}
    if len(horizontal) != 17 or set(horizontal) != set(vertical):
        raise ValueError('B requires 17 matching features in each vibration channel')
    bands = ('band1_energy_0_2k', 'band2_energy_2k_6k', 'band3_energy_6k_12k')
    names = sorted(horizontal)
    correction = {
        'horizontal_indices': np.array([horizontal[name] for name in names]),
        'vertical_indices': np.array([vertical[name] for name in names]),
        'horizontal_bands': np.array([horizontal[name] for name in bands]),
        'vertical_bands': np.array([vertical[name] for name in bands]),
        'log_scale': np.maximum(np.median(abs(x), axis=0), 1e-6),
    }
    inputs, logits = view(native, x, correction)
    targets = (y - native.meta['target_mean']) / native.meta['target_scale'] - logits
    estimator = HistGradientBoostingRegressor(loss='squared_error', max_iter=120, max_depth=4, max_leaf_nodes=15,
        learning_rate=.08, min_samples_leaf=40, l2_regularization=10., max_bins=128,
        early_stopping=False, random_state=native.meta['seed']).fit(inputs, targets)
    rounds, size = len(estimator._predictors), 2 * estimator.max_leaf_nodes - 1
    correction.update(features=np.zeros((rounds, size), dtype=np.intp), thresholds=np.zeros((rounds, size)),
                      values=np.zeros((rounds, size)), children=np.zeros((rounds, size, 2), dtype=np.intp),
                      depth=np.array(estimator.max_depth), intercept=np.array(estimator._baseline_prediction.item()))
    for index, (tree,) in enumerate(estimator._predictors):
        nodes = tree.nodes
        count = len(nodes)
        leaf = nodes['is_leaf'].astype(bool)
        correction['features'][index, :count] = nodes['feature_idx']
        correction['thresholds'][index, :count] = nodes['num_threshold']
        correction['values'][index, :count] = nodes['value']
        correction['children'][index, :count, 0] = np.where(leaf, np.arange(count), nodes['left'])
        correction['children'][index, :count, 1] = np.where(leaf, np.arange(count), nodes['right'])
    np.testing.assert_allclose(tree_output(inputs[:256], correction), estimator.predict(inputs[:256]),
                               atol=1e-10, rtol=1e-10)
    side = {**parent.extension, 'kind': np.array(KIND), **{'correction_' + k: v for k, v in correction.items()}}
    return Predictor('B', native, side), {'epochs': 0, 'solver_fits': 1, 'trees': rounds,
                                       'blend': BLEND, 'max_change_minutes': MAX_CHANGE}


def predict(native, x, side):
    from .model import Predictor, tree_output

    baseline = {k: v for k, v in side.items() if k != 'kind' and not k.startswith('correction_')}
    correction = {k.removeprefix('correction_'): v for k, v in side.items() if k.startswith('correction_')}
    parent_prediction = Predictor('B', native, baseline).predict(x)
    inputs, logits = view(native, x, correction)
    scale = native.meta['target_scale']
    offset = np.clip(tree_output(inputs, correction) * scale, -2 * MAX_CHANGE, 2 * MAX_CHANGE)
    estimate = np.maximum(0., logits * scale + native.meta['target_mean'] + offset)
    return np.maximum(0., parent_prediction + np.clip(BLEND * (estimate - parent_prediction), -MAX_CHANGE, MAX_CHANGE))
