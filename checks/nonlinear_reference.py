"""Independent NumPy/manual/finite-difference nonlinear mechanism reference.

This module does not import the training implementation or its math/RNG helpers.
Its algorithmic reference states are plain named arrays in independent code.
"""
import hashlib
import json
import math
from collections.abc import Mapping

import numpy as np


def _q(X):
    return np.column_stack((X, np.ones(len(X))))


def _activation(values, name):
    if name == 'tanh':
        return np.tanh(values), 1-np.tanh(values)**2
    if name == 'identity':
        return values, np.ones_like(values)
    if name == 'relu':
        return np.maximum(values, 0), (values > 0).astype(values.dtype)
    raise ValueError('unknown independent reference activation')


def numpy_forward(state: Mapping, X: np.ndarray, activation='tanh'):
    q = _q(np.asarray(X))
    hidden, _ = _activation(q@state['V'].T, activation)
    result = hidden@state['a']
    if 'w' in state:
        result = result+state['b']*(q@state['w'])
    return result


def manual_support_gradient(state: Mapping, X: np.ndarray, y: np.ndarray, activation='tanh'):
    q = _q(np.asarray(X))
    hidden, derivative = _activation(q@state['V'].T, activation)
    residual = (numpy_forward(state, X, activation)-y)/len(y)
    gradient = {'V': (residual[:, None]*derivative*state['a'][None, :]).T@q, 'a': hidden.T@residual}
    if 'w' in state:
        gradient['w'] = state['b']*(q.T@residual)
        gradient['b'] = np.asarray(residual@(q@state['w']))
    return gradient


def numpy_step(state: Mapping, X: np.ndarray, y: np.ndarray, rate, activation='tanh'):
    gradient = manual_support_gradient(state, X, y, activation)
    return {name: value-rate*gradient[name] for name, value in state.items()}


def numerical_jacobian(state: Mapping, X: np.ndarray, step=1e-25):
    if not math.isfinite(step) or step <= 0:
        raise ValueError('positive reference differentiation step required')
    copied = {name: np.asarray(value, dtype=np.complex128).copy() for name, value in state.items()}
    columns = []
    for name, value in copied.items():
        for index in np.ndindex(value.shape):
            value[index] += 1j*step
            columns.append(numpy_forward(copied, X).imag/step)
            value[index] -= 1j*step
    return np.column_stack(columns)


def central_difference(fn, point: np.ndarray, step: float):
    point = np.asarray(point, dtype=np.float64)
    gradient = np.empty_like(point)
    for index in np.ndindex(point.shape):
        left, right = point.copy(), point.copy()
        left[index] -= step
        right[index] += step
        gradient[index] = (fn(right)-fn(left))/(2*step)
    return gradient


def numpy_task_prediction(method_id, meta, Xs, ys, Xq, steps, rate, penalty):
    """Independent task algorithm for central differences of the outer loss."""
    qs, qq = _q(Xs), _q(Xq)
    if method_id in ('B6', 'B7'):
        c = np.logaddexp(0., meta['gamma'])
        ps = np.column_stack((np.tanh(qs@meta['U'].T), c*qs))
        pq = np.column_stack((np.tanh(qq@meta['U'].T), c*qq))
        if method_id == 'B7':
            return pq@ps.T@np.linalg.solve(ps@ps.T+len(ys)*penalty*np.eye(len(ys)), ys)
        coefficient = np.zeros(ps.shape[1])
        for _ in range(steps):
            coefficient = coefficient-rate*ps.T@(ps@coefficient-ys)/len(ys)
        return pq@coefficient
    if method_id == 'B9':
        H = meta['H']
        kss = np.exp(-.5*np.sum(((Xs[:, None, :]-Xs[None, :, :])@H)**2, axis=-1))
        kqs = np.exp(-.5*np.sum(((Xq[:, None, :]-Xs[None, :, :])@H)**2, axis=-1))
        return kqs@np.linalg.solve(kss+len(ys)*penalty*np.eye(len(ys)), ys)
    if method_id == 'F':
        rows = meta['U'].shape[0]
        state = {'V': np.vstack((meta['U'], np.zeros((1, qs.shape[1])))), 'a': np.r_[np.zeros(rows), np.logaddexp(0., meta['gamma'])]}
    elif method_id == 'B1':
        state = {'V': meta['U'].copy(), 'a': np.zeros(meta['U'].shape[0])}
    elif method_id == 'B2':
        state = {'V': np.vstack((meta['U'], meta['U'])), 'a': np.r_[meta['h'], -meta['h']]}
    elif method_id == 'B3':
        state = {'V': meta['U'].copy(), 'a': np.zeros(meta['U'].shape[0]), 'w': np.zeros(qs.shape[1]), 'b': np.asarray(np.logaddexp(0., meta['gamma']))}
    elif method_id in ('B4', 'B5'):
        state = {'V': meta['V'].copy(), 'a': meta['a'].copy()}
    else:
        raise ValueError('independent outer reference only supports trained methods')
    for _ in range(steps):
        gradient = manual_support_gradient(state, Xs, ys)
        if method_id == 'B5':
            split = state['V'].size
            state = {'V': state['V']-meta['alpha'][:split].reshape(state['V'].shape)*gradient['V'], 'a': state['a']-meta['alpha'][split:]*gradient['a']}
        else:
            state = {name: value-rate*gradient[name] for name, value in state.items()}
    return numpy_forward(state, Xq)


def numpy_outer_objective(method_id, meta, episodes, steps, rate, penalty):
    losses = []
    for Xs, ys, Xq, yq in episodes:
        prediction = numpy_task_prediction(method_id, meta, Xs, ys, Xq, steps, rate, penalty)
        losses.append(float(np.mean((prediction-yq)**2)/2))
    return float(np.mean(losses))


def reference_report():
    encoded = json.dumps(['mechanism2026110302', 'independent-numpy-fixtures', 1], separators=(',', ':')).encode()
    words = np.frombuffer(hashlib.sha256(encoded).digest(), dtype='<u4')
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(words)))
    U = rng.normal(size=(5, 4))/2
    state = {'V': np.vstack((U, np.zeros((1, 4)))), 'a': np.r_[np.zeros(5), 1.]}
    X, Xq, y = rng.normal(size=(4, 3)), rng.normal(size=(7, 3)), np.array([1., -.3, .7, .4])
    qs, qq = _q(X), _q(Xq)
    z = qs.T@y/4
    phi = np.tanh(qq@U.T)
    kernel = phi@phi.T+qq@qq.T
    jacobian = numerical_jacobian(state, Xq)
    kernel_error = float(np.linalg.norm(jacobian@jacobian.T-kernel)/np.linalg.norm(kernel))
    steps = []
    for eta in (.001, .03, .4):
        actual = numpy_forward(numpy_step(state, X, y, eta), Xq)
        expected = eta*phi@np.tanh(qs@U.T).T@y/4+np.tanh(eta*(qq@z))
        steps.append({'eta': eta, 'max_absolute_error': float(np.max(np.abs(actual-expected)))})
    passed = kernel_error < 1e-9 and all(item['max_absolute_error'] < 1e-11 for item in steps)
    return {'schema_version': 1, 'phase': 'mechanism', 'status': 'pass' if passed else 'failed', 'reference': 'independent NumPy/manual/complex-step', 'fixture': {'d': 3, 'm': 6, 'n': 4, 'parameters': 30, 'root': 'mechanism2026110302'}, 'kernel_relative_error': kernel_error, 'first_step_errors': steps, 'claim_scope': 'finite independent algebra checks, not primary hypothesis evidence'}


def adversarial_reference_report():
    words = np.frombuffer(hashlib.sha256(b'mechanism2026110302:independent-adversarial-v1').digest(), dtype='<u4')
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(words)))
    U, X, Xq = rng.normal(size=(5, 4))/2, rng.normal(size=(4, 3)), rng.normal(size=(7, 3))
    y = np.array([1., -.3, .7, .4])
    fixtures = {}
    for label, support, labels, c, scale in (
        ('ordinary', X, y, 1., 1.), ('n1', X[:1], y[:1], 1., 1.),
        ('repeated', np.repeat(X[:1], 4, axis=0), y, 1., 1.),
        ('zero_labels', X, y*0, 1., 1.), ('high_noise', X, y+rng.normal(size=4)*20, 1., 1.),
        ('small_c', X, y, 1e-4, 1e-4), ('large_c', X, y, 10., 1.),
        ('saturated', X*100, y, 3., 100.), ('small_features', X, y, 1., 1e-4)):
        eta = .03
        state = {'V': np.vstack((scale*U, np.zeros((1, 4)))), 'a': np.r_[np.zeros(5), c]}
        actual = numpy_forward(numpy_step(state, support, labels, eta), Xq)
        z = _q(support).T@labels/len(labels)
        feature = eta*np.tanh(_q(Xq)@(scale*U).T)@np.tanh(_q(support)@(scale*U).T).T@labels/len(labels)
        floor = c*np.tanh(eta*c*(_q(Xq)@z))
        expected = feature+floor
        error = float(np.linalg.norm(actual-expected))
        norm = float(np.linalg.norm(expected))
        relative = error/norm if norm else None
        passed = error == 0 if norm == 0 else relative < 1e-9
        # Check the floor on its own so a tiny floor cannot hide behind features.
        finite_special = state['a'][-1]*np.tanh(_q(Xq)@numpy_step(state, support, labels, eta)['V'][-1])
        floor_error = float(np.linalg.norm(finite_special-floor))
        floor_scale = float(np.linalg.norm(floor))
        floor_pass = floor_error == 0 if floor_scale == 0 else floor_error/floor_scale < 1e-9
        fixtures[label] = {'passed': bool(passed and floor_pass), 'relative_error': relative, 'absolute_error': error, 'reference_norm': norm, 'floor_error': floor_error, 'floor_reference_norm': floor_scale}
    zero = {'V': np.zeros((6, 4)), 'a': np.zeros(6)}
    for label, activation in (('all_zero', 'tanh'), ('relu_at_zero', 'relu')):
        gradient = manual_support_gradient(zero, X, y, activation)
        fixtures[label] = {'passed': all(np.count_nonzero(value) == 0 for value in gradient.values()), 'gradient_norm': float(sum(np.linalg.norm(value) for value in gradient.values()))}
    dead = {'V': np.vstack((U, np.zeros((1, 4)))), 'a': np.zeros(6)}
    for _ in range(5):
        dead = numpy_step(dead, X, y, .03)
    fixtures['dead_special'] = {'passed': bool(np.count_nonzero(dead['V'][-1]) == 0 and dead['a'][-1] == 0), 'remaining_units_can_learn': bool(np.linalg.norm(dead['a'][:-1]) > 0)}
    initial = {'V': np.vstack((U, np.zeros((1, 4)))), 'a': np.r_[np.zeros(5), 1.]}
    qs, qq = _q(X), _q(Xq)
    z = qs.T@y/len(y)
    expected = .03*qq@(U.T@U+np.eye(4))@z
    identity_error = float(np.linalg.norm(numpy_forward(numpy_step(initial, X, y, .03, 'identity'), Xq, 'identity')-expected))
    fixtures['identity'] = {'passed': identity_error < 1e-11, 'absolute_error': identity_error}
    floor = {'V': U.copy(), 'a': np.zeros(5), 'w': np.zeros(4), 'b': np.asarray(1.)}
    expected = .03*np.tanh(qq@U.T)@np.tanh(qs@U.T).T@y/len(y)+.03*qq@z
    special_error = float(np.linalg.norm(numpy_forward(numpy_step(floor, X, y, .03), Xq)-expected))
    Jf, Jl = numerical_jacobian(initial, Xq), numerical_jacobian(floor, Xq)
    kernel_error = float(np.linalg.norm(Jf@Jf.T-Jl@Jl.T))
    fixtures['special_identity'] = {'passed': special_error < 1e-11 and kernel_error < 1e-11, 'absolute_error': special_error, 'initial_kernel_error': kernel_error, 'parameter_counts': [sum(value.size for value in initial.values()), sum(value.size for value in floor.values())]}
    order = np.array([2, 0, 5, 1, 4, 3])
    permuted = {'V': initial['V'][order], 'a': initial['a'][order]}
    left, right = initial, permuted
    for _ in range(5):
        left, right = numpy_step(left, X, y, .03), numpy_step(right, X, y, .03)
    permutation_error = float(np.linalg.norm(numpy_forward(left, Xq)-numpy_forward(right, Xq)))
    fixtures['parameter_reordering'] = {'passed': permutation_error < 1e-11, 'absolute_error': permutation_error}
    reset = {name: value.copy() for name, value in initial.items()}
    changed = numpy_step(reset, X, y, .03)
    fixtures['independent_reset'] = {'passed': all(np.array_equal(value, reset[name]) for name, value in initial.items()) and any(not np.array_equal(value, changed[name]) for name, value in initial.items())}
    return {'status': 'pass' if all(row['passed'] for row in fixtures.values()) else 'failed', 'fixtures': fixtures, 'reference': 'independent NumPy/manual derivatives; no production math imports'}


if __name__ == '__main__':
    report = reference_report()
    report['adversarial'] = adversarial_reference_report()
    if report['adversarial']['status'] != 'pass':
        report['status'] = 'failed'
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    raise SystemExit(0 if report['status'] == 'pass' else 1)
