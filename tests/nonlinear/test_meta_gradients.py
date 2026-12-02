"""Outer derivatives are checked against an independent NumPy unrolled learner."""
import importlib.util
import unittest
if importlib.util.find_spec('torch') is None:
    raise unittest.SkipTest('optional nonlinear dependency torch is absent')

import importlib
import numpy as np
import torch

from checks import nonlinear_reference as reference
from prepared_learning.nonlinear.baselines import get_method
from prepared_learning.nonlinear.adaptation import adapt_neural
from prepared_learning.nonlinear.config import MethodConfig, Phase, StudyConfig, TRAINED_IDS
from prepared_learning.nonlinear.data import RngKey, source_bank


class MetaGradientTests(unittest.TestCase):
    def setUp(self):
        try:
            self.api = importlib.import_module('prepared_learning.nonlinear.meta')
        except ModuleNotFoundError:
            self.fail('exact outer objective and gradients are not implemented')
        self.key = RngKey('mechanism2026110302', Phase.MECHANISM)
        self.study = StudyConfig(phase=Phase.FIXTURE, d=3, width=6, support_size=4, train_tasks=3, validation_tasks=2, train_queries=7, validation_queries=9, target_queries=7, logical_meta_batch=3)
        self.bank = source_bank(self.study, self.key)

    def config(self, method_id, steps=2):
        values = {'penalty': .03} if method_id in ('B7', 'B9') else {'inner_rate': .03}
        return MethodConfig(method_id, input_dimension=3, width=6, steps=steps, outer_rate=3e-4, **values)

    def check_gradient(self, method_id, signed=False):
        config = self.config(method_id)
        method = get_method(method_id)
        meta = method.initialize(config, self.key)
        if signed:
            meta['alpha'] = torch.linspace(-.02, .03, 30, dtype=torch.float64, requires_grad=True)
        objective = self.api.outer_objective(method, meta, self.bank.train, config)
        analytic = dict(zip(meta, torch.autograd.grad(objective, tuple(meta.values()))))
        arrays = {name: value.detach().numpy().copy() for name, value in meta.items()}
        episodes = [(episode.support.X, episode.support.y, episode.query_inputs.X, episode.query_y) for episode in self.bank.train]
        independent_loss = reference.numpy_outer_objective(method_id, arrays, episodes, config.steps, config.inner_rate, config.penalty)
        self.assertAlmostEqual(float(objective.detach()), independent_loss, delta=1e-10)
        for name, point in arrays.items():
            def objective_at(value):
                candidate = dict(arrays, **{name: value})
                return reference.numpy_outer_objective(method_id, candidate, episodes, config.steps, config.inner_rate, config.penalty)
            actual = analytic[name].detach().numpy()
            self.assertGreater(np.linalg.norm(actual), 1e-8, f'{method_id}:{name} fixture is degenerate')
            for step in (1e-4, 3e-5, 1e-5):
                numerical = reference.central_difference(objective_at, point, step)
                error = np.linalg.norm(numerical-actual)/np.linalg.norm(actual)
                self.assertLess(error, 1e-5, f'{method_id}:{name} at step {step}: {error}')
        return analytic

    def test_F_U_gamma_two_step_central_differences(self):
        self.assertEqual(set(self.check_gradient('F')), {'U', 'gamma'})

    def test_Z_ASI_linear_floor_outer_gradients(self):
        for method_id in ('B1', 'B2', 'B3'):
            with self.subTest(method=method_id):
                self.check_gradient(method_id)

    def test_MAML_V_a_outer_gradients(self):
        self.assertEqual(set(self.check_gradient('B4')), {'V', 'a'})

    def test_MetaSGD_init_positive_negative_alpha(self):
        gradient = self.check_gradient('B5', signed=True)
        self.assertEqual(set(gradient), {'V', 'a', 'alpha'})
        self.assertGreater(float(gradient['alpha'][:15].detach().norm()), 1e-6)
        self.assertGreater(float(gradient['alpha'][15:].detach().norm()), 1e-6)

    def test_B6_B7_features_B9_H_outer_gradients(self):
        for method_id in ('B6', 'B7', 'B9'):
            with self.subTest(method=method_id):
                self.check_gradient(method_id)

    def test_microbatch_same_16_one_Adam_update(self):
        episodes = tuple(self.bank.train[index % 3] for index in range(16))
        for method_id in TRAINED_IDS:
            for steps in (2, 5):
                with self.subTest(method=method_id, steps=steps):
                    config = self.config(method_id, steps)
                    method = get_method(method_id)
                    meta = method.initialize(config, self.key)
                    expected = self.api.outer_gradients(method, meta, episodes, config, microbatch=1)
                    for size in (3, 16):
                        actual = self.api.outer_gradients(method, meta, episodes, config, microbatch=size)
                        for name in expected:
                            torch.testing.assert_close(actual[name], expected[name], rtol=1e-9, atol=1e-11)
                        left, left_state = self.api.apply_outer_update(meta, expected, {}, 3e-4)
                        right, right_state = self.api.apply_outer_update(meta, actual, {}, 3e-4)
                        self.assertEqual((left_state['step'], right_state['step']), (1, 1))
                        for name in left:
                            torch.testing.assert_close(left[name], right[name], rtol=1e-9, atol=1e-11)

    def test_outer_Adam_matches_torch_and_releases_old_graph(self):
        config = self.config('F')
        meta = get_method('F').initialize(config, self.key)
        parameters = {name: value.detach().clone().requires_grad_() for name, value in meta.items()}
        optimizer = torch.optim.Adam(list(parameters.values()), lr=3e-4, betas=(.9, .999), eps=1e-8, weight_decay=0)
        state = {}
        for update in range(4):
            gradients = {name: torch.full_like(value, .1*(update+1)) for name, value in meta.items()}
            for name in parameters:
                parameters[name].grad = gradients[name].clone()
            optimizer.step()
            meta, state = self.api.apply_outer_update(meta, gradients, state, 3e-4)
            for name in meta:
                torch.testing.assert_close(meta[name], parameters[name], rtol=1e-12, atol=1e-14)
                self.assertTrue(meta[name].is_leaf and meta[name].requires_grad)

    def test_outer_Adam_keeps_representable_weighted_large_moments(self):
        # Squaring5e154 first overflows, but Adam's weighted second moment
        # and its parameter update are representable in the required float64.
        point = torch.tensor([.5, -.25], dtype=torch.float64, requires_grad=True)
        gradient = torch.tensor([5e154, -4e154], dtype=torch.float64)
        reference_point = point.detach().clone().requires_grad_()
        reference = torch.optim.Adam([reference_point], lr=1e-4, foreach=False, fused=False)
        reference.state[reference_point] = {'step': torch.tensor(8.), 'exp_avg': torch.zeros_like(point), 'exp_avg_sq': torch.zeros_like(point)}
        reference_point.grad = gradient.clone()
        reference.step()
        state = {'step': 8, 'first': {'theta': torch.zeros_like(point)}, 'second': {'theta': torch.zeros_like(point)}}
        try:
            actual, updated = self.api.apply_outer_update({'theta': point}, {'theta': gradient}, state, 1e-4)
        except FloatingPointError as exc:
            self.fail(f'representable Adam update was rejected: {exc}')
        self.assertTrue(bool(torch.isfinite(updated['second']['theta']).all()))
        torch.testing.assert_close(actual['theta'], reference_point, rtol=1e-14, atol=1e-15)
        torch.testing.assert_close(updated['second']['theta'], reference.state[reference_point]['exp_avg_sq'], rtol=1e-14, atol=0.)
        self.assertAlmostEqual(float(actual['theta'][0].detach()), .4999511245815239, delta=1e-15)
        self.assertTrue(actual['theta'].is_leaf and actual['theta'].requires_grad)

    def test_outer_Adam_takes_square_root_before_large_bias_correction(self):
        point = torch.tensor([.5], dtype=torch.float64, requires_grad=True)
        gradient = torch.ones_like(point)
        state = {'step': 8, 'first': {'theta': torch.full_like(point, 1e153)}, 'second': {'theta': torch.full_like(point, 1e307)}}
        reference_point = point.detach().clone().requires_grad_()
        reference = torch.optim.Adam([reference_point], lr=1e-4, foreach=False, fused=False)
        reference.state[reference_point] = {'step': torch.tensor(8.), 'exp_avg': state['first']['theta'].clone(), 'exp_avg_sq': state['second']['theta'].clone()}
        reference_point.grad = gradient.clone()
        reference.step()
        actual, updated = self.api.apply_outer_update({'theta': point}, {'theta': gradient}, state, 1e-4)
        self.assertLess(float(reference_point.detach()), .499999)
        torch.testing.assert_close(actual['theta'], reference_point, rtol=1e-14, atol=1e-15)
        torch.testing.assert_close(updated['second']['theta'], reference.state[reference_point]['exp_avg_sq'], rtol=1e-14, atol=0.)
        self.assertEqual(float(state['second']['theta']), 1e307)
        self.assertEqual(float(state['first']['theta']), 1e153)

    def test_query_truth_or_validation_rejected_from_outer_training(self):
        config = self.config('F')
        method = get_method('F')
        meta = method.initialize(config, self.key)
        with self.assertRaises((ValueError, TypeError)):
            self.api.outer_objective(method, meta, self.bank.validation, config)
        with self.assertRaises((ValueError, TypeError)):
            self.api.outer_objective(method, meta, [{'hidden': {'truth': 1.}}], config)

    def test_coordinate_and_mapping_reordering_preserves_algorithm(self):
        config = self.config('B5', steps=5)
        method = get_method('B5')
        meta = method.initialize(config, self.key)
        meta['alpha'] = torch.linspace(-.02, .03, 30, dtype=torch.float64, requires_grad=True)
        permutation = torch.tensor([2, 0, 5, 1, 4, 3])
        permuted = {'alpha': torch.cat((meta['alpha'][:24].reshape(6, 4)[permutation].reshape(-1), meta['alpha'][24:][permutation])), 'a': meta['a'][permutation], 'V': meta['V'][permutation]}
        original = adapt_neural(config, meta, self.bank.train[0].support, 5, False)
        reordered = adapt_neural(config, permuted, self.bank.train[0].support, 5, False)
        torch.testing.assert_close(original['V'][permutation], reordered['V'], rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(original['a'][permutation], reordered['a'], rtol=1e-10, atol=1e-12)
        left = self.api.outer_gradients(method, meta, self.bank.train, config, 3)
        right = self.api.outer_gradients(method, permuted, self.bank.train, config, 3)
        torch.testing.assert_close(left['V'][permutation], right['V'], rtol=1e-9, atol=1e-11)
        torch.testing.assert_close(left['a'][permutation], right['a'], rtol=1e-9, atol=1e-11)
        torch.testing.assert_close(torch.cat((left['alpha'][:24].reshape(6, 4)[permutation].reshape(-1), left['alpha'][24:][permutation])), right['alpha'], rtol=1e-9, atol=1e-11)
