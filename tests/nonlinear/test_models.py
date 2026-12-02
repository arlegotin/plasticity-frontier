"""Counts and initializer invariants catch hidden freezing, tying and scaling."""
import importlib.util
import unittest
if importlib.util.find_spec('torch') is None:
    raise unittest.SkipTest('optional nonlinear dependency torch is absent')

import importlib
import numpy as np
import torch

from prepared_learning.nonlinear.config import MethodConfig, Phase
from prepared_learning.nonlinear.data import QueryInputs, RngKey


class ModelTests(unittest.TestCase):
    def setUp(self):
        try:
            self.api = importlib.import_module('prepared_learning.nonlinear.models')
        except ModuleNotFoundError:
            self.fail('functional nonlinear initializers are not implemented')
        self.key = RngKey('mechanism2026110302', Phase.MECHANISM)
        self.inputs = QueryInputs(np.vstack((np.zeros((1, 8)), np.full((1, 8), 1e6), np.full((1, 8), -1e6), np.eye(8))), 'train', self.key)

    def test_F_Z_structural_zero_adversarial(self):
        for method_id in ('F', 'B1'):
            config = MethodConfig(method_id, inner_rate=.01)
            meta = self.api.initialize_meta(config, self.key)
            state = self.api.construct_task(config, meta, training=True)
            output = self.api.predict_neural(state, self.inputs)
            self.assertTrue(torch.equal(output, torch.zeros(11, dtype=torch.float64)))
            random = QueryInputs(np.random.default_rng(8).normal(size=(40, 8)), 'train', self.key)
            self.assertTrue(torch.equal(self.api.predict_neural(state, random), torch.zeros(40, dtype=torch.float64)))

    def test_ASI_roundoff_bounded(self):
        config = MethodConfig('B2', inner_rate=.01)
        state = self.api.construct_task(config, self.api.initialize_meta(config, self.key), True)
        output = self.api.predict_neural(state, self.inputs)
        # Standard sum roundoff bound: |sum terms| <= gamma_32 sum |terms|.
        bound = 32*np.finfo(float).eps/(1-32*np.finfo(float).eps)*float(state['a'].detach().abs().sum())
        self.assertLessEqual(float(output.detach().abs().max()), bound)
        self.assertNotEqual(state['V'][:16].data_ptr(), state['V'][16:].data_ptr())

    def test_all_320_coordinates(self):
        for method_id in ('F', 'B1', 'B2', 'B3', 'B4', 'B5', 'B8'):
            config = MethodConfig(method_id, inner_rate=.01)
            state = self.api.construct_task(config, self.api.initialize_meta(config, self.key), True)
            self.assertEqual(sum(value.numel() for value in state.values()), 320)
            self.assertTrue(all(value.requires_grad for value in state.values()))

    def test_initializer_counts(self):
        expected = {'F': 280, 'B0': 0, 'B1': 288, 'B2': 160, 'B3': 280, 'B4': 320, 'B5': 640, 'B6': 280, 'B7': 289, 'B8': 0, 'B9': 64}
        for method_id, count in expected.items():
            config = MethodConfig(method_id, inner_rate=.01 if method_id not in ('B0', 'B7', 'B9') else None)
            meta = self.api.initialize_meta(config, self.key)
            self.assertEqual(self.api.parameter_counts(config, meta, None).meta_scalars, count)
        config = MethodConfig('B5', inner_rate=.01)
        counts = self.api.parameter_counts(config, self.api.initialize_meta(config, self.key), None)
        self.assertEqual(counts.meta_rate_scalars, 320)

    def test_task_reset_no_alias_and_outer_link_preserved(self):
        for method_id in ('F', 'B1', 'B2', 'B3', 'B4', 'B5'):
            config = MethodConfig(method_id, inner_rate=.01)
            meta = self.api.initialize_meta(config, self.key)
            a, b = (self.api.construct_task(config, meta, True) for _ in range(2))
            self.assertNotEqual(a['V'].data_ptr(), b['V'].data_ptr())
            self.assertTrue(torch.equal(a['V'], b['V']))
            loss = a['V'].square().sum()
            target = meta.get('U', meta.get('V'))
            gradient, = torch.autograd.grad(loss, target)
            self.assertGreater(float(gradient.norm()), 0.)

    def test_same_seed_dtype_and_initial_c(self):
        config = MethodConfig('F', inner_rate=.01)
        first, second = (self.api.initialize_meta(config, self.key) for _ in range(2))
        self.assertTrue(torch.equal(first['U'], second['U']))
        self.assertEqual(first['U'].dtype, torch.float64)
        self.assertAlmostEqual(float(torch.nn.functional.softplus(first['gamma']).detach()), 1., places=15)

    def test_query_truth_or_extra_state_rejected(self):
        config = MethodConfig('F', inner_rate=.01)
        state = self.api.construct_task(config, self.api.initialize_meta(config, self.key), True)
        with self.assertRaises((ValueError, TypeError)):
            self.api.predict_neural(state, {'X': np.zeros((3, 8)), 'truth': [1.]})
        with self.assertRaises((ValueError, TypeError)):
            self.api.predict_neural(dict(state, hidden_teacher=torch.ones(1)), self.inputs)

    def test_initializer_shape_dtype_or_extra_fields_rejected(self):
        config = MethodConfig('F', inner_rate=.01)
        meta = self.api.initialize_meta(config, self.key)
        for forged in [dict(meta, U=meta['U'][:2]), dict(meta, U=meta['U'].to(torch.float32)), dict(meta, teacher=torch.ones(1, dtype=torch.float64)), dict(meta, gamma=torch.ones(2, dtype=torch.float64))]:
            with self.subTest(fields=tuple(forged)), self.assertRaises((TypeError, ValueError)):
                self.api.construct_task(config, forged, True)

    def test_unrepresentable_positive_c_is_numerical_failure(self):
        config = MethodConfig('F', inner_rate=.01)
        meta = self.api.initialize_meta(config, self.key)
        meta['gamma'] = torch.tensor(-1000., dtype=torch.float64, requires_grad=True)
        with self.assertRaises(FloatingPointError):
            self.api.construct_task(config, meta, True)
