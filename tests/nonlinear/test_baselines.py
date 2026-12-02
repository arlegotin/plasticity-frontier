"""Kernel baselines are checked against independent recurrences and solves."""
import importlib.util
import unittest
if importlib.util.find_spec('torch') is None:
    raise unittest.SkipTest('optional nonlinear dependency torch is absent')

import importlib
import json
import numpy as np
import torch

from prepared_learning.nonlinear.config import METHOD_IDS, MethodConfig, Phase, StudyConfig
from prepared_learning.nonlinear.data import QueryInputs, RngKey, exploratory_case, score_prediction, source_bank


class BaselineTests(unittest.TestCase):
    def setUp(self):
        try:
            self.api = importlib.import_module('prepared_learning.nonlinear.baselines')
        except ModuleNotFoundError:
            self.fail('complete independent nonlinear method registry is not implemented')
        self.key = RngKey('mechanism2026110302', Phase.MECHANISM)
        self.config = StudyConfig(phase=Phase.FIXTURE, d=3, width=6, support_size=4, train_tasks=3, validation_tasks=2, train_queries=7, validation_queries=9, target_queries=7, logical_meta_batch=3)
        self.bank = source_bank(self.config, self.key)
        self.support = self.bank.train[0].support
        self.query = self.bank.train[0].query_inputs

    def method_config(self, method_id, **changes):
        fields = {'inner_rate': .01} if method_id not in ('B0', 'B7', 'B9') else {'penalty': .01} if method_id in ('B7', 'B9') else {}
        fields.update(changes)
        return MethodConfig(method_id, input_dimension=3, width=6, **fields)

    def test_registry_exact_eleven(self):
        self.assertEqual(set(self.api.METHODS), set(METHOD_IDS))
        for method_id in METHOD_IDS:
            method = self.api.get_method(method_id)
            config = self.method_config(method_id)
            meta = method.initialize(config, self.key)
            state = method.fit_task(meta, self.support, config, False)
            prediction = method.predict(state, self.query)
            self.assertEqual(prediction.shape, (7,))
            self.assertTrue(torch.isfinite(prediction).all())
        with self.assertRaises(ValueError):
            self.api.get_method('B10')

    def test_B6_exact_fixed_kernel_five_steps(self):
        method, config = self.api.get_method('B6'), self.method_config('B6')
        meta = method.initialize(config, self.key)
        U = meta['U'].detach().numpy()
        c = float(torch.nn.functional.softplus(meta['gamma']).detach())
        qs = np.column_stack((self.support.X, np.ones(4)))
        qq = np.column_stack((self.query.X, np.ones(7)))
        ps = np.column_stack((np.tanh(qs@U.T), c*qs))
        pq = np.column_stack((np.tanh(qq@U.T), c*qq))
        fs, fq = np.zeros(4), np.zeros(7)
        for _ in range(5):
            residual = fs-self.support.y
            fq = fq-.01*(pq@ps.T)@residual/4
            fs = fs-.01*(ps@ps.T)@residual/4
        state = method.fit_task(meta, self.support, config, True)
        np.testing.assert_allclose(method.predict(state, self.query).detach().numpy(), fq, rtol=1e-10, atol=1e-12)
        self.assertEqual(method.counts(meta, state).inner_scalars, 9)

    def test_B7_primal_dual_nlambda_numpy(self):
        generator = np.random.default_rng(42)
        features, labels = generator.normal(size=(4, 7)), generator.normal(size=4)
        result, diagnostics = self.api.ridge_fit(torch.tensor(features), torch.tensor(labels), .2)
        primal = np.linalg.solve(features.T@features+4*.2*np.eye(7), features.T@labels)
        dual = features.T@np.linalg.solve(features@features.T+4*.2*np.eye(4), labels)
        np.testing.assert_allclose(result.detach().numpy(), primal, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(result.detach().numpy(), dual, rtol=1e-10, atol=1e-12)
        self.assertLess(diagnostics['relative_residual'], 1e-12)
        self.assertEqual(diagnostics['jitter'], 0.)
        self.assertGreaterEqual(diagnostics['condition_number'], 1.)

    def test_B9_manual_rbf_and_solve(self):
        method, config = self.api.get_method('B9'), self.method_config('B9')
        meta = method.initialize(config, self.key)
        H = meta['H'].detach().numpy()
        np.testing.assert_allclose(H, np.eye(3)/np.sqrt(3), rtol=1e-15)
        Kss = np.exp(-.5*np.sum(((self.support.X[:, None]-self.support.X[None, :])@H)**2, axis=-1))
        Kqs = np.exp(-.5*np.sum(((self.query.X[:, None]-self.support.X[None, :])@H)**2, axis=-1))
        expected = Kqs@np.linalg.solve(Kss+4*.01*np.eye(4), self.support.y)
        state = method.fit_task(meta, self.support, config, True)
        np.testing.assert_allclose(method.predict(state, self.query).detach().numpy(), expected, rtol=1e-10, atol=1e-12)
        self.assertEqual(method.counts(meta, state).inner_scalars, 4)

    def test_zero_endpoint_no_inf_or_checkpoint(self):
        for method_id in ('B7', 'B9'):
            config = self.method_config(method_id, predictor_mode='zero', penalty=None)
            method = self.api.get_method(method_id)
            meta = method.initialize(config, self.key)
            state = method.fit_task(meta, self.support, config, False)
            self.assertEqual(state, {})
            self.assertTrue(torch.equal(method.predict(state, self.query), torch.zeros(7, dtype=torch.float64)))
            self.assertEqual(method.counts(meta, state).inner_scalars, 0)
            self.assertNotIn('Infinity', json.dumps(config.as_dict(), allow_nan=False))

    def test_no_silent_jitter(self):
        with self.assertRaises(ValueError):
            self.api.ridge_fit(torch.ones((4, 7), dtype=torch.float64), torch.ones(4, dtype=torch.float64), 0.)
        with self.assertRaises(FloatingPointError):
            self.api.checked_spd_solve(torch.tensor([[1., 2.], [2., 1.]], dtype=torch.float64), torch.ones(2, dtype=torch.float64))

    def test_duplicate_rankdeficient_limits(self):
        features = np.array([[1., 2., 0.], [1., 2., 0.], [2., 4., 0.]])
        labels = np.array([1., -1., 2.])
        solution, diagnostics = self.api.svd_endpoint(features, labels, {'relative_cutoff': None, 'absolute_cutoff': 0.})
        expected = np.linalg.lstsq(features, labels, rcond=None)[0]
        np.testing.assert_allclose(solution, expected, rtol=1e-10, atol=1e-12)
        self.assertEqual(diagnostics['rank'], 1)
        small, _ = self.api.ridge_fit(torch.tensor(features), torch.tensor(labels), 1e-7)
        large, _ = self.api.ridge_fit(torch.tensor(features), torch.tensor(labels), 1e8)
        np.testing.assert_allclose(small.detach().numpy(), expected, rtol=1e-6, atol=1e-9)
        self.assertLess(float(large.detach().norm()), 1e-7)

    def test_B0_sampled_paired_risk(self):
        method, config = self.api.get_method('B0'), self.method_config('B0')
        case = exploratory_case(self.config, self.key, Phase.MECHANISM)
        state = method.fit_task({}, case.support, config, False)
        prediction = method.predict(state, case.query_inputs).numpy()
        self.assertTrue(np.array_equal(prediction, np.zeros(7)))
        sampled_risk = score_prediction(prediction, case)
        self.assertNotEqual(sampled_risk, 1.)
        self.assertGreater(sampled_risk, 0.)

    def test_task_feature_copies_cannot_mutate_preparation(self):
        for method_id in ('B6', 'B7', 'B9'):
            method, config = self.api.get_method(method_id), self.method_config(method_id)
            meta = method.initialize(config, self.key)
            state = method.fit_task(meta, self.support, config, False)
            name = 'H' if method_id == 'B9' else 'U'
            before = meta[name].detach().clone()
            with torch.no_grad():
                state[name].add_(1.)
            self.assertTrue(torch.equal(meta[name], before), method_id)
