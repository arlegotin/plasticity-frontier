"""Inner-loop tests catch sequential updates, batch scaling and task carryover."""
import importlib.util
import unittest
if importlib.util.find_spec('torch') is None:
    raise unittest.SkipTest('optional nonlinear dependency torch is absent')

import gc
import importlib
import weakref
import tracemalloc
import numpy as np
import torch

from checks.nonlinear_reference import manual_support_gradient, numpy_forward, numpy_step
from prepared_learning.nonlinear.config import MethodConfig, Phase, StudyConfig
from prepared_learning.nonlinear.data import ObservedSupport, QueryInputs, RngKey, source_bank
from prepared_learning.nonlinear.models import construct_task, initialize_meta, predict_neural


class AdaptationTests(unittest.TestCase):
    def setUp(self):
        try:
            self.api = importlib.import_module('prepared_learning.nonlinear.adaptation')
        except ModuleNotFoundError:
            self.fail('functional five-step adaptation is not implemented')
        self.key = RngKey('mechanism2026110302', Phase.MECHANISM)
        config = StudyConfig(phase=Phase.FIXTURE, d=3, width=6, support_size=4, train_tasks=3, validation_tasks=2, train_queries=7, validation_queries=9, target_queries=7, logical_meta_batch=3)
        self.bank = source_bank(config, self.key)
        self.support = self.bank.train[0].support
        self.query = self.bank.train[0].query_inputs

    def method(self, method_id, rate=.03, **changes):
        return MethodConfig(method_id, input_dimension=3, width=6, inner_rate=rate, **changes)

    @staticmethod
    def numpy_state(state):
        return {name: value.detach().numpy().copy() for name, value in state.items()}

    def test_simultaneous_not_sequential(self):
        method = self.method('F', .2)
        meta = initialize_meta(method, self.key)
        old = self.numpy_state(construct_task(method, meta, True))
        actual = self.api.adapt_neural(method, meta, self.support, 1, training=True)
        expected = numpy_step(old, self.support.X, self.support.y, .2)
        for name in expected:
            np.testing.assert_allclose(actual[name].detach().numpy(), expected[name], rtol=1e-10, atol=1e-12)
        sequential = dict(old)
        gradient = manual_support_gradient(old, self.support.X, self.support.y)
        sequential['V'] = old['V']-.2*gradient['V']
        sequential['a'] = old['a']-.2*manual_support_gradient(sequential, self.support.X, self.support.y)['a']
        self.assertGreater(np.max(np.abs(numpy_forward(sequential, self.query.X)-predict_neural(actual, self.query).detach().numpy())), 1e-4)

    def test_exact_F_first_step(self):
        method = self.method('F')
        meta = initialize_meta(method, self.key)
        state = self.numpy_state(construct_task(method, meta, True))
        qs = np.column_stack((self.support.X, np.ones(4)))
        qq = np.column_stack((self.query.X, np.ones(7)))
        c = state['a'][-1]
        expected = .03*np.tanh(qq@state['V'][:-1].T)@np.tanh(qs@state['V'][:-1].T).T@self.support.y/4+c*np.tanh(.03*c*(qq@(qs.T@self.support.y/4)))
        actual = self.api.adapt_neural(method, meta, self.support, 1, True)
        np.testing.assert_allclose(predict_neural(actual, self.query).detach().numpy(), expected, rtol=1e-9, atol=1e-11)
        two = self.api.adapt_neural(method, meta, self.support, 2, True)
        self.assertGreater(float((two['V'][:-1]-meta['U']).detach().norm()), 1e-8)

    def test_serial_batched_inner_gradients(self):
        for method_id in ('F', 'B1', 'B2', 'B3', 'B4', 'B5', 'B8'):
            method = self.method(method_id)
            meta = initialize_meta(method, self.key)
            serial = self.api.adapt_serial(method, meta, self.bank.train, 5, True)
            batched = self.api.adapt_batched(method, meta, self.bank.train, 5, True)
            for a, b in zip(serial, batched):
                for name in a:
                    torch.testing.assert_close(a[name], b[name], rtol=1e-10, atol=1e-12)
            if method_id != 'B8':
                left = sum(value.square().sum() for state in serial for value in state.values())/3
                right = sum(value.square().sum() for state in batched for value in state.values())/3
                a = torch.autograd.grad(left, tuple(meta.values()))
                b = torch.autograd.grad(right, tuple(meta.values()))
                for u, v in zip(a, b):
                    torch.testing.assert_close(u, v, rtol=1e-9, atol=1e-11)

    def test_signed_alpha_five_steps(self):
        method = self.method('B5')
        meta = initialize_meta(method, self.key)
        alpha = torch.linspace(-.02, .03, 30, dtype=torch.float64, requires_grad=True)
        meta['alpha'] = alpha
        expected = self.numpy_state(construct_task(method, meta, True))
        for _ in range(5):
            gradient = manual_support_gradient(expected, self.support.X, self.support.y)
            expected = {'V': expected['V']-alpha.detach().numpy()[:24].reshape(6, 4)*gradient['V'], 'a': expected['a']-alpha.detach().numpy()[24:]*gradient['a']}
        actual = self.api.adapt_neural(method, meta, self.support, 5, True)
        for name in expected:
            np.testing.assert_allclose(actual[name].detach().numpy(), expected[name], rtol=1e-10, atol=1e-12)
        self.assertLess(float(meta['alpha'].detach().min()), 0)

    def test_random_adam_fresh_moments(self):
        method = self.method('B8', optimizer_name='adam')
        meta = initialize_meta(method, self.key)
        reference = {name: value.detach().clone().requires_grad_() for name, value in meta.items()}
        optimizer = torch.optim.Adam(list(reference.values()), lr=.03, betas=(.9, .999), eps=1e-8, weight_decay=0)
        query = QueryInputs(self.support.X, 'train', self.key)
        for _ in range(5):
            optimizer.zero_grad()
            loss = (predict_neural(reference, query)-torch.tensor(self.support.y)).square().mean()/2
            loss.backward()
            optimizer.step()
        first = self.api.adapt_neural(method, meta, self.support, 5, False)
        second = self.api.adapt_neural(method, meta, self.support, 5, False)
        for name in reference:
            torch.testing.assert_close(first[name], reference[name], rtol=1e-11, atol=1e-12)
            self.assertTrue(torch.equal(first[name], second[name]))

    def test_task_reset_no_alias(self):
        method = self.method('F')
        meta = initialize_meta(method, self.key)
        before = {name: value.detach().clone() for name, value in meta.items()}
        first = self.api.adapt_neural(method, meta, self.support, 5, False)
        second = self.api.adapt_neural(method, meta, self.bank.train[1].support, 5, False)
        for name in first:
            self.assertNotEqual(first[name].data_ptr(), second[name].data_ptr())
        for name in meta:
            self.assertTrue(torch.equal(meta[name], before[name]))

    def test_evaluation_keeps_inner_gradients_and_releases_graphs(self):
        method = self.method('F')
        meta = initialize_meta(method, self.key)
        references = []
        for _ in range(30):
            state = self.api.adapt_neural(method, meta, self.support, 5, False)
            self.assertTrue(all(value.is_leaf and value.requires_grad for value in state.values()))
            output = predict_neural(state, self.query)
            gradients = torch.autograd.grad(output.sum(), tuple(state.values()))
            self.assertTrue(all(torch.isfinite(value).all() for value in gradients))
            references.append(weakref.ref(state['V']))
            del state, output, gradients
        gc.collect()
        self.assertTrue(all(reference() is None for reference in references))

    def test_small_step_support_descent(self):
        inputs = QueryInputs(self.support.X, 'train', self.key)
        labels = torch.tensor(self.support.y)
        for method_id in ('F', 'B1', 'B2', 'B3', 'B4', 'B5', 'B8'):
            method = self.method(method_id, 1e-5)
            meta = initialize_meta(method, self.key)
            before = (predict_neural(construct_task(method, meta, False), inputs)-labels).square().mean()/2
            after = (predict_neural(self.api.adapt_neural(method, meta, self.support, 1, False), inputs)-labels).square().mean()/2
            self.assertLess(float(after.detach()), float(before.detach()))

    def test_evaluation_memory_growth_after_warmup(self):
        method = self.method('F')
        meta = initialize_meta(method, self.key)
        for _ in range(30):
            self.api.adapt_neural(method, meta, self.support, 5, False)
        gc.collect()
        tracemalloc.start()
        before, _ = tracemalloc.get_traced_memory()
        for _ in range(200):
            state = self.api.adapt_neural(method, meta, self.support, 5, False)
            prediction = predict_neural(state, self.query).detach()
            del state, prediction
        gc.collect()
        after, _ = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        # Python retained allocations; C++ tensor lifetime is separately checked
        # by weak references/leaf graphs, campaign RSS by the runtime calibrator.
        self.assertLess(after-before, 1024**2)

    def test_trajectory_and_adversarial_supports(self):
        method = self.method('F', 1e-4)
        meta = initialize_meta(method, self.key)
        trajectory = self.api.trajectory(method, meta, self.support, (0, 1, 2, 5, 10))
        self.assertTrue(torch.equal(trajectory.predictions[0], torch.zeros(4, dtype=torch.float64)))
        torch.testing.assert_close(trajectory.states[5]['V'], self.api.adapt_neural(method, meta, self.support, 5, False)['V'])
        for X, y in [(np.ones((1, 3)), np.array([2.])), (np.ones((4, 3)), np.zeros(4)), (np.full((4, 3), 1e6), np.array([100., -100., 50., -50.]))]:
            support = ObservedSupport(X, y, 'train', self.key)
            final = self.api.adapt_neural(method, meta, support, 5, False)
            self.assertTrue(all(torch.isfinite(value).all() for value in final.values()))
