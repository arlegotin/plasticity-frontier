"""Independent NumPy derivatives and finite-step algebra, never circular helpers."""
import importlib.util
import unittest
if importlib.util.find_spec('torch') is None:
    raise unittest.SkipTest('optional nonlinear dependency torch is absent')

import importlib
import numpy as np
import torch

from prepared_learning.nonlinear.config import MethodConfig, Phase
from prepared_learning.nonlinear.data import QueryInputs, RngKey


class MechanismTests(unittest.TestCase):
    def setUp(self):
        try:
            self.api = importlib.import_module('prepared_learning.nonlinear.models')
            self.ref = importlib.import_module('checks.nonlinear_reference')
        except ModuleNotFoundError:
            self.fail('independent nonlinear mechanism reference is not implemented')
        self.key = RngKey('mechanism2026110302', Phase.MECHANISM)
        generator = np.random.default_rng(713)
        self.X = generator.normal(size=(4, 3))
        self.y = np.array([1., -.3, .7, .4])
        self.Xq = generator.normal(size=(7, 3))
        self.config = MethodConfig('F', input_dimension=3, width=6, inner_rate=.01)
        self.meta = self.api.initialize_meta(self.config, self.key)
        self.state = self.api.construct_task(self.config, self.meta, True)

    def numpy_state(self, state=None):
        return {key: value.detach().numpy().copy() for key, value in (self.state if state is None else state).items()}

    def test_F_kernel_numerical_jacobian(self):
        for d, width in ((3, 6), (8, 32)):
            config = MethodConfig('F', input_dimension=d, width=width, inner_rate=.01)
            state = self.numpy_state(self.api.construct_task(config, self.api.initialize_meta(config, self.key), True))
            Xq = np.random.default_rng(813).normal(size=(7, d))
            jacobian = self.ref.numerical_jacobian(state, Xq)
            q = np.column_stack((Xq, np.ones(7)))
            phi = np.tanh(q@state['V'][:-1].T)
            kernel = phi@phi.T+state['a'][-1]**2*(q@q.T)
            np.testing.assert_allclose(jacobian@jacobian.T, kernel, rtol=1e-9, atol=1e-11)

    def test_nonzero_z_gradient_blocks(self):
        query = QueryInputs(self.X, 'train', self.key)
        loss = ((self.api.predict_neural(self.state, query)-torch.tensor(self.y))**2).mean()/2
        grads = torch.autograd.grad(loss, tuple(self.state.values()))
        actual = dict(zip(self.state, grads))
        manual = self.ref.manual_support_gradient(self.numpy_state(), self.X, self.y)
        for name in actual:
            np.testing.assert_allclose(actual[name].detach().numpy(), manual[name], rtol=1e-9, atol=1e-11)
        self.assertTrue(torch.equal(actual['V'][:-1], torch.zeros_like(actual['V'][:-1])))
        self.assertGreater(float(actual['V'][-1].norm()), 0.)
        self.assertGreater(float(actual['a'][:-1].norm()), 0.)
        self.assertEqual(float(actual['a'][-1]), 0.)
        self.assertGreater(np.linalg.norm(np.column_stack((self.X, np.ones(4))).T@self.y), 0.)

    def test_finite_first_step_and_identity_reduction(self):
        state = self.numpy_state()
        qs = np.column_stack((self.X, np.ones(4)))
        qq = np.column_stack((self.Xq, np.ones(7)))
        z = qs.T@self.y/4
        c = state['a'][-1]
        for eta in (.001, .03, .4):
            updated = self.ref.numpy_step(state, self.X, self.y, eta)
            formula = eta*np.tanh(qq@state['V'][:-1].T)@np.tanh(qs@state['V'][:-1].T).T@self.y/4+c*np.tanh(eta*c*(qq@z))
            np.testing.assert_allclose(self.ref.numpy_forward(updated, self.Xq), formula, rtol=1e-9, atol=1e-11)
            linear = self.ref.numpy_step(state, self.X, self.y, eta, activation='identity')
            expected = eta*qq@(state['V'][:-1].T@state['V'][:-1]+c*c*np.eye(4))@z
            np.testing.assert_allclose(self.ref.numpy_forward(linear, self.Xq, activation='identity'), expected, rtol=1e-9, atol=1e-11)

    def test_cubic_global_bound_and_halving_ratio(self):
        c, t = 1.3, .7
        errors = []
        for eta in (.04, .02, .01):
            error = c*(np.tanh(eta*c*t)-eta*c*t)
            bound = eta**3*c**4*abs(t)**3/3
            self.assertGreater(abs(error), 1e-9)
            self.assertLessEqual(abs(error), bound)
            self.assertAlmostEqual(error/(-eta**3*c**4*t**3/3), 1., delta=.001)
            errors.append(abs(error))
        self.assertAlmostEqual(errors[0]/errors[1], 8., delta=.01)
        for eta in (1e-4, .2, 2., 10.):
            error = c*(np.tanh(eta*c*t)-eta*c*t)
            self.assertLessEqual(abs(error), abs(eta)**3*c**4*abs(t)**3/3)

    def test_linear_floor_same_kernel_count_norm_distinct_finite_output(self):
        state = self.numpy_state()
        floor = {'V': state['V'][:-1], 'a': state['a'][:-1], 'w': state['V'][-1], 'b': state['a'][-1]}
        jac = self.ref.numerical_jacobian(state, self.Xq)
        other = self.ref.numerical_jacobian(floor, self.Xq)
        np.testing.assert_allclose(jac@jac.T, other@other.T, rtol=1e-9, atol=1e-11)
        self.assertEqual(sum(np.size(value) for value in state.values()), sum(np.size(value) for value in floor.values()))
        self.assertAlmostEqual(sum(np.sum(value*value) for value in state.values()), sum(np.sum(value*value) for value in floor.values()))
        nonlinear = self.ref.numpy_forward(self.ref.numpy_step(state, self.X, self.y, .4), self.Xq)
        linear = self.ref.numpy_forward(self.ref.numpy_step(floor, self.X, self.y, .4), self.Xq)
        self.assertGreater(float(np.max(np.abs(nonlinear-linear))), 1e-5)

    def test_dead_allzero_relu_controls(self):
        zero = {'V': np.zeros((6, 4)), 'a': np.zeros(6)}
        for activation in ('tanh', 'identity', 'relu'):
            gradient = self.ref.manual_support_gradient(zero, self.X, self.y, activation=activation)
            self.assertTrue(all(np.count_nonzero(value) == 0 for value in gradient.values()))
        dead = self.numpy_state()
        dead['a'][-1] = 0.
        gradient = self.ref.manual_support_gradient(dead, self.X, self.y)
        self.assertEqual(float(gradient['a'][-1]), 0.)
        self.assertEqual(np.count_nonzero(gradient['V'][-1]), 0)

    def test_general_smooth_update_has_taylor_remainder(self):
        state = {'V': np.array([[.2, -.1, .3, .1], [-.4, .2, .1, .2]]), 'a': np.array([.4, -.2])}
        jac_s = self.ref.numerical_jacobian(state, self.X)
        jac_q = self.ref.numerical_jacobian(state, self.Xq)
        residual = self.ref.numpy_forward(state, self.X)-self.y
        errors = []
        for eta in (.004, .002, .001):
            updated = self.ref.numpy_step(state, self.X, self.y, eta)
            delta = self.ref.numpy_forward(updated, self.Xq)-self.ref.numpy_forward(state, self.Xq)
            tangent = -eta*jac_q@jac_s.T@residual/4
            errors.append(np.linalg.norm(delta-tangent))
        self.assertGreater(errors[-1], 1e-10)
        self.assertAlmostEqual(errors[0]/errors[1], 4., delta=.1)
