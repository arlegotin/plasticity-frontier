"""Mechanistic controls do not replace independently optimized competitors."""
import importlib.util
import unittest
if importlib.util.find_spec('torch') is None:
    raise unittest.SkipTest('optional nonlinear dependency torch is absent')

from dataclasses import replace
import importlib
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import torch

from checks.nonlinear_reference import numerical_jacobian, numpy_forward
from prepared_learning.nonlinear.baselines import get_method
from prepared_learning.nonlinear.config import MethodConfig, Phase, RANDOM_RATES, StudyConfig
from prepared_learning.nonlinear.data import QueryInputs, RngKey, exploratory_case, source_bank
from prepared_learning.nonlinear.models import construct_task
from prepared_learning.nonlinear.store import read_json


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.api = importlib.import_module('prepared_learning.nonlinear.diagnostics')
        self.config = StudyConfig(phase=Phase.FIXTURE, d=8, width=32, support_size=16, train_tasks=4, validation_tasks=2, train_queries=64, validation_queries=128, target_queries=19, logical_meta_batch=2)
        self.key = RngKey('diagnostics2026110304', Phase.DIAGNOSTICS)
        self.bank = source_bank(self.config, self.key)
        self.case = exploratory_case(self.config, self.key, Phase.DIAGNOSTICS)
        self.method = MethodConfig('F', inner_rate=.03, outer_rate=.0003)
        self.meta = get_method('F').initialize(self.method, self.key)

    def test_fixed_first32_tasks_steps012510(self):
        self.assertEqual(self.api.DIAGNOSTIC_TASK_IDS, tuple(range(32)))
        source = self.api.source_diagnostic_inputs(self.bank)
        result = self.api.diagnose_task(self.meta, self.method, self.case.support, self.case.query_inputs, source)
        self.assertEqual(set(result['full']['predictions']), {'0', '1', '2', '5', '10'})
        self.assertEqual(set(result['frozen_tangent']['predictions']), {'0', '1', '2', '5', '10'})
        self.assertEqual(result['counts']['inner_scalars'], 320)
        self.assertEqual(len(result['full']['kernels']['0']), 16)
        self.assertLess(result['first_step_max_absolute_error'], 1e-11)
        self.assertFalse(result['causal_claim_original_U_necessary'])
        self.assertIn('B6', result['independently_prepared_comparisons_required'])
        self.assertIn('B7', result['independently_prepared_comparisons_required'])

    def test_source_first256_distinct_canonical_only(self):
        source = self.api.source_diagnostic_inputs(self.bank)
        expected = np.concatenate([np.concatenate((episode.support.X, episode.query_inputs.X)) for episode in self.bank.train])[:256]
        np.testing.assert_array_equal(source.X, expected)
        self.assertEqual(source.role, 'train')
        with self.assertRaises((ValueError, TypeError)):
            self.api.source_diagnostic_inputs(self.case)

    def test_frozen_tangent_linearized_equivalence(self):
        state = construct_task(self.method, self.meta, False)
        arrays = {name: value.detach().numpy() for name, value in state.items()}
        Js, Jq = numerical_jacobian(arrays, self.case.support.X), numerical_jacobian(arrays, self.case.query_inputs.X)
        delta = np.zeros(320)
        expected = {}
        for step in range(11):
            expected[step] = Jq@delta
            delta -= .03*Js.T@(Js@delta-self.case.support.y)/16
        result = self.api.frozen_tangent_trajectory(state, self.case.support, self.case.query_inputs, (0, 1, 2, 5, 10), .03)
        for step, prediction in result.predictions.items():
            np.testing.assert_allclose(prediction.numpy(), expected[step], rtol=1e-9, atol=1e-11)

    def test_frozen_original_U_41_sameK0(self):
        trajectory = self.api.frozen_original_rows(self.meta, self.method, self.case.support, self.case.query_inputs)
        for state in trajectory.states.values():
            torch.testing.assert_close(state['V'][:-1], self.meta['U'], rtol=0, atol=0)
        self.assertGreater(float(trajectory.states[5]['a'][:-1].norm()), 1e-5)
        full = construct_task(self.method, self.meta, False)
        full_K = self.api.neural_kernel(full, self.case.query_inputs)
        frozen_K = self.api.neural_kernel(trajectory.states[0], self.case.query_inputs, frozen_original_rows=31)
        torch.testing.assert_close(full_K, frozen_K, rtol=1e-9, atol=1e-11)
        self.assertEqual(self.api.FROZEN_ORIGINAL_U_INNER_COUNT, 41)

    def test_same_asset_floor_K_P_E0(self):
        full = construct_task(self.method, self.meta, False)
        floor = construct_task(replace(self.method, method_id='B3'), self.meta, False)
        self.assertEqual(sum(value.numel() for value in floor.values()), 320)
        self.assertAlmostEqual(sum(float(value.detach().square().sum()) for value in full.values()), sum(float(value.detach().square().sum()) for value in floor.values()))
        torch.testing.assert_close(self.api.neural_kernel(full, self.case.query_inputs), self.api.neural_kernel(floor, self.case.query_inputs), rtol=1e-9, atol=1e-11)

    def test_same_asset_ridge_source_only_lambda(self):
        selected = self.api.select_same_asset_ridge(self.meta, self.bank.validation, (.001, .01, .1))
        self.assertIn(selected['penalty'], (.001, .01, .1))
        self.assertEqual(selected['selection_role'], 'noisy_source_validation')
        with self.assertRaises((ValueError, TypeError)):
            self.api.select_same_asset_ridge(self.meta, [self.case], (.01,))

    def test_UNPREPARED_F_grid_and_reset(self):
        cohorts = []
        small = replace(self.config, d=3, width=6, support_size=4, train_tasks=2, validation_tasks=2, train_queries=7, validation_queries=9, target_queries=7)
        for cohort in range(4):
            key = RngKey('HPO2026110301', Phase.HPO, replicate=cohort)
            cohorts.append({'bank': source_bank(small, key), 'key': key, 'config': small})
        with tempfile.TemporaryDirectory() as directory:
            ref = self.api.select_diagnostic_rates(cohorts, Path(directory))
            result = read_json(Path(directory)/ref.path)
        self.assertEqual(len(result['candidates']), 4*len(RANDOM_RATES))
        for cohort in range(4):
            rows = [row for row in result['candidates'] if row['preparation'] == cohort]
            self.assertEqual(len({row['initializer_hash'] for row in rows}), 1)
        self.assertIn(result['unprepared_F_rate'], RANDOM_RATES)
        self.assertFalse(result['meta_trained'])

    def test_native_matched_trace_rates_source_only(self):
        source = self.api.source_diagnostic_inputs(self.bank)
        state = construct_task(self.method, self.meta, False)
        floor = construct_task(replace(self.method, method_id='B3'), self.meta, False)
        matched = self.api.effective_rate_match(state, floor, source, .03)
        self.assertAlmostEqual(matched['matched_rate'], .03, places=13)
        with self.assertRaises(ValueError):
            self.api.effective_rate_match(state, floor, self.case.query_inputs, .03)
        zero = {name: torch.zeros_like(value, requires_grad=True) for name, value in state.items()}
        undefined = self.api.effective_rate_match(state, zero, source, .03)
        self.assertEqual(undefined['status'], 'undefined')
        self.assertIsNone(undefined['matched_rate'])

    def test_matched_rate_overflow_is_undefined_not_nonfinite_json(self):
        source = self.api.source_diagnostic_inputs(self.bank, 1)
        state = construct_task(self.method, self.meta, False)
        with patch.object(self.api, 'neural_kernel', side_effect=[torch.tensor([[1e308]], dtype=torch.float64), torch.tensor([[1e-308]], dtype=torch.float64)]):
            result = self.api.effective_rate_match(state, state, source, .03)
        self.assertEqual(result['status'], 'undefined')
        self.assertIsNone(result['matched_rate'])

    def test_MAML_f0_and_MetaSGD_kernel(self):
        method = MethodConfig('B4', inner_rate=.03)
        meta = get_method('B4').initialize(method, self.key)
        state = construct_task(method, meta, False)
        arrays = {name: value.detach().numpy() for name, value in state.items()}
        Js, Jq = numerical_jacobian(arrays, self.case.support.X), numerical_jacobian(arrays, self.case.query_inputs.X)
        fS, fQ = numpy_forward(arrays, self.case.support.X), numpy_forward(arrays, self.case.query_inputs.X)
        result = self.api.frozen_tangent_trajectory(state, self.case.support, self.case.query_inputs, (0, 1), .03)
        self.assertGreater(np.linalg.norm(result.predictions[0].numpy()), .01)
        np.testing.assert_allclose(result.predictions[1].numpy(), fQ-.03*Jq@Js.T@(fS-self.case.support.y)/16, rtol=1e-9, atol=1e-11)
        alpha = torch.linspace(-.02, .03, 320, dtype=torch.float64)
        signed = self.api.frozen_tangent_trajectory(state, self.case.support, self.case.query_inputs, (0, 1), None, alpha=alpha)
        np.testing.assert_allclose(signed.predictions[1].numpy(), fQ-(Jq*alpha.numpy())@Js.T@(fS-self.case.support.y)/16, rtol=1e-9, atol=1e-11)

    def test_even_population_floor_no_signal(self):
        result = self.api.even_target_fixture()
        self.assertLess(result['population_intercept_absolute'], 1e-12)
        self.assertLess(result['population_direction_absolute'], 1e-12)
        self.assertGreater(result['finite_sample_z_norm'], 1e-4)
        self.assertFalse(result['finite_sample_forced_zero'])

    def test_mechanism_artifact_all_methods_and_adversarial_independent_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            ref = self.api.mechanism_report(Path(directory))
            result = read_json(Path(directory)/ref.path)
        self.assertEqual(result['status'], 'completed')
        from prepared_learning.nonlinear.config import TRAINED_IDS
        self.assertEqual(set(result['outer_gradient_checks']['methods']), set(TRAINED_IDS))
        for method in result['outer_gradient_checks']['methods'].values():
            for block in method['blocks'].values():
                self.assertEqual(len(block['central_differences']), 3)
                self.assertTrue(all(row['relative_error'] < 1e-5 for row in block['central_differences']))
        self.assertEqual(result['adversarial']['status'], 'pass')
        self.assertIn('saturated', result['adversarial']['fixtures'])
        self.assertIn('n1', result['adversarial']['fixtures'])

    def test_explicit_native_Z_and_floor_rates_and_control_outputs(self):
        source = self.api.source_diagnostic_inputs(self.bank)
        z_method = MethodConfig('B1', inner_rate=.01)
        z_meta = get_method('B1').initialize(z_method, self.key)
        unprepared = get_method('F').initialize(self.method, self.key.child('unprepared'))
        result = self.api.diagnose_task(self.meta, self.method, self.case.support, self.case.query_inputs, source, ridge_penalty=.01, Z_meta=z_meta, Z_rate=.01, floor_native_rate=.02, unprepared_meta=unprepared, unprepared_rate=.01)
        self.assertEqual(result['effective_rates']['Z']['native_rate'], .01)
        self.assertEqual(result['effective_rates']['same_asset_linear_floor']['native_rate'], .02)
        self.assertIn('same_asset_linear_floor_native_tuned_rate', result['controls'])
        self.assertIn('Z_native_rate', result['controls'])
        self.assertIn('UNPREPARED_F_native_rate', result['controls'])
