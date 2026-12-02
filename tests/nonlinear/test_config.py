"""Admission tests catch silently changed populations, budgets and evidence roles."""
import importlib
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]


class ConfigTests(unittest.TestCase):
    def setUp(self):
        try:
            self.api = importlib.import_module('prepared_learning.nonlinear.config')
        except ModuleNotFoundError:
            self.fail('nonlinear configuration admission is not implemented')

    def test_primary_exact_contract(self):
        config = self.api.load_config(ROOT/'configs/nonlinear_v1/explore.json')
        self.assertEqual((config.d, config.width, config.support_size, config.steps, config.inner_scalar_count), (8, 32, 16, 5, 320))
        self.assertEqual(config.unique_source_labels, 118784)
        self.assertEqual(set(config.methods), {'F', 'B0', 'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B9'})
        self.assertEqual((config.contrasts, config.margin, config.alpha), (10, .02, .05))
        self.assertEqual((config.logical_meta_batch, config.execution_microbatch), (16, 1))

    def test_smoke_exact_shape_and_roles(self):
        config = self.api.load_config(ROOT/'configs/nonlinear_v1/smoke.json')
        self.assertEqual(config.phase, self.api.Phase.SMOKE)
        self.assertEqual((config.d, config.width, config.support_size), (8, 32, 16))
        self.assertEqual((config.train_tasks, config.validation_tasks, config.target_tasks), (16, 8, 8))
        self.assertEqual((config.train_queries, config.validation_queries, config.target_queries), (64, 128, 256))
        self.assertEqual((config.logical_meta_batch, config.max_outer_updates), (2, 20))

    def test_nonfinite_or_unknown_field_rejected(self):
        raw = self.api.load_config(ROOT/'configs/nonlinear_v1/explore.json').as_dict()
        for field, value in [('d', True), ('width', 8), ('noise_sd', float('nan')), ('alpha', .1), ('hidden_teacher', {})]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.api.validate_config(dict(raw, **{field: value}), self.api.Phase.EXPLORE)
        with self.assertRaises(ValueError):
            self.api.MethodConfig('F', inner_rate=float('inf'))

    def test_missing_method_or_wrong_C_rejected(self):
        raw = self.api.load_config(ROOT/'configs/nonlinear_v1/explore.json').as_dict()
        for changes in [{'methods': raw['methods'][:-1]}, {'methods': raw['methods']+['F']}, {'contrasts': 9}]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.api.validate_config(dict(raw, **changes), self.api.Phase.EXPLORE)

    def test_wrong_phase_artifact_rejected(self):
        raw = self.api.load_config(ROOT/'configs/nonlinear_v1/smoke.json').as_dict()
        with self.assertRaises(ValueError):
            self.api.validate_config(raw, self.api.Phase.CONFIRM)
        template = self.api.load_config(ROOT/'configs/nonlinear_v1/confirm.template.json')
        self.assertEqual(template.phase, self.api.Phase.CONFIRM_TEMPLATE)
        self.assertIsNone(template.preparations)
        self.assertIsNone(template.target_tasks)

    def test_zero_mode_has_no_active_penalty_or_rate(self):
        self.api.MethodConfig('B7', predictor_mode='zero')
        for changes in [{'penalty': .01}, {'inner_rate': .01}]:
            with self.assertRaises(ValueError):
                self.api.MethodConfig('B7', predictor_mode='zero', **changes)
        with self.assertRaises(ValueError):
            self.api.MethodConfig('F', predictor_mode='zero')

    def test_no_nonfinite_json_or_mutable_config(self):
        config = self.api.load_config(ROOT/'configs/nonlinear_v1/explore.json')
        encoded = json.dumps(config.as_dict(), allow_nan=False)
        self.assertEqual(json.loads(encoded)['dtype'], 'float64')
        with self.assertRaises((AttributeError, TypeError)):
            config.steps = 1
