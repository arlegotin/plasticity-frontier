"""Source-only calibration decisions and cost arithmetic, without long fits."""
import importlib.util
import unittest
if importlib.util.find_spec('torch') is None:
    raise unittest.SkipTest('optional nonlinear dependency torch is absent')

from dataclasses import replace
import importlib
from pathlib import Path
import tempfile
from unittest.mock import patch

from prepared_learning.nonlinear.config import METHOD_IDS, TRAINED_IDS, OperationalEnvelope, Phase, StudyConfig
from prepared_learning.nonlinear.data import RngKey, source_bank
from prepared_learning.nonlinear.store import read_json


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.api = importlib.import_module('prepared_learning.nonlinear.tuning')
        self.zero = {name: 1.04 for name in TRAINED_IDS}
        self.envelope = OperationalEnvelope(4*1024**3, 5*1024**3, 1)

    def curves(self, update, loss=1.04):
        return {name: [{'update': 0, 'mean_noisy_query_mse': 1.1}, {'update': update, 'mean_noisy_query_mse': loss}] for name in TRAINED_IDS}

    def test_calibration20_all_nine(self):
        with tempfile.TemporaryDirectory() as directory:
            calls = []
            def fit(method, maximum, *args, **kwargs):
                calls.append((method.method_id, maximum))
                return {'method_id': method.method_id, 'status': 'completed', 'validation_trajectory': self.curves(maximum, .9)[method.method_id], 'costs': {'training_wall_ns': maximum*1000000, 'validation_wall_ns': 1000}, 'updates_completed': maximum}
            with patch.object(self.api, '_fit_calibration_stage', side_effect=fit), patch.object(self.api, '_calibration_measurements', return_value={'status': 'valid', 'methods': {}}), patch.object(self.api, 'source_bank', return_value=None), patch.object(self.api, '_zero_validation_risk', return_value=1.04), patch.object(self.api, '_stage_runtime', return_value=({}, self.envelope)):
                artifact = self.api.calibrate_runtime(StudyConfig(), Path(directory))
            payload = read_json(Path(directory)/artifact.path)
            self.assertEqual(calls, [(name, maximum) for maximum in (20, 250) for name in TRAINED_IDS])
            self.assertEqual(payload['decision']['action'], 'launch_hpo')
            self.assertFalse(payload['confirmatory'])

    def test_requested_execution_batch_reaches_calibration(self):
        config = replace(StudyConfig(), execution_microbatch=16)
        observed = []
        def fit(method, maximum, bank, key, study, attempt, envelope, previous=None):
            observed.append(envelope.execution_microbatch)
            return {'method_id': method.method_id, 'status': 'completed', 'validation_trajectory': self.curves(maximum, .9)[method.method_id], 'costs': {'training_wall_ns': 1, 'validation_wall_ns': 1}, 'updates_completed': maximum}
        with tempfile.TemporaryDirectory() as directory, patch.object(self.api, '_fit_calibration_stage', side_effect=fit), patch.object(self.api, '_calibration_measurements', return_value={'status': 'valid', 'methods': {}}), patch.object(self.api, 'source_bank', return_value=None), patch.object(self.api, '_zero_validation_risk', return_value=1.04):
            artifact = self.api.calibrate_runtime(config, Path(directory))
            report = read_json(Path(directory)/artifact.path)
        self.assertEqual(observed, [16]*18)
        self.assertEqual(report['envelope']['execution_microbatch'], 16)
        self.assertIsNone(report['envelope']['disk_bytes'])

    def test_forecast_above_former_default_uses_real_free_space(self):
        measurements = {name: {'outer_update_seconds': .001, 'task_seconds': .0001, 'peak_rss_bytes': 1000000, 'training_row_bytes': 8192} for name in TRAINED_IDS}
        envelope = replace(self.envelope, disk_bytes=None)
        forecast = self.api.forecast_family(measurements, {}, envelope, free_disk_bytes=30*1024**3)
        self.assertEqual(forecast['retained_training_row_bytes'], 7815168000)
        self.assertEqual(forecast['admission'], 'ADMITTED_WITHOUT_WALLTIME_CAP')
        limited = self.api.forecast_family(measurements, {}, envelope, free_disk_bytes=1024**3)
        self.assertEqual(limited['admission'], 'LOCAL_RESOURCE_LIMIT')

    def test_no_learning_uniform250_to2000(self):
        decision = self.api.calibration_decision(self.curves(250), self.zero)
        self.assertEqual(decision['next_updates'], 2000)
        self.assertEqual(decision['methods'], list(TRAINED_IDS))
        curves = self.curves(250)
        curves['B9'][-1]['mean_noisy_query_mse'] = .9
        self.assertEqual(self.api.calibration_decision(curves, self.zero)['action'], 'launch_hpo')

    def test_bounded_nine_choice_bracket(self):
        decision = self.api.calibration_decision(self.curves(2000), self.zero)
        self.assertEqual(decision['code'], 'CALIBRATION_NO_LEARNING')
        self.assertEqual(decision['action'], 'independent_check_then_bracket')
        self.assertEqual(decision['bracket_configs_per_method'], 9)
        self.assertEqual(decision['bracket_updates'], 250)
        final = self.api.calibration_decision(self.curves(2000), self.zero, bracket_complete=True)
        self.assertEqual(final['code'], 'EXPLORATORY_FEASIBILITY_UNRESOLVED')
        self.assertNotEqual(final['code'], 'BENCHMARK_UNINFORMATIVE')

    def test_full_failed_default_executes_all81_bracket_fits(self):
        calls = []
        def fit(method, maximum, *args, **kwargs):
            calls.append((method.method_id, maximum, method.outer_rate, method.inner_rate or method.penalty))
            return {'method_id': method.method_id, 'status': 'completed', 'validation_trajectory': self.curves(maximum)[method.method_id], 'costs': {'training_wall_ns': 1}, 'updates_completed': maximum}
        with tempfile.TemporaryDirectory() as directory, patch.object(self.api, '_fit_calibration_stage', side_effect=fit), patch.object(self.api, '_calibration_measurements', return_value={'status': 'valid', 'methods': {}}), patch.object(self.api, 'source_bank', return_value=None), patch.object(self.api, '_zero_validation_risk', return_value=1.04), patch.object(self.api, '_stage_runtime', return_value=({}, self.envelope)):
            ref = self.api.calibrate_runtime(StudyConfig(), Path(directory))
            payload = read_json(Path(directory)/ref.path)
        self.assertEqual(len(calls), 27+81)
        self.assertEqual(payload['decision']['code'], 'EXPLORATORY_FEASIBILITY_UNRESOLVED')
        self.assertEqual(len(payload['bounded_bracket']), 81)
        for name in TRAINED_IDS:
            self.assertEqual(len({(outer, rate) for method, maximum, outer, rate in calls[27:] if method == name}), 9)

    def test_measured_complete_family_and_split_outer_timing(self):
        config = StudyConfig(phase=Phase.FIXTURE, d=3, width=6, support_size=4, train_tasks=2, validation_tasks=2, train_queries=7, validation_queries=9, target_queries=7, logical_meta_batch=2)
        key = RngKey('mechanism2026110302', Phase.MECHANISM)
        bank = source_bank(config, key)
        with tempfile.TemporaryDirectory() as directory:
            measurements = self.api._calibration_measurements(config, bank, key, self.envelope, Path(directory))
        self.assertEqual(set(measurements['methods']), set(METHOD_IDS))
        for name, record in measurements['methods'].items():
            self.assertEqual(record['task_query_count'], 7)
            if name in TRAINED_IDS:
                self.assertGreater(record['forward_wall_ns'], 0)
                self.assertGreater(record['backward_wall_ns'], 0)
                self.assertLess(record['support_descent']['after_half_mse'], record['support_descent']['before_half_mse'])
        from prepared_learning.nonlinear.baselines import get_method
        from prepared_learning.nonlinear.meta import outer_gradients
        method = self.api.default_method('F', config)
        gradients = outer_gradients(get_method('F'), get_method('F').initialize(method, key), bank.train, method, 1)
        self.assertGreater(gradients.timing['forward_wall_ns'], 0)
        self.assertGreater(gradients.timing['backward_wall_ns'], 0)

    def test_zero_denominator_diagnosis(self):
        with self.assertRaisesRegex(ValueError, 'zero|positive'):
            self.api.calibration_decision(self.curves(250), {name: 0. for name in TRAINED_IDS})
        with self.assertRaises(ValueError):
            self.api.calibration_decision({'F': self.curves(250)['F']}, self.zero)

    def test_no_slow_cpu_false_infeasibility(self):
        # Keep disk feasible despite the60s checkpoint cadence; the assertion
        # isolates CPU slowness from a genuine retained-checkpoint disk limit.
        measures = {name: {'outer_update_seconds': 100., 'task_seconds': 1., 'peak_rss_bytes': 500000000, 'checkpoint_bytes': 1000} for name in TRAINED_IDS}
        schedule = {'hpo_updates_per_method': 26000, 'pilot_preparations': 16, 'confirmation_preparations': 24, 'maximum_updates': 2000, 'pilot_tasks': 128, 'confirmation_tasks': 512, 'logical_batch': 16}
        forecast = self.api.forecast_family(measures, schedule, self.envelope)
        self.assertEqual(forecast['outer_updates'], 954000)
        self.assertEqual(forecast['episode_presentations'], 15264000)
        self.assertEqual(forecast['admission'], 'ADMITTED_WITHOUT_WALLTIME_CAP')
        self.assertGreater(forecast['estimated_wall_seconds'], 90000000)
        self.assertIn('not_a_power_guarantee', forecast)
        capped = self.api.forecast_family(measures, schedule, replace(self.envelope, walltime_seconds=1.))
        self.assertEqual(capped['admission'], 'LOCAL_RESOURCE_LIMIT')

    def test_forecast_includes_paid_validation_and_checkpoint_io(self):
        measurements = {name: {'outer_update_seconds': 1., 'task_seconds': .1, 'validation_cohort_seconds': 2., 'checkpoint_io_seconds': .5, 'peak_rss_bytes': 1000000, 'checkpoint_bytes': 1000, 'training_row_bytes': 1000} for name in TRAINED_IDS}
        forecast = self.api.forecast_family(measurements, {}, self.envelope)
        self.assertGreater(forecast['validation_wall_seconds'], 0)
        self.assertGreater(forecast['checkpoint_io_wall_seconds'], 0)
        self.assertGreater(forecast['retained_training_row_bytes'], 0)
        self.assertGreater(forecast['estimated_wall_seconds'], 954000.)

