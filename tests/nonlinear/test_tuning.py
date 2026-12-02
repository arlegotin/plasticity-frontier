"""HPO exposure, paired rankings, zero endpoints and adequacy gates."""
import importlib.util
import unittest
if importlib.util.find_spec('torch') is None:
    raise unittest.SkipTest('optional nonlinear dependency torch is absent')

from dataclasses import replace
import importlib
import math
from pathlib import Path
import tempfile
from unittest.mock import patch

from prepared_learning.nonlinear.config import MethodConfig, StudyConfig, TRAINED_IDS


class TuningTests(unittest.TestCase):
    def setUp(self):
        self.api = importlib.import_module('prepared_learning.nonlinear.tuning')
        self.config = StudyConfig()

    def fake_fit(self, method, cohort, maximum, previous=None):
        axis = method.penalty if method.method_id in ('B7', 'B9') else method.inner_rate
        score = .7+math.log10(method.outer_rate/.0003)**2+math.log10(axis/.01)**2+.0001*cohort
        return {'candidate_id': self.api.candidate_id(method), 'method_config': method.as_dict(), 'preparation': cohort, 'scheduled_maximum': maximum, 'updates_completed': maximum, 'status': 'completed', 'score': score, 'fitted_score': score, 'selected_update': 0, 'source_hash': str(cohort)*64, 'validation_trajectory': [{'update': update, 'mean_noisy_query_mse': score} for update in range(0, maximum+1, 250)], 'incremental_updates': maximum-(previous['updates_completed'] if previous else 0)}

    def test_26000_updates_per_trained_method_schedule(self):
        for name in TRAINED_IDS:
            result = self.api._run_initial_hpo(name, self.config, self.fake_fit)
            self.assertEqual(sum(row['incremental_updates'] for row in result['fits']), 26000)
            self.assertEqual(result['cohort_ids'], [0, 1, 2, 3])

    def test_nine_by_two500_top3_2000_top2_fresh2(self):
        result = self.api._run_initial_hpo('F', self.config, self.fake_fit)
        rows = result['fits']
        self.assertEqual(len(rows), 18+6+4)
        self.assertEqual({row['preparation'] for row in rows[:18]}, {0, 1})
        self.assertTrue(all(row['scheduled_maximum'] == 500 for row in rows[:18]))
        self.assertEqual(len({row['candidate_id'] for row in rows[18:24]}), 3)
        self.assertEqual(len({row['candidate_id'] for row in rows[24:]}), 2)
        self.assertEqual({row['preparation'] for row in rows[24:]}, {2, 3})

    def test_failed_fit_ineligible_not_success_subset(self):
        config = MethodConfig('F', inner_rate=.01, outer_rate=.0003)
        rows = [self.fake_fit(config, cohort, 2000) for cohort in range(4)]
        rows[3] = dict(rows[3], status='failed', score=None, updates_completed=500)
        self.assertEqual(self.api.rank_candidates(rows, [0, 1, 2, 3]), ())
        rows[3] = self.fake_fit(config, 3, 2000)
        rows.append(dict(rows[0]))
        with self.assertRaises(ValueError):
            self.api.rank_candidates(rows, [0, 1, 2, 3])

    def test_B8_eighteen_common_initializers_cohorts0123(self):
        plans = self.api.random_optimizer_schedule(self.config)
        self.assertEqual(len(plans), 72)
        self.assertEqual({row['preparation'] for row in plans}, {0, 1, 2, 3})
        for cohort in range(4):
            rows = [row for row in plans if row['preparation'] == cohort]
            self.assertEqual(len({row['initializer_key_hash'] for row in rows}), 1)
            self.assertEqual(len({(row['method_config']['optimizer_name'], row['method_config']['inner_rate']) for row in rows}), 18)

    def selection(self, method='F'):
        configs = self.api.method_grid(method, self.config)
        return {'method_id': method, 'selected_config': configs[0].as_dict(), 'finalist_configs': [configs[0].as_dict(), configs[4].as_dict()], 'grid': {'outer_rate': [.0001, .0003, .001], 'penalty' if method in ('B7', 'B9') else 'inner_rate': [.001, .01, .1]}}

    def test_both_axis_boundary_new_cartesian_paired_block(self):
        expanded = self.api.expand_grid(self.selection(), 1)
        self.assertEqual(expanded['grid']['outer_rate'], [.00001, .0001, .0003, .001])
        self.assertEqual(expanded['grid']['inner_rate'], [.0001, .001, .01, .1])
        self.assertEqual(len(expanded['candidate_configs']), 9)  #7 new+2 finalists
        self.assertEqual(expanded['comparison'], 'fresh_paired_block_only')
        self.assertEqual(expanded['preparations_required'], 2)
        self.assertFalse(expanded['pool_previous_scores'])

    def test_max3_expansions(self):
        self.assertEqual(self.api.expand_grid(self.selection(), 4)['code'], 'TUNING_UNRESOLVED')

    def test_B8_switching_optimizer_keeps_each_rate_boundary(self):
        sgd = MethodConfig('B8', inner_rate=1.)
        adam = replace(sgd, optimizer_name='adam')
        selection = {'method_id': 'B8', 'selected_config': adam.as_dict(), 'finalist_configs': [sgd.as_dict(), adam.as_dict()], 'grid': {'inner_rate': [.1, 1., 10.]}, 'optimizer_grids': {'sgd': [.1, 1., 10.], 'adam': [.1, 1.]}}
        expansion = self.api.expand_grid(selection, 2)
        self.assertEqual(expansion['action'], 'expand')
        new = [row for row in expansion['candidate_configs'] if row['inner_rate'] == 10.]
        self.assertEqual(len(new), 1)
        self.assertEqual(new[0]['optimizer_name'], 'adam')

    def test_ridge_screen_resume_and_safe_reference(self):
        from prepared_learning.nonlinear.config import OperationalEnvelope, Phase
        from prepared_learning.nonlinear.data import RngKey, source_bank
        config = StudyConfig(phase=Phase.FIXTURE, d=3, width=6, support_size=4, train_tasks=2, validation_tasks=2, train_queries=7, validation_queries=9, logical_meta_batch=2, max_outer_updates=2, validation_every=2, checkpoint_every=2)
        key = RngKey('HPO2026110301', Phase.HPO)
        bank = source_bank(config, key)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('B7', 'B9'):
                with self.subTest(method=name):
                    method = MethodConfig(name, input_dimension=3, width=6, penalty=.01, outer_rate=.0003)
                    fit = self.api._fit_hpo_candidate(method, 0, 2, config, bank, key, root, OperationalEnvelope(4*1024**3, 5*1024**3, 1), '1'*64)
                    first = self.api._hpo_svd_screen(fit, {0: bank}, root)
                    second = self.api._hpo_svd_screen(fit, {0: bank}, root)
                    self.assertEqual(first, second)
                    self.assertEqual(first['status'], 'valid')
                    self.assertGreaterEqual(first['svd_mse'], 0.)

    def test_zero_tie_cost_and_no_expansion(self):
        config = MethodConfig('B7', outer_rate=.0003, penalty=.01)
        selected = self.api.select_predictor(config, 1., 1., {'path': 'checkpoint'}, {'seconds': 10.})
        self.assertEqual(selected['config']['predictor_mode'], 'zero')
        self.assertIsNone(selected['config']['penalty'])
        self.assertIsNone(selected['checkpoint'])
        self.assertEqual(selected['paid_costs']['seconds'], 10.)
        self.assertEqual(self.api.expand_grid(dict(self.selection('B7'), selected_config=selected['config']), 1)['action'], 'none')

    def trajectory(self, maximum, early=1., late=.98):
        return {cohort: [{'update': update, 'mean_noisy_query_mse': late if update in (maximum-250, maximum) else early} for update in range(0, maximum+1, 250)] for cohort in (10, 11)}

    def test_adequacy_chronological_not_running_best(self):
        curves = self.trajectory(2000)
        for rows in curves.values():
            rows[0]['mean_noisy_query_mse'] = .1  # earlier best must not hide descent
        decision = self.api.training_adequacy(curves, 2000, [10, 11])
        self.assertTrue(decision['trigger'])
        self.assertEqual(decision['next_maximum'], 4000)
        with self.assertRaises(ValueError):
            self.api.training_adequacy(self.trajectory(2000, early=0.), 2000, [10, 11])

    def test_global_budget_extension_all_nine(self):
        decisions = {name: {'trigger': name == 'B9'} for name in TRAINED_IDS}
        extension = self.api.common_budget_extension(decisions, 2000)
        self.assertEqual(extension['methods'], list(TRAINED_IDS))
        self.assertEqual(extension['maximum'], 4000)
        self.assertEqual(extension['fresh_shared_preparations'], 2)
        self.assertFalse(extension['pool_previous_scores'])
        self.assertEqual(self.api.common_budget_extension(decisions, 8000)['code'], 'BASELINE_INADEQUATE')

    def test_zero_penalty_hold_not_tiny_lambda(self):
        decision = self.api.zero_penalty_screen([.8, .9], [.7, .8])
        self.assertEqual(decision['code'], 'BASELINE_INADEQUATE')
        self.assertTrue(decision['requires_independently_trained_zero_penalty_amendment'])
        selected_zero = self.api.zero_penalty_screen([1.1, 1.2], [.9, .9], zero_scores=[1., 1.], predictor_mode='zero')
        self.assertEqual(selected_zero['code'], 'BASELINE_INADEQUATE')
        self.assertEqual(self.api.zero_penalty_screen([.8, .9], [.8, .9])['code'], 'ADEQUATE_SCREEN')

    def test_runner_ranks_fresh_shared_budget_block_all_methods(self):
        calls = []
        def fit(method, cohort, maximum, previous=None):
            row = self.fake_fit(method, cohort, maximum, previous)
            calls.append((method.method_id, cohort, maximum))
            if maximum == 2000 and method.method_id == 'B9':
                row['validation_trajectory'][-2]['mean_noisy_query_mse'] *= .95
                row['validation_trajectory'][-1]['mean_noisy_query_mse'] *= .95
            return row
        def random_fit(method, cohort):
            return {'candidate_id': self.api.candidate_id(method), 'method_config': method.as_dict(), 'preparation': cohort, 'scheduled_maximum': 0, 'updates_completed': 0, 'status': 'completed', 'score': .8+abs(math.log10(method.inner_rate/.01))+(method.optimizer_name == 'adam')*.01, 'selected_update': 0}
        result = self.api._tune_procedures(self.config, fit, random_fit, lambda row: {'svd_mse': row['score'], 'status': 'valid'})
        self.assertEqual(result['status'], 'resolved')
        self.assertEqual(result['maximum_updates'], 4000)
        self.assertEqual(set(result['methods']), set(TRAINED_IDS)|{'B8', 'B0'})
        for name in TRAINED_IDS:
            entry = result['methods'][name]
            self.assertEqual(len(entry['cohort_ids']), 2)
            self.assertTrue(all(cohort not in (0, 1, 2, 3) for cohort in entry['cohort_ids']))
            self.assertEqual(len([row for row in calls if row[0] == name and row[2] == 4000]), 4)
        blocks = {tuple(result['methods'][name]['cohort_ids']) for name in TRAINED_IDS}
        self.assertEqual(len(blocks), 1)

    def test_tuner_requires_calibration_and_rejects_protected(self):
        from prepared_learning.nonlinear.config import Phase
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, 'calibration'):
                self.api.tune(self.config, Path(directory))
            with self.assertRaises(ValueError):
                self.api.tune(replace(self.config, phase=Phase.CONFIRM, preparations=24), Path(directory))

    def test_selection_hash_corruption_and_unresolved_pilot_refusal(self):
        payload = {'phase': 'hpo', 'confirmatory': False, 'status': 'blocked'}
        from prepared_learning.nonlinear.data import content_hash
        payload['selection_hash'] = content_hash(payload)
        selected = self.api.SelectionManifest(Path('selection.json'), payload)
        self.assertEqual(selected.payload['status'], 'blocked')
        with self.assertRaises(ValueError):
            self.api.SelectionManifest(Path('selection.json'), dict(payload, status='resolved'))

    def test_stale_calibration_cannot_launch_hpo(self):
        from prepared_learning.nonlinear.store import _atomic_json
        from prepared_learning.nonlinear.config import OperationalEnvelope
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'calibration.json'
            _atomic_json(path, {'confirmatory': False, 'status': 'completed', 'decision': {'action': 'launch_hpo'}, 'forecast': {'admission': 'ADMITTED_WITHOUT_WALLTIME_CAP'}, 'scientific_hash': '0'*64})
            with patch.object(self.api, '_stage_runtime', return_value=({}, OperationalEnvelope(4*1024**3, 5*1024**3, 1))), patch.object(self.api, '_tune_procedures', return_value={'status': 'resolved', 'code': 'fixture'}):
                with self.assertRaisesRegex(ValueError, 'scientific'):
                    self.api.tune(self.config, Path(directory)/'hpo', calibration=path)

    def test_real_small_fit_ledger_resume_and_corruption(self):
        from prepared_learning.nonlinear.config import OperationalEnvelope, Phase
        from prepared_learning.nonlinear.data import RngKey, source_bank
        from prepared_learning.nonlinear.store import EvidenceStore
        config = StudyConfig(phase=Phase.FIXTURE, d=3, width=6, support_size=4, train_tasks=2, validation_tasks=2, train_queries=7, validation_queries=9, logical_meta_batch=2, max_outer_updates=8, validation_every=2, checkpoint_every=2)
        method = MethodConfig('F', input_dimension=3, width=6, inner_rate=.01, outer_rate=.0003)
        key = RngKey('HPO2026110301', Phase.HPO)
        bank = source_bank(config, key)
        envelope = OperationalEnvelope(4*1024**3, 5*1024**3, 1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            arguments = (config, bank, key, root, envelope, '1'*64)
            partial = self.api._fit_hpo_candidate(method, 0, 2, *arguments)
            # Repeating an already committed fit reads its receipt and does no
            # new update; continuation carries the exact optimizer forward.
            cached = self.api._fit_hpo_candidate(method, 0, 2, *arguments)
            self.assertEqual(partial, cached)
            full = self.api._fit_hpo_candidate(method, 0, 8, *arguments, previous=partial)
            store = EvidenceStore.open(root/full['store_path'], full['store_identity'])
            rows = [row for row in store.iter_rows() if row['kind'] == 'training_update']
            self.assertEqual(len(rows), 8)
            self.assertEqual(full['incremental_updates'], 6)
            receipt = root/'fit-ledger'/(self.api.candidate_id(method)+'-0-8.json')
            receipt.write_text(receipt.read_text().replace('"score":', '"corrupted_score":', 1))
            with self.assertRaises(ValueError):
                self.api._fit_hpo_candidate(method, 0, 8, *arguments, previous=partial)

    def test_operational_interruption_is_resumed_not_excluded_candidate(self):
        from prepared_learning.nonlinear.config import OperationalEnvelope, Phase
        from prepared_learning.nonlinear.data import RngKey, source_bank
        from prepared_learning.nonlinear.runtime import OperationalLimitError
        from prepared_learning.nonlinear.store import EvidenceStore
        config = StudyConfig(phase=Phase.FIXTURE, d=3, width=6, support_size=4, train_tasks=2, validation_tasks=2, train_queries=7, validation_queries=9, logical_meta_batch=2, max_outer_updates=8, validation_every=2, checkpoint_every=2)
        method = MethodConfig('F', input_dimension=3, width=6, inner_rate=.01, outer_rate=.0003)
        key = RngKey('HPO2026110301', Phase.HPO)
        bank = source_bank(config, key)
        envelope = OperationalEnvelope(4*1024**3, 5*1024**3, 1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(OperationalLimitError):
                self.api._fit_hpo_candidate(method, 0, 8, config, bank, key, root, replace(envelope, walltime_seconds=1e-12), '1'*64)
            result = self.api._fit_hpo_candidate(method, 0, 8, config, bank, key, root, envelope, '1'*64)
            self.assertEqual(result['status'], 'completed')
            store = EvidenceStore.open(root/result['store_path'], result['store_identity'])
            self.assertEqual(len([row for row in store.iter_rows() if row['kind'] == 'training_update']), 8)
