"""Precision planning uses nested variability, not observed advantage signs."""
from dataclasses import replace
import importlib
import importlib.util
import math
from pathlib import Path
import statistics
import tempfile
import unittest
from unittest.mock import patch

from scipy.stats import chi2, t

from prepared_learning.nonlinear.config import COMPARATOR_IDS, METHOD_IDS, OperationalEnvelope


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.api = importlib.import_module('prepared_learning.nonlinear.planning')
        self.envelope = OperationalEnvelope(4*1024**3, 5*1024**3, 1)

    def rows(self, preparations=3, tasks=4, shift_F=0., no_between=False):
        rows = []
        for preparation in range(preparations):
            j = 0 if no_between else preparation
            for task in range(tasks):
                for index, method in enumerate(METHOD_IDS):
                    risk = .5+.01*j+.02*task+.005*j*task+shift_F if method == 'F' else 1.+.02*index+.03*j+.01*task
                    rows.append({'phase': 'pilot', 'preparation': preparation, 'task': task, 'method': method, 'step': 5, 'status': 'completed', 'loss_mse': risk, 'query_count': 256, 'support_hash': str(preparation*100+task), 'query_hash': str(preparation*100+task)})
        return rows

    def block(self, variance=1., mean=1.):
        return {'preparations': 8, 'tasks_per_preparation': 128, 'comparators': {name: {'S2': variance, 'W': variance, 'raw_B': variance-variance/128, 'B': variance-variance/128, 'baseline_risk_mean': mean} for name in COMPARATOR_IDS}}

    def pilot(self, *, variance=.002, extended=None):
        return {'schema_version': 1, 'phase': 'pilot', 'confirmatory': False, 'status': 'valid', 'initial_tasks': 128, 'task_count': 128 if extended is None else extended, 'blocks': [self.block(variance), self.block(variance*1.1)], 'h': {name: .01 for name in COMPARATOR_IDS}, 'costs': {'preparation_seconds': 100., 'family_task_seconds': 1., 'preparation_storage_bytes': 10000, 'family_task_storage_bytes': 1000, 'peak_rss_bytes': 100000000}, 'numerical_risk_resolution': 1e-10, 'selection_hash': '1'*64}

    def test_centered_S_variance_not_advantage_sign(self):
        result = self.api.variance_block(self.rows(), 4)
        shifted = self.api.variance_block(self.rows(shift_F=5.), 4)
        expected_D = []
        within = []
        rows = self.rows()
        for preparation in range(3):
            ds = []
            for task in range(4):
                risks = {row['method']: row['loss_mse'] for row in rows if row['preparation'] == preparation and row['task'] == task}
                ds.append(.98*risks['B0']-risks['F'])
            expected_D.append(statistics.mean(ds))
            within.append(statistics.variance(ds))
        actual = result['comparators']['B0']
        self.assertAlmostEqual(actual['S2'], statistics.variance(expected_D), places=14)
        self.assertAlmostEqual(actual['W'], statistics.mean(within), places=14)
        for method in COMPARATOR_IDS:
            self.assertAlmostEqual(result['comparators'][method]['S2'], shifted['comparators'][method]['S2'], places=14)
            self.assertAlmostEqual(result['comparators'][method]['W'], shifted['comparators'][method]['W'], places=14)

    def test_negative_rawB_retained(self):
        block = self.api.variance_block(self.rows(no_between=True), 4)
        self.assertLess(block['comparators']['B0']['raw_B'], 0.)
        self.assertEqual(block['comparators']['B0']['B'], 0.)
        with self.assertRaises(ValueError):
            self.api.variance_block(self.rows()[:-1], 4)

    def test_S_ratio4_positivezero_and_twozero(self):
        stable = self.api.variance_stability([self.block(1.), self.block(4.)])
        self.assertFalse(stable['add_block'])
        unstable = self.api.variance_stability([self.block(1.), self.block(4.01)])
        self.assertTrue(unstable['add_block'])
        positive_zero = self.api.variance_stability([self.block(1.), self.block(0.)])
        self.assertTrue(positive_zero['add_block'])
        self.assertEqual(positive_zero['comparators']['B0']['ratio_status'], 'positive_zero_infinite_ratio')
        zeros = self.api.variance_stability([self.block(0.), self.block(0.)])
        self.assertEqual(zeros['code'], 'DEGENERATE_VARIANCE_REQUIRES_VERIFICATION')

    def test_only_one_third8_block(self):
        result = self.api.variance_stability([self.block(1.), self.block(8.), self.block(20.)])
        self.assertFalse(result['add_block'])
        self.assertTrue(result['remaining_instability'])
        with self.assertRaises(ValueError):
            self.api.variance_stability([self.block()]*4)

    def test_fixed_initial_pilot_h(self):
        initial = self.api.initial_halfwidths([self.block(mean=.8), self.block(mean=1.2)])
        self.assertTrue(all(abs(value-.01) < 1e-15 for value in initial.values()))
        changed = self.block(mean=10.)
        changed['tasks_per_preparation'] = 512
        with self.assertRaises(ValueError):
            self.api.initial_halfwidths([changed])

    def test_grid_T_and_Jmin24(self):
        design = self.api.plan_design(self.pilot(variance=.002), self.envelope)
        self.assertIn(design.payload['T'], (128, 256, 512, 1024, 2048))
        self.assertGreaterEqual(design.payload['J'], 24)
        self.assertEqual(design.payload['C'], 10)
        for contrast in design.payload['planning_constraints'].values():
            self.assertLessEqual(contrast['halfwidth'], .01)
        # Verify minimum J for the chosen T with an independent SciPy expression.
        J, T = design.payload['J'], design.payload['T']
        maximum = self.block(.0022)['comparators']['B0']
        variance = maximum['B']+maximum['W']/T
        self.assertLessEqual(t.ppf(1-.05/20, J-1)*math.sqrt(variance/J), .01)
        if J > 24:
            self.assertGreater(t.ppf(1-.05/20, J-2)*math.sqrt(variance/(J-1)), .01)

    def test_cost_tie_largerJ(self):
        options = [{'J': 24, 'T': 128, 'forecast_seconds': 100.}, {'J': 32, 'T': 256, 'forecast_seconds': 100.}]
        self.assertEqual(self.api.choose_design(options)['J'], 32)

    def test_chi2_10_upper_allowance(self):
        pilot = self.pilot(variance=.002, extended=512)
        for block in pilot['blocks']:
            block['tasks_per_preparation'] = 512
        pilot['selected_T'] = 512
        design = self.api.plan_design(pilot, self.envelope)
        expected = 7*.0022/chi2.ppf(.10, 7)
        self.assertAlmostEqual(design.payload['planning_variance']['B0'], expected, places=14)
        J = design.payload['J']
        self.assertLessEqual(t.ppf(1-.05/20, J-1)*math.sqrt(expected/J), .01)
        self.assertEqual(design.payload['variance_allowance'], 'normal_theory_90_percent; not distribution_free')

    def test_infeasible_precision_no_cap(self):
        pilot = self.pilot(variance=1.)
        envelope = replace(self.envelope, disk_bytes=1)
        result = self.api.plan_design(pilot, envelope)
        self.assertEqual(result.payload['status'], 'RESOURCE_INFEASIBLE_FOR_DECLARED_PRECISION')
        self.assertIsNone(result.payload['J'])
        self.assertEqual(result.payload['margin'], .02)

    def test_numerical_resolution_no_epsilon(self):
        pilot = self.pilot()
        pilot['h'] = {method: 1e-12 for method in COMPARATOR_IDS}
        result = self.api.plan_design(pilot, self.envelope)
        self.assertEqual(result.payload['status'], 'NUMERICAL_UNRESOLVED')
        self.assertIsNone(result.payload['J'])

    def test_initial_pilot_schedule_and_extension_preserve_preps(self):
        self.assertEqual(self.api.pilot_preparation_blocks(), (tuple(range(8)), tuple(range(8, 16))))
        initial = self.api.pilot_unit_schedule(preparation_ids=[0, 1], existing_T=0, T=128)
        extended = self.api.pilot_unit_schedule(preparation_ids=[0, 1], existing_T=128, T=512)
        self.assertEqual(len(initial), 2*128*11)
        self.assertEqual(len(extended), 2*(512-128)*11)
        self.assertEqual({row['preparation'] for row in extended}, {0, 1})
        self.assertTrue(all(row['task'] >= 128 for row in extended))
        self.assertTrue(all(row['phase'] == 'pilot' for row in extended))

    def test_two8_T128_fresh_source_preparations_and_fixed_h(self):
        calls = []
        def run(preparation, tasks):
            calls.append((preparation, tasks))
            rows = self.rows(preparations=16, tasks=tasks)
            return {'preparation': preparation, 'status': 'completed', 'rows': [row for row in rows if row['preparation'] == preparation]}
        result = self.api._collect_initial_pilot(run)
        self.assertEqual(calls, [(preparation, 128) for preparation in range(16)])
        self.assertEqual(len(result['blocks']), 2)
        self.assertEqual(result['status'], 'valid')
        self.assertEqual(result['h'], self.api.initial_halfwidths(result['blocks']))

    @unittest.skipUnless(importlib.util.find_spec('torch') is not None,'optional nonlinear dependency torch is absent')
    def test_pilot_requires_actual_locked_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                self.api.run_pilot({'status': 'resolved'}, Path(directory))
        with self.assertRaises(ValueError):
            self.api.extend_pilot(self.pilot(), 512)

    def test_fresh_pilot_root_bound_to_locked_selection(self):
        a = self.api.pilot_root('1'*64, 'nonlinear_v1')
        b = self.api.pilot_root('2'*64, 'nonlinear_v1')
        self.assertNotEqual(a, b)
        self.assertNotEqual(a, self.api.pilot_root('1'*64, 'new_study'))
        self.assertEqual(a, self.api.pilot_root('1'*64, 'nonlinear_v1'))

    def test_retained_replay_and_publication_storage_reduce_available_design(self):
        for field in ('retained_bytes','replay_bytes','publication_fixed_bytes'):
            pilot=self.pilot(variance=.002)
            pilot['storage_reservation']={'retained_bytes':0,'replay_bytes':0,'publication_fixed_bytes':0,'publication_future_ratio':0.,'inventory_bytes_per_preparation':0,'inventory_bytes_per_task':0,'diagnostic_bytes_per_preparation':0}
            pilot['storage_reservation'][field]=self.envelope.disk_bytes-1024
            result=self.api.plan_design(pilot,self.envelope).as_dict()
            self.assertEqual(result['status'],'RESOURCE_INFEASIBLE_FOR_DECLARED_PRECISION',field)

    def test_storage_projection_reports_entire_study_not_only_confirmation(self):
        pilot=self.pilot(variance=.002)
        pilot['storage_reservation']={'retained_bytes':1000000,'replay_bytes':2000000,'publication_fixed_bytes':3000000,'publication_future_ratio':.65,'inventory_bytes_per_preparation':10000,'inventory_bytes_per_task':1000,'diagnostic_bytes_per_preparation':100000}
        result=self.api.plan_design(pilot,self.envelope).as_dict()
        self.assertLessEqual(result['forecast_total_study_storage_bytes'],self.envelope.disk_bytes)
        self.assertGreater(result['forecast_total_study_storage_bytes'],result['forecast_storage_bytes']+6000000)
        self.assertEqual(result['storage_reservation'],pilot['storage_reservation'])

    def test_pre_freeze_storage_growth_requires_new_admission(self):
        envelope=OperationalEnvelope(4*1024**3,1024**2,1)
        design=self.api.Design({'forecast_total_study_storage_bytes':envelope.disk_bytes-512,'storage_reservation':{'retained_bytes':1024,'publication_future_ratio':.65}})
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'retained.bin').write_bytes(b'x'*2048)
            with self.assertRaisesRegex(ValueError,'storage|disk|replan'):
                self.api.check_storage_admission(design,root,envelope)


try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'optional nonlinear dependency torch is absent')
class PilotDriverTests(unittest.TestCase):
    def fixture(self,tasks=4):
        from prepared_learning.nonlinear.config import Phase,StudyConfig
        from prepared_learning.nonlinear.tuning import default_method
        config=StudyConfig(phase=Phase.FIXTURE,d=3,width=6,support_size=4,train_tasks=2,validation_tasks=2,train_queries=7,validation_queries=9,target_queries=11,logical_meta_batch=2,max_outer_updates=2,validation_every=2,checkpoint_every=2,target_tasks=tasks)
        methods={name:{'training_config':default_method(name,config).as_dict(),'predictor_config':default_method(name,config).as_dict()} for name in METHOD_IDS}
        return importlib.import_module('prepared_learning.nonlinear.planning'),config,{'selection_hash':'1'*64,'scientific_hash':'2'*64,'methods':methods,'maximum_updates':2},OperationalEnvelope(4*1024**3,5*1024**3,1)

    def test_publication_profile_charges_retained_scope_diagnostics_and_replay(self):
        from prepared_learning.nonlinear.store import read_json
        api,config,selection,envelope=self.fixture(2)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            record=api._run_pilot_preparation(selection,config,0,0,2,root,envelope)
            reservation=api.publication_resource_profile(root,selection,config,envelope,record['costs'])
            self.assertGreaterEqual(reservation['retained_bytes'],sum(path.stat().st_size for path in root.rglob('*') if path.is_file()))
            self.assertGreater(reservation['replay_bytes'],0)
            self.assertGreater(reservation['publication_fixed_bytes'],0)
            self.assertGreater(reservation['diagnostic_bytes_per_preparation'],0)
            self.assertGreater(reservation['publication_future_ratio'],0)
            self.assertLessEqual(reservation['publication_future_ratio'],1)
            profile=read_json(root/'publication-resource-profile.json')
            self.assertEqual(profile['source_hash'],record['source_hash'])
            self.assertEqual(profile['information_use'],'source inputs and measured sizes/times only; no comparative pilot means/signs')

    def test_resume_after_failed_source_asset_retains_failure(self):
        from prepared_learning.nonlinear.meta import outer_gradients,train_preparation
        from prepared_learning.nonlinear.runtime import OperationalLimitError
        api,config,selection,envelope=self.fixture(2)
        def gradients(procedure,*args,**kwargs):
            if procedure.method_id=='F':
                raise FloatingPointError('fixture legitimate F source divergence')
            return outer_gradients(procedure,*args,**kwargs)
        def train(method,*args,**kwargs):
            if method.method_id=='B1':
                raise OperationalLimitError('fixture interruption after failed F')
            return train_preparation(method,*args,**kwargs)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with patch('prepared_learning.nonlinear.meta.outer_gradients',side_effect=gradients),patch('prepared_learning.nonlinear.meta.train_preparation',side_effect=train):
                with self.assertRaises(OperationalLimitError):
                    api._run_pilot_preparation(selection,config,0,0,2,root,envelope)
            result=api._run_pilot_preparation(selection,config,0,0,2,root,envelope)
            self.assertEqual(result['status'],'failed')
            self.assertEqual(len(result['rows']),22)
            self.assertTrue(all(row['loss_mse'] is None for row in result['rows'] if row['method']=='F'))

    def test_source_resume_keeps_completed_fit_costs_and_presentations(self):
        from prepared_learning.nonlinear.meta import train_preparation
        from prepared_learning.nonlinear.runtime import OperationalLimitError
        from prepared_learning.nonlinear.store import read_json
        api,config,selection,envelope=self.fixture(2)
        def interrupt(method,*args,**kwargs):
            if method.method_id=='B1':
                raise OperationalLimitError('fixture interruption after completed F')
            return train_preparation(method,*args,**kwargs)
        def resume(method,*args,**kwargs):
            if method.method_id=='F':
                raise AssertionError('completed F fit must be reused without a zero-cost refit')
            return train_preparation(method,*args,**kwargs)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with patch('prepared_learning.nonlinear.meta.train_preparation',side_effect=interrupt):
                with self.assertRaises(OperationalLimitError):
                    api._run_pilot_preparation(selection,config,0,0,2,root,envelope)
            with patch('prepared_learning.nonlinear.meta.train_preparation',side_effect=resume):
                result=api._run_pilot_preparation(selection,config,0,0,2,root,envelope)
            self.assertEqual(result['training_episode_presentations'],36)
            receipts=[read_json(path) for path in (root/'preparations/0/source-invocations').glob('*.json')]
            self.assertEqual(len(receipts),2)
            self.assertAlmostEqual(result['costs']['preparation_seconds'],sum(row['wall_ns'] for row in receipts)/1e9,places=12)

    def test_resume_after_pilot_terminal_block_before_finalize(self):
        from prepared_learning.nonlinear.runtime import OperationalLimitError
        from prepared_learning.nonlinear.store import EvidenceStore,read_json
        api,config,selection,envelope=self.fixture(2)
        original=EvidenceStore.finalize
        def interrupt(store,*args,**kwargs):
            if store.path.name=='evaluation-0-2':
                raise OperationalLimitError('fixture interruption after terminal block')
            return original(store,*args,**kwargs)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with patch.object(EvidenceStore,'finalize',interrupt):
                with self.assertRaises(OperationalLimitError):
                    api._run_pilot_preparation(selection,config,0,0,2,root,envelope)
            result=api._run_pilot_preparation(selection,config,0,0,2,root,envelope)
            self.assertEqual(result['status'],'completed')
            store=EvidenceStore.open(root/'preparations/0/evaluation-0-2',read_json(root/'preparations/0/evaluation-0-2/identity.json'))
            self.assertEqual(sum(row['kind']=='terminal' for row in store.iter_rows()),11)

    def test_resumed_task_cost_uses_every_committed_task(self):
        from prepared_learning.nonlinear.runtime import OperationalLimitError
        from prepared_learning.nonlinear.store import EvidenceStore
        api,config,selection,envelope=self.fixture(8)
        original=EvidenceStore.commit_block
        def interrupt(store,unit,*args,**kwargs):
            if store.path.name=='evaluation-0-8' and unit=='target-task:7':
                raise OperationalLimitError('fixture interruption after seven completed tasks')
            return original(store,unit,*args,**kwargs)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with patch.object(EvidenceStore,'commit_block',interrupt):
                with self.assertRaises(OperationalLimitError):
                    api._run_pilot_preparation(selection,config,0,0,8,root,envelope)
            result=api._run_pilot_preparation(selection,config,0,0,8,root,envelope)
            measured=sum(row['timing'][label]['wall_ns'] for row in result['rows'] for label in ('adaptation','prediction'))/8/1e9
            self.assertGreaterEqual(result['costs']['family_task_seconds'],measured)

    def test_nonfinite_prediction_kept_as_failed_required_outcome(self):
        from prepared_learning.nonlinear.baselines import get_method
        from prepared_learning.nonlinear.config import Phase, StudyConfig
        from prepared_learning.nonlinear.tuning import default_method
        api = importlib.import_module('prepared_learning.nonlinear.planning')
        config = StudyConfig(phase=Phase.FIXTURE, d=3, width=6, support_size=4, train_tasks=2, validation_tasks=2, train_queries=7, validation_queries=9, target_queries=256, logical_meta_batch=2, max_outer_updates=2, validation_every=2, checkpoint_every=2, target_tasks=2)
        methods = {name: {'training_config': default_method(name, config).as_dict(), 'predictor_config': default_method(name, config).as_dict()} for name in METHOD_IDS}
        selection = {'selection_hash': '1'*64, 'scientific_hash': '2'*64, 'methods': methods, 'maximum_updates': 2}
        original = type(get_method('B8')).predict
        def predict(instance, state, inputs):
            return torch.full((len(inputs.X),), float('inf'), dtype=torch.float64) if instance.method_id == 'B8' else original(instance, state, inputs)
        with tempfile.TemporaryDirectory() as directory, patch.object(type(get_method('B8')), 'predict', predict):
            result = api._run_pilot_preparation(selection, config, 0, 0, 2, Path(directory), OperationalEnvelope(4*1024**3, 5*1024**3, 1))
        self.assertEqual(result['status'], 'failed')
        bad = [row for row in result['rows'] if row['method'] == 'B8']
        self.assertEqual(len(bad), 2)
        self.assertTrue(all(row['status'] == 'failed' and row['loss_mse'] is None for row in bad))
        self.assertTrue(all(row['status'] == 'completed' for row in result['rows'] if row['method'] == 'B0'))

    def test_real_small_family_extension_reuses_preparation(self):
        from prepared_learning.nonlinear.config import MethodConfig, Phase, StudyConfig
        from prepared_learning.nonlinear.tuning import default_method
        api = importlib.import_module('prepared_learning.nonlinear.planning')
        config = StudyConfig(phase=Phase.FIXTURE, d=3, width=6, support_size=4, train_tasks=2, validation_tasks=2, train_queries=7, validation_queries=9, target_queries=256, logical_meta_batch=2, max_outer_updates=2, validation_every=2, checkpoint_every=2, target_tasks=4)
        methods = {}
        for method_id in METHOD_IDS:
            method = default_method(method_id, config)
            methods[method_id] = {'training_config': method.as_dict(), 'predictor_config': method.as_dict()}
        selection = {'selection_hash': '1'*64, 'scientific_hash': '2'*64, 'methods': methods, 'maximum_updates': 2}
        envelope = OperationalEnvelope(4*1024**3, 5*1024**3, 1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = api._run_pilot_preparation(selection, config, 0, 0, 4, root, envelope)
            extension = api._run_pilot_preparation(selection, config, 0, 4, 8, root, envelope)
            self.assertEqual(first['status'], 'completed')
            self.assertEqual(first['source_key']['phase'], 'mechanism')
            self.assertEqual(extension['status'], 'completed')
            self.assertEqual(first['source_hash'], extension['source_hash'])
            self.assertEqual(first['initializer_hashes'], extension['initializer_hashes'])
            self.assertEqual(len(first['rows']), 4*11)
            self.assertEqual(len(extension['rows']), 4*11)
            self.assertEqual({row['task'] for row in extension['rows']}, set(range(4, 8)))
            self.assertEqual(first['training_episode_presentations'], 2*2*9)
            self.assertEqual(extension['training_episode_presentations'], 0)
            cached = api._run_pilot_preparation(selection, config, 0, 0, 4, root, envelope)
            self.assertEqual(cached['rows'], first['rows'])
            self.assertGreater(cached['costs']['family_task_seconds'], 0.)
