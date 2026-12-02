"""Development scheduler fixtures never mint protected capabilities."""
import importlib.util
import unittest
if importlib.util.find_spec('torch') is None:
    raise unittest.SkipTest('optional nonlinear dependency torch is absent')

from dataclasses import replace
import importlib
from pathlib import Path
import tempfile
import contextlib
import io
import json
from unittest.mock import patch

from prepared_learning.nonlinear.config import METHOD_IDS, Phase, StudyConfig
from prepared_learning.nonlinear.store import EvidenceStore
from prepared_learning.nonlinear.tuning import default_method


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.api = importlib.import_module('prepared_learning.nonlinear.execution')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)/'campaign'
        self.config = StudyConfig(phase=Phase.FIXTURE, d=3, width=6, support_size=4, train_tasks=2, validation_tasks=2, train_queries=7, validation_queries=9, target_queries=11, logical_meta_batch=2, max_outer_updates=2, validation_every=2, checkpoint_every=2, preparations=2, target_tasks=3)
        self.methods = {name: default_method(name, self.config).as_dict() for name in METHOD_IDS}

    def run_fixture(self, **kwargs):
        return self.api.run_fixture(self.config, self.methods, self.root, **kwargs)

    def rows(self):
        store = EvidenceStore.open(self.root, self.api.read_campaign_identity(self.root))
        return list(store.iter_rows())

    def test_all_J_T_eleven_units_terminal(self):
        result = self.run_fixture(diagnostics=False)
        rows = self.rows()
        losses = [row for row in rows if row['kind'] == 'loss']
        terminals = [row for row in rows if row['kind'] == 'terminal']
        self.assertEqual(len(losses), 2*3*11)
        self.assertEqual(len(terminals), 2*11)
        self.assertTrue(all(row['status'] == 'completed' for row in losses+terminals))
        self.assertFalse(result['confirmatory'])
        self.assertTrue(all(row['phase'] == 'fixture' for row in losses))

    def test_paired_support_queries_same_hash(self):
        self.run_fixture(diagnostics=False)
        rows = [row for row in self.rows() if row['kind'] == 'loss']
        for preparation in range(2):
            for task in range(3):
                current = [row for row in rows if row['preparation'] == preparation and row['task'] == task]
                self.assertEqual(len({row['support_hash'] for row in current}), 1)
                self.assertEqual(len({row['query_hash'] for row in current}), 1)

    def test_resume_no_duplicate_or_reselection(self):
        partial = self.run_fixture(diagnostics=False, stop_after_preparations=1)
        self.assertEqual(partial['status'], 'interrupted')
        before = [row for row in self.rows() if row['kind'] == 'loss']
        result = self.run_fixture(diagnostics=False, resume=True)
        self.assertEqual(result['status'], 'completed')
        after = [row for row in self.rows() if row['kind'] == 'loss']
        self.assertEqual(len(after), 66)
        self.assertEqual([row for row in after if row['preparation'] == 0], before)
        with self.assertRaises(ValueError):
            self.api.run_fixture(self.config, dict(self.methods, F=dict(self.methods['F'], inner_rate=.1)), self.root, resume=True)

    def test_no_running_rank_or_CI(self):
        self.run_fixture(diagnostics=False, stop_after_preparations=1)
        store = EvidenceStore.open(self.root, self.api.read_campaign_identity(self.root))
        health = self.api.progress_health(store)
        self.assertEqual(health['completed_loss_units'], 33)
        self.assertEqual(health['scheduled_loss_units'], 66)
        self.assertGreater(health['elapsed_wall_ns'], 0)
        self.assertGreater(health['storage_bytes'], 0)
        self.assertTrue(set(health).isdisjoint({'risk', 'risk_means', 'intervals', 'ranking', 'winner', 'contrasts', 'ci'}))

    def test_invalid_identity_before_target_generation(self):
        with patch.object(self.api, 'issue_capability', side_effect=PermissionError('invalid frozen identity')), patch.object(self.api, 'protected_case') as generate:
            with self.assertRaises((ValueError, PermissionError, TypeError)):
                self.api.confirm(object(), self.root, False)
            generate.assert_not_called()
        with self.assertRaises(ValueError):
            self.api.run_fixture(replace(self.config, phase=Phase.CONFIRM, d=8, width=32, support_size=16, train_tasks=1024, validation_tasks=256, train_queries=64, validation_queries=128, target_queries=256, logical_meta_batch=16, validation_every=250, checkpoint_every=250, preparations=24, target_tasks=128), self.methods, self.root)

    def test_missing_failure_no_fallback(self):
        from prepared_learning.nonlinear.baselines import get_method
        original = type(get_method('B8')).fit_task
        def fit(instance, *args, **kwargs):
            if instance.method_id == 'B8':
                raise FloatingPointError('declared fixture divergence')
            return original(instance, *args, **kwargs)
        with patch.object(type(get_method('B8')), 'fit_task', fit):
            result = self.run_fixture(diagnostics=False)
        self.assertEqual(result['status'], 'failed')
        bad = [row for row in self.rows() if row['kind'] == 'loss' and row['method'] == 'B8']
        self.assertEqual(len(bad), 6)
        self.assertTrue(all(row['status'] == 'failed' and row['loss_mse'] is None for row in bad))

    def test_balanced_order_and_cost_records(self):
        self.run_fixture(diagnostics=False)
        rows = [row for row in self.rows() if row['kind'] == 'loss']
        for method in METHOD_IDS:
            positions = {row['timing']['method_order_position'] for row in rows if row['method'] == method}
            self.assertGreater(len(positions), 1)
        row = next(row for row in rows if row['method'] == 'F')
        self.assertGreater(row['timing']['adaptation']['wall_ns'], 0)
        self.assertGreater(row['timing']['prediction']['wall_ns'], 0)

    def test_first32_diagnostics_dont_change_primary_steps(self):
        from prepared_learning.nonlinear.diagnostics import select_same_asset_ridge
        with patch('prepared_learning.nonlinear.diagnostics.select_same_asset_ridge', wraps=select_same_asset_ridge) as select:
            self.run_fixture(diagnostics=True)
        self.assertEqual(select.call_count, 2, 'same-asset source selection must run once per preparation')
        rows = self.rows()
        self.assertTrue(all(row['step'] == 5 for row in rows if row['kind'] == 'loss'))
        diagnostics = [row for row in rows if row['kind'] == 'diagnostic']
        self.assertEqual(len(diagnostics), 6)
        self.assertTrue(all(row['method'] == 'F' for row in diagnostics))

    def test_resource_interruption_after_task_resumes_same_units(self):
        from prepared_learning.nonlinear.runtime import OperationalLimitError
        with patch.object(self.api, '_campaign_guard', side_effect=[None, OperationalLimitError('fixture operational limit')]):
            with self.assertRaises(OperationalLimitError):
                self.run_fixture(diagnostics=False)
        before = [row for row in self.rows() if row['kind'] == 'loss']
        self.assertEqual(len(before), 11)
        result = self.run_fixture(diagnostics=False, resume=True)
        self.assertEqual(result['status'], 'completed')
        after = [row for row in self.rows() if row['kind'] == 'loss']
        self.assertEqual(len(after), 66)
        self.assertEqual([row for row in after if row['preparation'] == 0 and row['task'] == 0], before)

    def test_terminal_before_campaign_summary_recovered(self):
        self.run_fixture(diagnostics=False)
        (self.root/'campaign.json').unlink()
        result = self.run_fixture(diagnostics=False, resume=True)
        self.assertEqual(result['status'], 'completed')
        self.assertTrue((self.root/'campaign.json').is_file())

    def test_source_assets_survive_interrupted_family_preparation(self):
        from prepared_learning.nonlinear.runtime import OperationalLimitError
        from prepared_learning.nonlinear.meta import train_preparation, outer_gradients
        def gradients(procedure, *args, **kwargs):
            if procedure.method_id == 'F':
                raise FloatingPointError('fixture legitimate source divergence')
            return outer_gradients(procedure, *args, **kwargs)
        def train(method, *args, **kwargs):
            if method.method_id == 'B1':
                raise OperationalLimitError('fixture process interruption after failed F')
            return train_preparation(method, *args, **kwargs)
        with patch('prepared_learning.nonlinear.meta.train_preparation', side_effect=train), patch('prepared_learning.nonlinear.meta.outer_gradients', side_effect=gradients):
            with self.assertRaises(OperationalLimitError):
                self.run_fixture(diagnostics=False)
        result = self.run_fixture(diagnostics=False, resume=True)
        self.assertEqual(result['status'], 'failed')
        failures = [row for row in self.rows() if row['kind'] == 'loss' and row['method'] == 'F' and row['preparation'] == 0]
        self.assertEqual(len(failures), 3)
        self.assertTrue(all(row['loss_mse'] is None for row in failures))

    def test_failed_B1_source_does_not_prevent_paired_terminal_records(self):
        from prepared_learning.nonlinear.meta import outer_gradients
        from prepared_learning.nonlinear.store import read_json,safe_member
        def gradients(procedure,*args,**kwargs):
            if procedure.method_id=='B1':
                raise FloatingPointError('fixture legitimate B1 source divergence')
            return outer_gradients(procedure,*args,**kwargs)
        with patch('prepared_learning.nonlinear.meta.outer_gradients',side_effect=gradients):
            result = self.run_fixture(diagnostics=True)
        self.assertEqual(result['status'],'failed')
        rows = self.rows()
        self.assertEqual(sum(row['kind']=='loss' for row in rows),66)
        self.assertEqual(sum(row['kind']=='terminal' for row in rows),22)
        self.assertTrue(all(row['loss_mse'] is None for row in rows if row['kind']=='loss' and row['method']=='B1'))
        diagnostic = next(row for row in rows if row['kind']=='diagnostic' and row['status']=='completed')
        value = read_json(safe_member(self.root,diagnostic['artifact']['path']))
        self.assertEqual(value['effective_rates']['Z']['status'],'NOT_RUN')

    def test_invocation_resource_receipts_retained_across_resume(self):
        self.run_fixture(diagnostics=False, stop_after_preparations=1)
        result = self.run_fixture(diagnostics=False, resume=True)
        receipts = list((self.root/'receipts').glob('execution-*.json'))
        self.assertEqual(len(receipts), 2)
        records = [json.loads(path.read_text()) for path in receipts]
        self.assertEqual({row['status'] for row in records}, {'interrupted', 'completed'})
        self.assertTrue(all(row['elapsed_wall_ns'] > 0 and row['peak_rss_bytes'] > 0 and row['storage_bytes'] > 0 for row in records))
        self.assertGreater(result['costs']['paid_execution_wall_ns'], 0)

    def test_confirm_cli_rejects_unfrozen_before_execution(self):
        from prepared_learning.nonlinear.cli import main
        path = Path(self.temp.name)/'unchecked.json'
        path.write_text('{}')
        output = io.StringIO()
        with contextlib.redirect_stdout(output), patch.object(self.api, 'confirm') as execute:
            code = main(['confirm', '--manifest', str(path), '--output', str(self.root)])
        self.assertEqual(code, 2)
        self.assertIn('frozen', json.loads(output.getvalue())['message'].lower())
        execute.assert_not_called()

    def test_supplied_walltime_is_campaign_invocation_limit(self):
        from prepared_learning.nonlinear.config import OperationalEnvelope, TRAINED_IDS
        from prepared_learning.nonlinear.runtime import OperationalLimitError
        from prepared_learning.nonlinear.tuning import _draft_scientific_hash
        envelope = OperationalEnvelope(4*1024**3, 5*1024**3, 1, walltime_seconds=1e-9)
        spec = self.api._ExecutionSpec(self.config, self.methods, {name:self.methods[name] for name in TRAINED_IDS}, 'mechanism2026110302', Phase.MECHANISM, _draft_scientific_hash(), None, envelope, diagnostics=False)
        with patch.object(self.api, 'source_bank', side_effect=AssertionError('expired invocation generated source data')) as generate:
            with self.assertRaises(OperationalLimitError):
                self.api._run(spec, self.root, False)
            generate.assert_not_called()
