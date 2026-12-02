"""Fresh training, checkpoint predictions and arithmetic have distinct claims."""
import importlib.util
import unittest
if importlib.util.find_spec('torch') is None:
    raise unittest.SkipTest('optional nonlinear dependency torch is absent')

import importlib
from pathlib import Path
import tempfile
import contextlib
import io
import json
from unittest.mock import patch

from prepared_learning.nonlinear.config import METHOD_IDS,Phase,StudyConfig
from prepared_learning.nonlinear.execution import run_fixture
from prepared_learning.nonlinear.tuning import default_method


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.run_dir = cls.root/'original'
        config = StudyConfig(phase=Phase.FIXTURE,d=3,width=6,support_size=4,train_tasks=2,validation_tasks=2,train_queries=7,validation_queries=9,target_queries=11,logical_meta_batch=2,max_outer_updates=2,validation_every=2,checkpoint_every=2,preparations=3,target_tasks=17)
        methods = {name:default_method(name,config).as_dict() for name in METHOD_IDS}
        run_fixture(config,methods,cls.run_dir,diagnostics=False)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.api = importlib.import_module('prepared_learning.nonlinear.replay')
        self.output = self.root/self._testMethodName

    def test_three_replay_claim_levels(self):
        values = {mode:self.api.replay(self.run_dir,mode,'subset',self.output/mode).as_dict() for mode in ('arithmetic','checkpoint','retrain')}
        self.assertFalse(values['arithmetic']['training_rerun'])
        self.assertFalse(values['arithmetic']['predictions_recomputed'])
        self.assertFalse(values['checkpoint']['training_rerun'])
        self.assertTrue(values['checkpoint']['predictions_recomputed'])
        self.assertTrue(values['retrain']['training_rerun'])
        self.assertEqual(values['retrain']['fresh_method_preparations'],18)
        self.assertTrue(all(row['status']=='matched' and not row['confirmatory'] for row in values.values()))

    def test_subset_predetermined_not_favorable(self):
        result = self.api.replay(self.run_dir,'checkpoint','subset',self.output).as_dict()
        self.assertEqual(result['preparation_ids'],[0,1])
        self.assertEqual(result['task_ids'],list(range(16)))
        self.assertEqual(result['methods'],list(METHOD_IDS))
        self.assertEqual(result['compared_loss_units'],2*16*11)
        with self.assertRaises(ValueError):
            self.api.replay(self.run_dir,'checkpoint','favorable',self.output/'bad')

    def test_full_scope_implemented(self):
        result = self.api.replay(self.run_dir,'checkpoint','full',self.output).as_dict()
        self.assertEqual(result['compared_loss_units'],3*17*11)
        self.assertEqual(result['preparation_ids'],[0,1,2])

    def test_timings_remeasured_not_bitwise(self):
        result = self.api.replay(self.run_dir,'checkpoint','subset',self.output).as_dict()
        self.assertTrue(result['timings_remeasured'])
        self.assertFalse(result['bitwise_timing_comparison'])
        self.assertGreater(result['elapsed_wall_ns'],0)
        self.assertGreater(result['adaptation_wall_ns'],0)

    def test_checkpoint_does_not_retrain_and_retrain_does_not_load_original_meta(self):
        with patch('prepared_learning.nonlinear.meta.train_preparation',side_effect=AssertionError('checkpoint replay retrained')):
            value = self.api.replay(self.run_dir,'checkpoint','subset',self.output/'checkpoint').as_dict()
        self.assertEqual(value['status'],'matched')
        from prepared_learning.nonlinear.tuning import _meta_from_checkpoint
        def fresh_only(store,ref):
            if store.path.resolve().is_relative_to(self.run_dir):
                raise AssertionError('retrain loaded original learned weights')
            return _meta_from_checkpoint(store,ref)
        with patch('prepared_learning.nonlinear.tuning._meta_from_checkpoint',side_effect=fresh_only):
            value = self.api.replay(self.run_dir,'retrain','subset',self.output/'retrain').as_dict()
        self.assertEqual(value['status'],'matched')

    def test_incomplete_original_refused(self):
        import shutil
        changed = self.output/'incomplete'
        changed.parent.mkdir(parents=True,exist_ok=True)
        shutil.copytree(self.run_dir,changed)
        (changed/'terminal.json').unlink()
        with self.assertRaises(ValueError):
            self.api.replay(changed,'retrain','subset',self.output/'attempt')

    def test_replay_cli_preserves_claim_level(self):
        from prepared_learning.nonlinear.cli import main
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(['replay','--run',str(self.run_dir),'--mode','checkpoint','--scope','subset','--output',str(self.output)])
        self.assertEqual(code,0,output.getvalue())
        result = json.loads(output.getvalue())
        self.assertEqual(result['mode'],'checkpoint')
        self.assertFalse(result['training_rerun'])

    def test_checkpoint_replay_relocates_without_original_paths(self):
        import shutil
        relocated = self.output/'relocated'
        relocated.parent.mkdir(parents=True)
        shutil.copytree(self.run_dir,relocated)
        hidden = self.run_dir.with_name('original-unavailable')
        self.run_dir.rename(hidden)
        try:
            value = self.api.replay(relocated,'checkpoint','subset',self.output/'replay').as_dict()
        finally:
            hidden.rename(self.run_dir)
        self.assertEqual(value['status'],'matched')

    def test_interrupted_replay_resumes_committed_tasks(self):
        from prepared_learning.nonlinear.runtime import OperationalLimitError
        from prepared_learning.nonlinear.store import EvidenceStore,read_json
        with patch('prepared_learning.nonlinear.execution._campaign_guard',side_effect=OperationalLimitError('fixture replay invocation interrupted')):
            with self.assertRaises(OperationalLimitError):
                self.api.replay(self.run_dir,'checkpoint','subset',self.output)
        attempt = next(path for path in self.output.iterdir() if path.is_dir())
        store = EvidenceStore.open(attempt/'evaluation',read_json(attempt/'evaluation/identity.json'))
        before = list(store.iter_rows())
        self.assertEqual(len(before),11)
        value = self.api.replay(self.run_dir,'checkpoint','subset',attempt,resume=True).as_dict()
        self.assertEqual(value['status'],'matched')
        self.assertEqual(value['compared_loss_units'],352)
        rows = list(store.iter_rows())
        self.assertEqual([row for row in rows if row['kind']=='loss' and row['preparation']==0 and row['task']==0],before)

    def test_report_reads_actual_replay_level_and_scope(self):
        from prepared_learning.nonlinear import reporting
        self.api.replay(self.run_dir,'retrain','subset',self.output)
        evidence = reporting.replay_evidence(self.run_dir)
        self.assertEqual(evidence['training_replay_status'],'SUBSET_MATCHED')
        self.assertTrue(any(row['mode']=='retrain' and row['compared_loss_units']==352 for row in evidence['attempts']))

    def test_replay_ledger_relocates_with_its_artifacts(self):
        import shutil
        from prepared_learning.nonlinear import reporting
        source = self.output/'source'
        run = source/'run'
        source.mkdir(parents=True)
        shutil.copytree(self.run_dir,run)
        for path in (run/'receipts').glob('replay-summary-*.json'):
            path.unlink()  # Remove only summaries inherited from other test fixtures.
        self.api.replay(run,'checkpoint','subset',source/'replays')
        fresh = self.output/'relocated'
        shutil.copytree(source,fresh)
        source.rename(self.output/'unavailable')
        evidence = reporting.replay_evidence(fresh/'run')
        self.assertEqual(evidence['checkpoint_replay_status'],'SUBSET_MATCHED')
