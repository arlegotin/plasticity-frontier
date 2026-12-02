"""Training tests exercise checkpoint policy and exact interrupted-state recovery."""
import importlib.util
import unittest
if importlib.util.find_spec('torch') is None:
    raise unittest.SkipTest('optional nonlinear dependency torch is absent')

from dataclasses import replace
import importlib
import itertools
import json
from pathlib import Path
import tempfile
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from prepared_learning.nonlinear.config import MethodConfig, OperationalEnvelope, Phase, StudyConfig
from prepared_learning.nonlinear.data import SourceBank, RngKey, content_hash, episode_ids, source_bank
from prepared_learning.nonlinear.store import EvidenceStore


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.api = importlib.import_module('prepared_learning.nonlinear.meta')
        self.assertTrue(hasattr(self.api, 'train_preparation'), 'checkpointed meta-training is not implemented')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.key = RngKey('mechanism2026110302', Phase.MECHANISM)
        self.config = StudyConfig(phase=Phase.FIXTURE, d=3, width=6, support_size=4, train_tasks=2, validation_tasks=2, train_queries=7, validation_queries=9, target_queries=7, logical_meta_batch=2, max_outer_updates=8, validation_every=2, checkpoint_every=2)
        self.bank = source_bank(self.config, self.key)
        self.method = MethodConfig('F', input_dimension=3, width=6, steps=5, outer_rate=3e-4, inner_rate=.01)
        self.envelope = OperationalEnvelope(4*1024**3, 1024**3, 1)

    def store(self, name, config=None):
        config = self.config if config is None else config
        identity = {'study_id': config.study_id, 'phase': config.phase.value, 'config_hash': content_hash(config.as_dict()), 'scientific_hash': '2'*64, 'protocol_hash': None, 'study_config': config.as_dict()}
        return EvidenceStore.create(Path(self.temp.name)/name, identity)

    def run_fit(self, store, maximum, bank=None, resume=None):
        return self.api.train_preparation(self.method, self.bank if bank is None else bank, self.key, maximum, store, self.envelope, resume)

    def test_validation_zero_and_every250(self):
        config = replace(self.config, validation_every=250, checkpoint_every=250, max_outer_updates=250)
        store = self.store('regular250', config)
        result = self.run_fit(store, 250)
        self.assertEqual(result.status, 'completed')
        self.assertEqual([row['update'] for row in result.validation_trajectory], [0, 250])
        self.assertEqual(result.updates_completed, 250)
        self.assertEqual(result.episode_presentations, 500)
        self.assertEqual(store.load_checkpoint(result.latest).metadata['update'], 250)

    def test_earliest_checkpoint_config_ties(self):
        def zero_episode(episode):
            return replace(episode, support=replace(episode.support, y=np.zeros_like(episode.support.y)), query_y=np.zeros_like(episode.query_y))
        bank = SourceBank(tuple(map(zero_episode, self.bank.train)), tuple(map(zero_episode, self.bank.validation)), self.bank.key)
        store = self.store('zero-ties')
        result = self.run_fit(store, 4, bank=bank)
        self.assertEqual(store.load_checkpoint(result.selected).metadata['update'], 0)
        self.assertEqual(result.selected_update, 0)
        self.assertEqual(result.selected_validation_mse, 0.)
        self.assertLess(self.api.checkpoint_sort_key(1., 0, 'b'), self.api.checkpoint_sort_key(1., 250, 'a'))
        self.assertLess(self.api.checkpoint_sort_key(1., 0, 'a'), self.api.checkpoint_sort_key(1., 0, 'b'))

    def test_every250_or60s_update_boundary(self):
        config = replace(self.config, validation_every=250, checkpoint_every=250)
        store = self.store('clock', config)
        with patch.object(self.api.time, 'monotonic', side_effect=itertools.count(0, 31)):
            result = self.run_fit(store, 5)
        updates = {json.loads(path.read_text())['descriptor']['metadata']['update'] for path in (store.path/'checkpoints').glob('*/manifest.json')}
        self.assertEqual(updates, {0, 2, 4, 5})
        self.assertEqual(result.updates_completed, 5)

    def test_resume_equals_uninterrupted(self):
        direct_store = self.store('direct')
        direct = self.run_fit(direct_store, 8)
        resumed_store = self.store('resumed')
        partial = self.run_fit(resumed_store, 4)
        resumed = self.run_fit(resumed_store, 8, resume=partial.latest)
        left = direct_store.load_checkpoint(direct.latest)
        right = resumed_store.load_checkpoint(resumed.latest)
        for name in left.arrays:
            np.testing.assert_array_equal(left.arrays[name], right.arrays[name])
        self.assertEqual(left.metadata['optimizer_step'], right.metadata['optimizer_step'])
        self.assertEqual([row['mean_noisy_query_mse'] for row in direct.validation_trajectory], [row['mean_noisy_query_mse'] for row in resumed.validation_trajectory])
        rows = [row for row in resumed_store.iter_rows() if row['kind'] == 'training_update']
        self.assertEqual(sorted(row['update'] for row in rows), list(range(1, 9)))

    def test_source_schedule_fixed_with_duplicates(self):
        store = self.store('schedule')
        result = self.run_fit(store, 4)
        rows = [row for row in store.iter_rows() if row['kind'] == 'training_update']
        for row in rows:
            expected = episode_ids(self.key, row['update']-1, 2, train_tasks=2)
            self.assertEqual(tuple(row['episode_ids']), expected)
        self.assertEqual(result.unique_source_labels, self.bank.unique_labels)
        self.assertEqual(result.episode_presentations, 8)

    def test_no_task_graph_in_records(self):
        store = self.store('finite-records')
        result = self.run_fit(store, 4)
        self.assertTrue(json.dumps(list(store.iter_rows()), allow_nan=False))
        checkpoint = store.load_checkpoint(result.latest)
        self.assertTrue(all(isinstance(value, np.ndarray) for value in checkpoint.arrays.values()))
        self.assertEqual(checkpoint.metadata['dtype'], 'float64')
        self.assertEqual(checkpoint.metadata['source_hash'], self.bank.source_hash)

    def test_nonfinite_terminal_no_fallback(self):
        bad = replace(self.bank.validation[0], query_y=np.full_like(self.bank.validation[0].query_y, 1e308))
        bank = SourceBank(self.bank.train, (bad, self.bank.validation[1]), self.bank.key)
        store = self.store('failure')
        result = self.run_fit(store, 4, bank=bank)
        self.assertEqual(result.status, 'failed')
        self.assertIsNone(result.selected)
        terminal = [row for row in store.iter_rows() if row['kind'] == 'terminal']
        self.assertEqual(terminal[0]['status'], 'failed')
        self.assertIn('nonfinite', terminal[0]['failure_reason'])

    def test_resume_rejects_changed_bank_or_method(self):
        store = self.store('identity')
        partial = self.run_fit(store, 2)
        changed = source_bank(self.config, replace(self.key, replicate=1))
        with self.assertRaises(ValueError):
            self.run_fit(store, 4, bank=changed, resume=partial.latest)
        with self.assertRaises(ValueError):
            self.api.train_preparation(replace(self.method, inner_rate=.1), self.bank, self.key, 4, store, self.envelope, partial.latest)

    def test_training_applies_declared_thread_and_determinism_policy(self):
        code = '''
import tempfile,torch
from pathlib import Path
from prepared_learning.nonlinear.config import MethodConfig,OperationalEnvelope,Phase,StudyConfig
from prepared_learning.nonlinear.data import RngKey,source_bank,content_hash
from prepared_learning.nonlinear.store import EvidenceStore
from prepared_learning.nonlinear.meta import train_preparation
torch.use_deterministic_algorithms(False)
config=StudyConfig(phase=Phase.FIXTURE,d=3,width=6,support_size=4,train_tasks=2,validation_tasks=2,train_queries=7,validation_queries=9,logical_meta_batch=2)
key=RngKey('mechanism2026110302',Phase.MECHANISM)
bank=source_bank(config,key)
with tempfile.TemporaryDirectory() as directory:
    identity={'study_id':config.study_id,'phase':'fixture','config_hash':content_hash(config.as_dict()),'scientific_hash':'2'*64,'protocol_hash':None,'study_config':config.as_dict()}
    store=EvidenceStore.create(Path(directory)/'run',identity)
    train_preparation(MethodConfig('F',input_dimension=3,width=6,inner_rate=.01,outer_rate=.0003),bank,key,0,store,OperationalEnvelope(4*1024**3,1024**3,1),None)
assert torch.get_num_threads()==1
assert torch.get_num_interop_threads()==1
assert torch.are_deterministic_algorithms_enabled()
'''
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)

    def test_preparation_time_includes_initialization_and_reports_state_bytes(self):
        from prepared_learning.nonlinear.baselines import get_method
        procedure = get_method('F')
        initialize = type(procedure).initialize
        clock = [0]
        def measured(instance, *args):
            clock[0] += 10000000
            return initialize(instance, *args)
        with patch.object(type(procedure), 'initialize', measured), patch.object(self.api.time, 'perf_counter_ns', side_effect=lambda: clock[0]):
            result = self.run_fit(self.store('initialization-cost'), 0)
        self.assertGreaterEqual(result.costs['end_to_end_wall_ns'], 10000000)
        self.assertEqual(result.costs['model_meta_bytes'], 21*8)
        self.assertEqual(result.costs['optimizer_bytes'], 0)
        self.assertGreater(result.costs['peak_rss_bytes'], 0)

    def test_resource_limit_checkpoint_is_interrupted_not_failed_method(self):
        store = self.store('ram-limit')
        result = self.api.train_preparation(self.method, self.bank, self.key, 4, store, replace(self.envelope, ram_bytes=1))
        self.assertEqual(result.status, 'interrupted')
        self.assertIsNotNone(result.latest)
        self.assertFalse(any(row['kind'] == 'terminal' and row['status'] == 'failed' for row in store.iter_rows()))
        resumed = self.run_fit(store, 4, resume=result.latest)
        self.assertEqual(resumed.status, 'completed')

    def test_progress_only_counts_resources_and_health(self):
        events = []
        self.api.train_preparation(self.method, self.bank, self.key, 4, self.store('progress'), self.envelope, progress=events.append)
        self.assertTrue(events)
        self.assertEqual(events[-1]['update'], 4)
        for event in events:
            self.assertTrue(set(event).isdisjoint({'loss', 'risk', 'validation', 'selected_score', 'winner', 'intervals'}))
