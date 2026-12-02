"""Crash, corruption and uniqueness tests for independent nonlinear evidence."""
import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np


IDENTITY = {'study_id': 'fixture', 'phase': 'fixture', 'config_hash': '1'*64, 'scientific_hash': '2'*64, 'protocol_hash': None}


class StoreTests(unittest.TestCase):
    def setUp(self):
        try:
            self.api = importlib.import_module('prepared_learning.nonlinear.store')
        except ModuleNotFoundError:
            self.fail('nonlinear atomic evidence store is not implemented')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/'run'

    def row(self, **changes):
        fields = dict(study_id='fixture', phase='fixture', preparation=0, task=0, method='F', step=5, status='completed', loss_mse=1.25, query_count=256, support_hash='3'*64, query_hash='4'*64, initializer_hash='5'*64, checkpoint_hash=None, config_hash='1'*64, protocol_hash=None, scientific_hash='2'*64)
        fields.update(changes)
        return self.api.LossRow(**fields)

    def test_atomic_crashes_at_each_publication_boundary(self):
        for boundary in ('payload', 'block', 'journal_before', 'journal_after'):
            path = Path(self.temp.name)/boundary
            store = self.api.EvidenceStore.create(path, IDENTITY)
            original_write = self.api._write_bytes
            original_replace = self.api.os.replace
            original_sync = self.api._fsync_directory
            def write(path, data):
                if boundary == 'payload' and Path(path).name == 'records.json':
                    raise OSError('simulated payload interruption')
                return original_write(path, data)
            def rename(source, destination):
                parent = Path(destination).parent.name
                if (boundary == 'block' and parent == 'blocks') or (boundary == 'journal_before' and parent == 'journal'):
                    raise OSError('simulated publication interruption')
                return original_replace(source, destination)
            def sync(path):
                if boundary == 'journal_after' and Path(path).name == 'journal':
                    raise OSError('simulated post-commit interruption')
                return original_sync(path)
            with patch.object(self.api, '_write_bytes', side_effect=write), patch.object(self.api.os, 'replace', side_effect=rename), patch.object(self.api, '_fsync_directory', side_effect=sync):
                with self.assertRaises(OSError):
                    store.commit_block('task0', [self.row()], {})
            resumed = self.api.EvidenceStore.open(path, IDENTITY)
            committed = list(resumed.iter_rows())
            self.assertEqual(len(committed), int(boundary == 'journal_after'))
            if not committed:
                resumed.commit_block('task0', [self.row()], {})
            else:
                with self.assertRaises(ValueError):
                    resumed.commit_block('task0', [self.row()], {})
            self.assertEqual(len(list(resumed.iter_rows())), 1)

    def test_duplicate_units_and_methods_rejected(self):
        store = self.api.EvidenceStore.create(self.path, IDENTITY)
        store.commit_block('task0', [self.row()], {})
        with self.assertRaises(ValueError):
            store.commit_block('task0-again', [self.row()], {})
        with self.assertRaises(ValueError):
            store.commit_block('duplicate-in-block', [self.row(task=1), self.row(task=1)], {})
        self.assertEqual(len(list(store.iter_rows())), 1)

    def test_partial_block_uncommitted(self):
        store = self.api.EvidenceStore.create(self.path, IDENTITY)
        partial = self.path/'blocks'/'.pending-abandoned'
        partial.mkdir()
        (partial/'records.json').write_text('[partial')
        resumed = self.api.EvidenceStore.open(self.path, IDENTITY)
        self.assertEqual(list(resumed.iter_rows()), [])
        resumed.commit_block('task0', [self.row()], {})

    def test_checksum_corruption_rejected(self):
        store = self.api.EvidenceStore.create(self.path, IDENTITY)
        store.commit_block('task0', [self.row()], {'probe': np.arange(4.)})
        array = next((self.path/'blocks').glob('*/assets/*.npy'))
        array.write_bytes(b'corrupt')
        with self.assertRaises(ValueError):
            self.api.EvidenceStore.open(self.path, IDENTITY)

    def test_no_object_or_nonfinite_records(self):
        store = self.api.EvidenceStore.create(self.path, IDENTITY)
        for value in (float('nan'), float('inf'), -1.):
            with self.assertRaises(ValueError):
                self.row(loss_mse=value)
        with self.assertRaises(ValueError):
            store.commit_block('unsafe', [self.row()], {'object': np.array([object()], dtype=object)})
        with self.assertRaises(ValueError):
            self.row(status='completed', loss_mse=None)
        with self.assertRaises(ValueError):
            self.row(status='failed', loss_mse=None)
        failure = self.row(status='failed', loss_mse=None, failure_reason='algorithm divergence')
        store.commit_block('failure', [failure], {})
        self.assertIsNone(next(store.iter_rows())['loss_mse'])

    def test_checkpoint_separate_from_loss_rows(self):
        store = self.api.EvidenceStore.create(self.path, IDENTITY)
        metadata = {'method_id': 'F', 'update': 250, 'dtype': 'float64', 'key_policy': 'v1', 'source_hash': '6'*64, 'config_hash': '1'*64, 'scientific_hash': '2'*64, 'protocol_hash': None}
        arrays = {'model.U': np.arange(12.).reshape(3, 4), 'optimizer.m.U': np.zeros((3, 4)), 'episode_schedule': np.arange(16, dtype=np.int64)}
        ref = store.save_checkpoint(self.api.Checkpoint(metadata, arrays))
        restored = store.load_checkpoint(ref)
        np.testing.assert_array_equal(restored.arrays['model.U'], arrays['model.U'])
        np.testing.assert_array_equal(restored.arrays['episode_schedule'], arrays['episode_schedule'])
        self.assertEqual(restored.metadata['update'], 250)
        self.assertEqual(list(store.iter_rows()), [])
        store.commit_block('task0', [self.row(checkpoint_hash=ref.sha256)], {})
        self.assertNotIn('arrays', next(store.iter_rows()))

    def test_busy_writer_fails_cleanly(self):
        store = self.api.EvidenceStore.create(self.path, IDENTITY)
        other = self.api.EvidenceStore.open(self.path, IDENTITY)
        with store.append_session():
            with self.assertRaisesRegex(ValueError, 'busy'):
                other.commit_block('task0', [self.row()], {})

    def test_finalize_is_immutable_and_identity_checked(self):
        store = self.api.EvidenceStore.create(self.path, IDENTITY)
        store.commit_block('task0', [self.row()], {})
        store.finalize('completed')
        with self.assertRaises(ValueError):
            store.commit_block('late', [self.row(task=1)], {})
        with self.assertRaises(ValueError):
            store.finalize('failed')
        with self.assertRaises(ValueError):
            self.api.EvidenceStore.open(self.path, dict(IDENTITY, config_hash='9'*64))

    def test_terminal_status_corruption_rejected(self):
        store = self.api.EvidenceStore.create(self.path, IDENTITY)
        store.finalize('completed')
        path = self.path/'terminal.json'
        terminal = json.loads(path.read_text())
        terminal['status'] = 'failed'
        path.write_text(json.dumps(terminal))
        with self.assertRaises(ValueError):
            self.api.EvidenceStore.open(self.path, IDENTITY)

    def test_checkpoint_directory_content_identity_rejected(self):
        store = self.api.EvidenceStore.create(self.path, IDENTITY)
        metadata = {'method_id': 'F', 'update': 0, 'dtype': 'float64', 'key_policy': 'v1', 'source_hash': '6'*64, 'config_hash': '1'*64, 'scientific_hash': '2'*64, 'protocol_hash': None}
        checkpoint = self.api.Checkpoint(metadata, {'model.U': np.ones((2, 3))})
        ref = store.save_checkpoint(checkpoint)
        path = self.path/ref.path
        manifest = json.loads(path.read_text())
        manifest['descriptor']['metadata']['update'] = 1
        path.write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            store.save_checkpoint(checkpoint)
