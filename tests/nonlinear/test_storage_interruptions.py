"""Real storage exhaustion stays resumable and never becomes scientific failure."""
import contextlib
import errno
import importlib
import importlib.util
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from prepared_learning.nonlinear.store import EvidenceStore, TerminalRecord


class StorageInterruptionTests(unittest.TestCase):
    def fixture(self, directory):
        identity = {'study_id': 'storage-fixture', 'phase': 'fixture', 'config_hash': '1'*64, 'scientific_hash': '2'*64, 'protocol_hash': None}
        return EvidenceStore.create(Path(directory)/'store', identity), identity

    def test_full_index_creation_is_operational_and_same_store_resumes(self):
        store_api = importlib.import_module('prepared_learning.nonlinear.store')
        runtime = importlib.import_module('prepared_learning.nonlinear.runtime')
        with tempfile.TemporaryDirectory() as directory:
            store, identity = self.fixture(directory)
            with patch.object(store_api.tempfile, 'mkstemp', side_effect=OSError(errno.ENOSPC, 'filesystem is full')):
                with self.assertRaises(runtime.OperationalLimitError):
                    EvidenceStore.open(store.path, identity)
            resumed = EvidenceStore.open(store.path, identity)
            with resumed.append_session():
                resumed.commit_block('one-terminal', [TerminalRecord('storage-fixture', 'fixture', 0, 'B0', 'completed')], {})
            self.assertEqual(len(list(EvidenceStore.open(store.path, identity).iter_rows())), 1)

    def test_sqlite_full_is_operational_and_index_is_rebuilt(self):
        store_api = importlib.import_module('prepared_learning.nonlinear.store')
        runtime = importlib.import_module('prepared_learning.nonlinear.runtime')
        error = sqlite3.OperationalError('database or disk is full')
        error.sqlite_errorcode = sqlite3.SQLITE_FULL
        with tempfile.TemporaryDirectory() as directory:
            store, identity = self.fixture(directory)
            with patch.object(store_api.sqlite3, 'connect', side_effect=error):
                with self.assertRaises(runtime.OperationalLimitError):
                    EvidenceStore.open(store.path, identity)
            self.assertEqual(list(EvidenceStore.open(store.path, identity).iter_rows()), [])

    def test_cli_preserves_wrapped_exhaustion_and_sqlite_full(self):
        from prepared_learning.nonlinear.cli import main
        runtime = importlib.import_module('prepared_learning.nonlinear.runtime')
        def wrapped(*args):
            try:
                raise OSError(errno.EDQUOT, 'actual filesystem quota')
            except OSError as error:
                raise ValueError('wrapper from storage library') from error
        for failure in (wrapped, sqlite3.OperationalError('database or disk is full')):
            with tempfile.TemporaryDirectory() as directory, patch.object(runtime, 'doctor', side_effect=failure):
                stream = io.StringIO()
                with contextlib.redirect_stdout(stream):
                    result = main(['doctor', '--output', directory])
            self.assertEqual(result, 2)
            self.assertEqual(json.loads(stream.getvalue())['code'], 'LOCAL_RESOURCE_LIMIT')

    @unittest.skipUnless(importlib.util.find_spec('torch') is not None, 'optional nonlinear dependency torch is absent')
    def test_execution_quota_receipt_is_interrupted_and_same_units_resume(self):
        fixture = importlib.import_module('tests.nonlinear.test_execution').ExecutionTests()
        fixture.setUp()
        self.addCleanup(fixture.temp.cleanup)
        fixture.run_fixture(diagnostics=False, stop_after_preparations=1)
        before = [row for row in fixture.rows() if row['kind'] == 'loss']
        with patch.object(fixture.api, '_run_body', side_effect=OSError(errno.EDQUOT, 'actual destination quota')):
            with self.assertRaises(OSError):
                fixture.run_fixture(diagnostics=False, resume=True)
        receipts = [json.loads(path.read_text()) for path in (fixture.root/'receipts').glob('execution-*.json')]
        self.assertEqual([r['status'] for r in receipts], ['interrupted']*2)
        result = fixture.run_fixture(diagnostics=False, resume=True)
        self.assertEqual(result['status'], 'completed')
        losses = [row for row in fixture.rows() if row['kind'] == 'loss']
        self.assertEqual(len(losses), 66)
        self.assertEqual([row for row in losses if row['preparation'] == 0], before)
        self.assertTrue(all(row['status'] == 'completed' for row in losses))


if __name__ == '__main__':
    unittest.main()
