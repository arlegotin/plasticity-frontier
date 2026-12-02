"""Bounded evidence reads and campaign index lifetime; no timing thresholds."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from prepared_learning.nonlinear.store import EvidenceStore, LossRow


IDENTITY = {'study_id': 'index-fixture', 'phase': 'fixture', 'config_hash': '1'*64, 'scientific_hash': '2'*64, 'protocol_hash': None}


def loss(preparation, task=0, method='F', value=1.25):
    return LossRow('index-fixture', 'fixture', preparation, task, method, 5,
                   'completed', value, 256, '3'*64, '4'*64, '5'*64, None,
                   '1'*64, None, '2'*64)


class IndexedStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/'store'
        self.store = EvidenceStore.create(self.path, IDENTITY)
        with self.store.append_session():
            self.cold = self.store.commit_block('cold', [loss(0)], {})
            self.store.commit_block('mixed', [loss(0, 1), loss(1, method='B0', value=2.5)], {})
            self.store.commit_block('selected', [loss(1, value=3.5)], {})

    def selected(self, store, preparation):
        try:
            return list(store.iter_rows(preparation=preparation))
        except TypeError as error:
            self.fail('bounded preparation reads are required: '+str(error))

    def test_preparation_reads_validate_only_selected_blocks_in_a_session(self):
        # Losing the preparation lookup would reopen the unrelated cold block.
        with self.store.append_session():
            original = self.store._verify_block
            visited = []
            def verify(receipt):
                visited.append(receipt['unit_id'])
                return original(receipt)
            with patch.object(self.store, '_verify_block', side_effect=verify):
                rows = self.selected(self.store, 1)
        self.assertEqual(sorted((r['method'], r['loss_mse']) for r in rows), [('B0', 2.5), ('F', 3.5)])
        self.assertEqual(set(visited), {'mixed', 'selected'})
        self.assertEqual(len(visited), 2)

    def test_new_commits_update_the_preparation_lookup_and_resume_rebuilds_it(self):
        with self.store.append_session():
            self.selected(self.store, 1)
            self.store.commit_block('next', [loss(1, 1, value=4.5), loss(2, value=5.5)], {})
            self.assertEqual(sorted(r['loss_mse'] for r in self.selected(self.store, 1)), [2.5, 3.5, 4.5])
            self.assertEqual([r['loss_mse'] for r in self.selected(self.store, 2)], [5.5])
        resumed = EvidenceStore.open(self.path, IDENTITY)
        self.assertEqual(sorted(r['loss_mse'] for r in self.selected(resumed, 1)), [2.5, 3.5, 4.5])
        with self.assertRaises(ValueError):
            resumed.commit_block('duplicate', [loss(1, 1, value=4.5)], {})

    def test_full_reader_and_reopened_scope_still_reject_cold_corruption(self):
        import json
        from prepared_learning.nonlinear.store import safe_member
        journal = json.loads((self.path/self.cold.path).read_text())
        records = safe_member(self.path, 'blocks/'+journal['block']+'/records.json')
        with self.store.append_session():
            self.assertEqual(len(self.selected(self.store, 1)), 2)
            records.write_text('[]')
            with self.assertRaises(ValueError):
                list(self.store.iter_rows())
        with self.assertRaises(ValueError):
            self.selected(self.store, 1)


@unittest.skipUnless(importlib.util.find_spec('torch') is not None, 'optional nonlinear dependency torch is absent')
class CampaignSessionTests(unittest.TestCase):
    def test_complete_campaign_builds_its_global_index_once(self):
        # Moving the append session into individual preparations reintroduces
        # repeated full-journal admission, even if the returned losses agree.
        from tests.nonlinear.test_execution import ExecutionTests
        fixture = ExecutionTests()
        fixture.setUp()
        self.addCleanup(fixture.temp.cleanup)
        original = EvidenceStore._check_identity
        admissions = []
        def check(store):
            if store.path == fixture.root.resolve():
                admissions.append(store.path)
            return original(store)
        with patch.object(EvidenceStore, '_check_identity', check):
            result = fixture.run_fixture(diagnostics=False)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['health']['completed_loss_units'], 66)
        self.assertEqual(len(admissions), 1, 'one campaign admission must cover all preparations and finalization')


class MonitorScanTests(unittest.TestCase):
    def test_nullable_policy_keeps_live_space_checks_without_repeated_tree_walks(self):
        from prepared_learning.nonlinear import runtime
        from prepared_learning.nonlinear.config import OperationalEnvelope
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            file = root/'bytes'
            file.write_bytes(b'a'*64)
            clock = [0]
            monitor = runtime.ResourceMonitor(OperationalEnvelope(4*1024**3, None, 1), (root,))
            with patch.object(runtime.time, 'perf_counter_ns', side_effect=lambda: clock[0]), patch.object(runtime, 'available_disk_bytes', side_effect=[1000000, 1000000, 0]):
                self.assertEqual(monitor.check()['storage_bytes'], 64)
                file.write_bytes(b'b'*96)
                clock[0] = 120*10**9
                result = monitor.check()
                self.assertEqual(result['storage_bytes'], 64, 'no periodic logical scan without an external quota')
                with self.assertRaises(runtime.OperationalLimitError):
                    monitor.check()
            self.assertEqual(monitor.check(force=True)['storage_bytes'], 96)

    def test_slow_explicit_quota_scan_schedules_from_completion(self):
        from prepared_learning.nonlinear import runtime
        from prepared_learning.nonlinear.config import OperationalEnvelope
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'bytes').write_bytes(b'a'*64)
            clock = [0]
            class SlowMonitor(runtime.ResourceMonitor):
                scans = 0
                def _disk_bytes(self):
                    self.scans += 1
                    value = super()._disk_bytes()
                    clock[0] += 120*10**9
                    return value
            monitor = SlowMonitor(OperationalEnvelope(4*1024**3, 1000000, 1), (root,))
            with patch.object(runtime.time, 'perf_counter_ns', side_effect=lambda: clock[0]):
                result = monitor.check()
                self.assertEqual(result['storage_scan_monotonic'], 120.)
                monitor.check()
                self.assertEqual(monitor.scans, 1, 'a slow scan must not immediately trigger another scan')
                clock[0] += 60*10**9
                monitor.check()
                self.assertEqual(monitor.scans, 2)


class AmendmentIdentityTests(unittest.TestCase):
    def test_amendment_edits_change_the_scientific_content_identity(self):
        # An external binding amendment must not be editable without invalidating
        # the scientific identity that protects configuration and conclusions.
        from prepared_learning.nonlinear.protocol import scientific_manifest, scientific_paths
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            document = root/'docs/superpowers/specs/2026-11-04-nonlinear-storage-index-amendment.md'
            document.parent.mkdir(parents=True)
            document.write_text('initial declared storage policy\n')
            first = scientific_manifest(root, scientific_paths(root))['content_hash']
            document.write_text('amended declared storage policy\n')
            second = scientific_manifest(root, scientific_paths(root))['content_hash']
        self.assertNotEqual(first, second, 'binding nonlinear amendments must participate in the source identity')


if __name__ == '__main__':
    unittest.main()
