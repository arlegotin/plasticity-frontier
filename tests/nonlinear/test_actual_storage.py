"""Storage policy uses actual capacity and keeps scientific design immutable."""
import contextlib
from dataclasses import asdict, replace
import errno
import importlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from prepared_learning.nonlinear.config import COMPARATOR_IDS, OperationalEnvelope


GiB = 1024**3


class ActualStorageTests(unittest.TestCase):
    def setUp(self):
        self.runtime = importlib.import_module('prepared_learning.nonlinear.runtime')
        self.planning = importlib.import_module('prepared_learning.nonlinear.planning')

    def pilot(self):
        block = {'preparations': 8, 'tasks_per_preparation': 128, 'comparators': {m: {'S2': .002, 'W': .002, 'raw_B': .002-.002/128, 'B': .002-.002/128, 'baseline_risk_mean': 1.} for m in COMPARATOR_IDS}}
        return {'schema_version': 1, 'phase': 'pilot', 'confirmatory': False, 'status': 'valid', 'initial_tasks': 128, 'task_count': 128, 'blocks': [block, block], 'h': {m: .01 for m in COMPARATOR_IDS}, 'selection_hash': '1'*64, 'numerical_risk_resolution': 1e-10, 'costs': {'preparation_seconds': 100., 'family_task_seconds': 1., 'preparation_storage_bytes': 64*1024**2, 'family_task_storage_bytes': 256*1024, 'peak_rss_bytes': 100000000}, 'storage_reservation': {'measured_retained_bytes': 60*GiB, 'retained_bytes': 60*GiB, 'replay_bytes': GiB, 'publication_fixed_bytes': GiB, 'publication_future_ratio': .5, 'inventory_bytes_per_preparation': 0, 'inventory_bytes_per_task': 0, 'diagnostic_bytes_per_preparation': 0}}

    def test_default_policy_does_not_turn_real_free_space_into_a_cap(self):
        runtime = {'logical_cpu_count': 8, 'affinity_cpu_count': 8, 'quota_cpu_count': None, 'available_ram_bytes': 12*GiB, 'free_disk_bytes': 6*GiB, 'peak_rss_bytes': 128*1024**2}
        envelope = self.runtime.resolve_envelope(runtime, {})
        self.assertIsNone(envelope.disk_bytes)
        with tempfile.TemporaryDirectory() as directory, patch.object(self.runtime, 'peak_rss_bytes', return_value=128*1024**2), patch.object(self.runtime.shutil, 'disk_usage', return_value=SimpleNamespace(free=2*GiB)):
            monitor = self.runtime.ResourceMonitor(envelope, (Path(directory),))
            with patch.object(monitor, '_disk_bytes', return_value=8*GiB):
                result = monitor.check(force=True)
        self.assertEqual(result['storage_bytes'], 8*GiB)
        self.assertEqual(result['free_disk_bytes'], 2*GiB)

    def test_real_exhaustion_remains_an_operational_interruption(self):
        envelope = OperationalEnvelope(4*GiB, None, 1)
        with tempfile.TemporaryDirectory() as directory, patch.object(self.runtime, 'peak_rss_bytes', return_value=100), patch.object(self.runtime.shutil, 'disk_usage', return_value=SimpleNamespace(free=0)):
            with self.assertRaises(self.runtime.OperationalLimitError):
                self.runtime.ResourceMonitor(envelope, (Path(directory),)).check(force=True)

    def test_plan_uses_additional_storage_without_charging_retained_twice(self):
        envelope = OperationalEnvelope(4*GiB, None, 1)
        design = self.planning.plan_design(self.pilot(), envelope, free_disk_bytes=40*GiB).as_dict()
        self.assertIn(design['status'], ('PILOT_EXTENSION_REQUIRED', 'PILOT_VARIANCE_ALLOWANCE_REQUIRED'))
        self.assertGreaterEqual(design['J'], 24)
        self.assertGreater(design['forecast_total_study_storage_bytes'], 60*GiB)
        # 40 GiB free less 1 GiB replay, 1 GiB publication, .5 GiB replay archive.
        self.assertEqual(design['available_confirmation_storage_bytes'], 37.5*GiB)
        self.assertEqual(design['storage_capacity']['free_disk_bytes'], 40*GiB)
        self.assertEqual(design['storage_capacity']['retained_bytes_already_on_disk'], 60*GiB)

    def test_genuine_remaining_capacity_shortage_is_reported(self):
        design = self.planning.plan_design(self.pilot(), OperationalEnvelope(4*GiB, None, 1), free_disk_bytes=1024).as_dict()
        self.assertEqual(design['status'], 'RESOURCE_INFEASIBLE_FOR_DECLARED_PRECISION')
        self.assertEqual(design['storage_capacity']['free_disk_bytes'], 1024)

    def test_saved_snapshot_reconstructs_independently_of_current_free_space(self):
        envelope = OperationalEnvelope(4*GiB, None, 1)
        original = self.planning.plan_design(self.pilot(), envelope, free_disk_bytes=40*GiB).as_dict()
        with patch.object(self.runtime.shutil, 'disk_usage', return_value=SimpleNamespace(free=1024)):
            repeated = self.planning.plan_design(self.pilot(), envelope, free_disk_bytes=original['storage_capacity']['free_disk_bytes']).as_dict()
        self.assertEqual(repeated, original)

    def test_prefreeze_rechecks_real_remaining_space_without_mutating_design(self):
        envelope = OperationalEnvelope(4*GiB, None, 1)
        design = self.planning.plan_design(self.pilot(), envelope, free_disk_bytes=40*GiB)
        before = design.as_dict()
        with tempfile.TemporaryDirectory() as directory, patch.object(self.runtime, 'peak_rss_bytes', return_value=100), patch.object(self.runtime.ResourceMonitor, '_disk_bytes', return_value=60*GiB):
            with patch.object(self.runtime.shutil, 'disk_usage', return_value=SimpleNamespace(free=40*GiB)):
                self.assertEqual(self.planning.check_storage_admission(design, Path(directory), envelope)['status'], 'admitted')
            with patch.object(self.runtime.shutil, 'disk_usage', return_value=SimpleNamespace(free=1024)):
                with self.assertRaisesRegex(ValueError, 'available|remaining|space'):
                    self.planning.check_storage_admission(design, Path(directory), envelope)
        self.assertEqual(design.as_dict(), before)

    def test_disk_full_and_filesystem_quota_errors_get_resource_classification(self):
        from prepared_learning.nonlinear.cli import main
        for code in (errno.ENOSPC, errno.EDQUOT):
            with tempfile.TemporaryDirectory() as directory, patch.object(self.runtime, 'doctor', side_effect=OSError(code, 'actual filesystem constraint')):
                stream = io.StringIO()
                with contextlib.redirect_stdout(stream):
                    exit_code = main(['doctor', '--output', directory])
            self.assertEqual(exit_code, 2)
            self.assertEqual(json.loads(stream.getvalue())['code'], 'LOCAL_RESOURCE_LIMIT')

    def test_frozen_admission_reuses_saved_capacity_after_space_is_consumed(self):
        fixture = importlib.import_module('tests.nonlinear.test_protocol').ProtocolTests()
        fixture.setUp()
        self.addCleanup(fixture.temp.cleanup)
        from prepared_learning.nonlinear.config import TRAINED_IDS, Phase, StudyConfig
        from prepared_learning.nonlinear.data import content_hash
        from prepared_learning.nonlinear.store import _atomic_json
        envelope = OperationalEnvelope(4*GiB, None, 1)
        payload = dict(self.pilot(), selected_T=128, envelope=asdict(envelope))
        payload['pilot_hash'] = content_hash(payload)
        pilot = self.planning.PilotManifest(fixture.root/'pilot.json', payload)
        design = self.planning.plan_design(pilot, envelope, free_disk_bytes=200*GiB)
        self.assertEqual(design.payload['status'], 'PLANNED')
        methods = fixture.family()
        selected = {'selection_hash': payload['selection_hash'], 'methods': {m: {'predictor_config': config, 'training_config': config} for m, config in methods.items()}}
        manifest = fixture.manifest(study_config=StudyConfig(phase=Phase.CONFIRM, preparations=design.payload['J'], target_tasks=128).as_dict(), gate_evidence={m: {'path': 'pilot.json'} for m in fixture.api.REQUIRED_GATES}, selection_hash=payload['selection_hash'], pilot_hash=payload['pilot_hash'], preparation_methods={m: methods[m] for m in TRAINED_IDS}, envelope=asdict(envelope), storage_capacity=design.as_dict()['storage_capacity'])
        _atomic_json(manifest.path, manifest.as_dict())
        # Expensive evidence validation is isolated; source Git/file checks and
        # the real precision planner remain active. No protected capability exists.
        with patch.object(fixture.api, '_admit_gates', return_value={'selection': selected, 'pilot': pilot.as_dict()}), patch.object(fixture.api, 'scientific_paths', return_value=tuple(Path(name) for name in fixture.files)), patch.object(self.runtime.shutil, 'disk_usage', return_value=SimpleNamespace(free=1024)):
            fixture.api._validate_frozen_admission(manifest, fixture.root)
        self.assertEqual(manifest.payload['study_config']['preparations'], design.payload['J'])

    def test_uncapped_confirmation_requires_its_recorded_capacity_snapshot(self):
        fixture = importlib.import_module('tests.nonlinear.test_protocol').ProtocolTests()
        fixture.setUp()
        self.addCleanup(fixture.temp.cleanup)
        from prepared_learning.nonlinear.data import content_hash
        payload = fixture.manifest().as_dict()
        payload.pop('protocol_hash')
        payload.update(campaign_role='confirmation', envelope=asdict(OperationalEnvelope(4*GiB, None, 1)), inference={'unit': 'independent_preparation', 'contrast': '0.98*R_b-R_F', 'C': 10, 'alpha': .05, 'loss_units': 'noiseless_query_mse'}, replay_tolerances=fixture.api.replay_tolerances())
        payload['protocol_hash'] = content_hash(payload)
        with self.assertRaisesRegex(ValueError, 'snapshot|capacity'):
            fixture.api.FrozenManifest(fixture.root/'confirmation.json', payload)


if __name__ == '__main__':
    unittest.main()
