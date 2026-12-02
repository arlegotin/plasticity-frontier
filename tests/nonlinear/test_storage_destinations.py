"""Admission follows the output volume rather than an unrelated working folder."""
from dataclasses import asdict
import importlib
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from prepared_learning.nonlinear.config import OperationalEnvelope
from prepared_learning.nonlinear.data import content_hash


GiB = 1024**3


class StorageDestinationTests(unittest.TestCase):
    def test_plan_and_freeze_check_the_declared_confirmation_volume(self):
        runtime = importlib.import_module('prepared_learning.nonlinear.runtime')
        planning = importlib.import_module('prepared_learning.nonlinear.planning')
        source = importlib.import_module('tests.nonlinear.test_actual_storage').ActualStorageTests().pilot()
        envelope = OperationalEnvelope(4*GiB, None, 1)
        source.update(selected_T=128, envelope=asdict(envelope))
        source['pilot_hash'] = content_hash(source)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve();pilot_root = root/'source-volume';pilot_root.mkdir();target = root/'destination-volume'/'confirmation'
            pilot = planning.PilotManifest(pilot_root/'pilot.json', source)
            def available(path):
                return 200*GiB if Path(path).is_relative_to(root/'destination-volume') else GiB
            with patch.object(runtime, 'available_disk_bytes', side_effect=available), patch.object(runtime, 'peak_rss_bytes', return_value=100), patch.object(runtime.ResourceMonitor, '_disk_bytes', return_value=60*GiB):
                design = planning.plan_design(pilot, envelope, storage_path=target)
                self.assertEqual(design.payload['status'], 'PLANNED')
                self.assertEqual(design.payload['storage_destination'], str(target))
                admitted = planning.check_storage_admission(design, pilot_root, envelope, destination=target)
            self.assertEqual(admitted['status'], 'admitted')
            self.assertEqual(admitted['actual_free_disk_bytes'], 200*GiB)

    @unittest.skipUnless(importlib.util.find_spec('torch') is not None, 'optional nonlinear dependency torch is absent')
    def test_calibration_forecast_uses_its_output_filesystem(self):
        from prepared_learning.nonlinear.config import StudyConfig, TRAINED_IDS
        tuning = importlib.import_module('prepared_learning.nonlinear.tuning')
        runtime = importlib.import_module('prepared_learning.nonlinear.runtime')
        measurements = {m: {'outer_update_seconds': .001, 'task_seconds': .0001, 'peak_rss_bytes': 1000000, 'training_row_bytes': 8192} for m in TRAINED_IDS}
        def fit(method, maximum, *args, **kwargs):
            return {'method_id': method.method_id, 'status': 'completed', 'validation_trajectory': [{'update': 0, 'mean_noisy_query_mse': 1.1}, {'update': maximum, 'mean_noisy_query_mse': .9}], 'costs': {'training_wall_ns': maximum*1000000, 'validation_wall_ns': 1000, 'checkpoint_io_wall_ns': 1000}, 'updates_completed': maximum, 'checkpoint_storage_bytes': 1000, 'training_row_bytes': 8192, 'storage_bytes': 10000}
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory).resolve()/'actual-output'
            def available(path):
                return 30*GiB if Path(path).is_relative_to(destination) else GiB
            def discover(*, storage_path=None):
                return {'logical_cpu_count': 4, 'affinity_cpu_count': 4, 'quota_cpu_count': None, 'available_ram_bytes': 16*GiB, 'free_disk_bytes': available(Path.cwd() if storage_path is None else storage_path), 'peak_rss_bytes': 1000000, 'torch': {'cpu_float64': True}}
            with patch.object(tuning, 'discover_runtime', side_effect=discover), patch.object(runtime, 'available_disk_bytes', side_effect=available), patch.object(tuning, '_calibration_measurements', return_value={'status': 'valid', 'methods': measurements}), patch.object(tuning, '_fit_calibration_stage', side_effect=fit), patch.object(tuning, 'source_bank', return_value=None), patch.object(tuning, '_zero_validation_risk', return_value=1.04):
                ref = tuning.calibrate_runtime(StudyConfig(), destination)
                report = importlib.import_module('prepared_learning.nonlinear.store').read_json(destination/ref.path)
        self.assertEqual(report['forecast']['retained_training_row_bytes'], 7815168000)
        self.assertEqual(report['forecast']['admission'], 'ADMITTED_WITHOUT_WALLTIME_CAP')

    def test_confirmation_destination_is_checked_before_any_work(self):
        execution = importlib.import_module('prepared_learning.nonlinear.execution')
        runtime = importlib.import_module('prepared_learning.nonlinear.runtime')
        manifest = SimpleNamespace(payload={'envelope': asdict(OperationalEnvelope(4*GiB, None, 1)), 'storage_projection': {'required_additional_storage_bytes': 8*GiB}})
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)/'confirmation'
            with patch.object(runtime, 'available_disk_bytes', return_value=GiB):
                with self.assertRaises(runtime.OperationalLimitError):
                    execution._confirmation_storage_admission(manifest, target)
            self.assertFalse(target.exists())
            with patch.object(runtime, 'available_disk_bytes', return_value=30*GiB):
                admitted = execution._confirmation_storage_admission(manifest, target)
            self.assertEqual(admitted['required_remaining_bytes'], 8*GiB)
            self.assertEqual(admitted['actual_free_disk_bytes'], 30*GiB)

    def test_confirmation_resume_deducts_only_existing_owned_run_bytes(self):
        execution = importlib.import_module('prepared_learning.nonlinear.execution')
        runtime = importlib.import_module('prepared_learning.nonlinear.runtime')
        store_api = importlib.import_module('prepared_learning.nonlinear.store')
        identity = {'study_id': 'storage-fixture', 'phase': 'fixture', 'config_hash': '1'*64, 'scientific_hash': '2'*64, 'protocol_hash': None}
        manifest = SimpleNamespace(payload={'envelope': asdict(OperationalEnvelope(4*GiB, None, 1)), 'storage_projection': {'required_additional_storage_bytes': 10240}})
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)/'confirmation';store_api.EvidenceStore.create(target, identity)
            (target/'owned-existing-data').write_bytes(b'x'*4096)
            with patch.object(runtime, 'available_disk_bytes', return_value=7000):
                admitted = execution._confirmation_storage_admission(manifest, target, resume=True, identity=identity)
            self.assertLessEqual(admitted['required_remaining_bytes'], 7000)
            self.assertGreaterEqual(admitted['already_written_bytes'], 4096)

    def test_readonly_scope_volume_does_not_limit_a_spacious_destination(self):
        runtime = importlib.import_module('prepared_learning.nonlinear.runtime')
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory).resolve()/'source';source.mkdir();destination=Path(directory).resolve()/'destination';destination.mkdir()
            def available(path):
                return 30*GiB if Path(path).is_relative_to(destination) else 0
            with patch.object(runtime, 'available_disk_bytes', side_effect=available), patch.object(runtime, 'peak_rss_bytes', return_value=100):
                usage=runtime.ResourceMonitor(OperationalEnvelope(4*GiB,None,1),(source,destination),destination=destination).check()
        self.assertEqual(usage['free_disk_bytes'],30*GiB)


if __name__ == '__main__':
    unittest.main()
