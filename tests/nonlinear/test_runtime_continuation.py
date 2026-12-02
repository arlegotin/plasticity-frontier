"""Recorded operational settings survive volatile available-memory telemetry."""
import importlib.util
import unittest
if importlib.util.find_spec('torch') is None:
    raise unittest.SkipTest('optional nonlinear dependency torch is absent')

from dataclasses import asdict, replace
from pathlib import Path
import tempfile
from unittest.mock import patch

from prepared_learning.nonlinear import planning, tuning
from prepared_learning.nonlinear.config import METHOD_IDS, OperationalEnvelope, Phase, StudyConfig
from prepared_learning.nonlinear.data import content_hash
from prepared_learning.nonlinear.store import _atomic_json, _hash_file


class RuntimeContinuationTests(unittest.TestCase):
    envelope = OperationalEnvelope(4*1024**3, None, 4, execution_microbatch=16)

    def runtime(self, *, peak=300*1024**2):
        return {'available_ram_bytes': 3*1024**3, 'free_disk_bytes': 20*1024**3,
                'logical_cpu_count': 4, 'affinity_cpu_count': 4, 'quota_cpu_count': None,
                'peak_rss_bytes': peak, 'torch': {'cpu_float64': True}}

    def selection(self, root):
        config = replace(StudyConfig(), phase=Phase.HPO, execution_microbatch=16)
        payload = {'phase': 'hpo', 'confirmatory': False, 'status': 'resolved',
                   'scientific_hash': tuning._draft_scientific_hash(), 'config': config.as_dict(),
                   'maximum_updates': 2000, 'methods': {}}
        for name in METHOD_IDS:
            method = tuning.default_method(name, config).as_dict()
            payload['methods'][name] = {'training_config': method, 'predictor_config': method}
        payload['selection_hash'] = content_hash(payload)
        path = root/'selection.json'
        _atomic_json(path, payload)
        return tuning.SelectionManifest(path, payload), config

    def test_recorded_ram_survives_available_memory_change(self):
        # Recomputing min(4GiB, available/2) would wrongly replace4GiB with1.5GiB.
        with patch.object(tuning, 'discover_runtime', return_value=self.runtime()):
            try:
                _, actual = tuning._stage_runtime(StudyConfig(), envelope=self.envelope)
            except (TypeError, ValueError) as error:
                self.fail(f'recorded operational envelope was not reusable: {error}')
        self.assertEqual(actual.ram_bytes, 4*1024**3)
        self.assertEqual(actual.execution_microbatch, 16)
        self.assertIsNone(actual.disk_bytes)

    def test_recorded_ram_still_rejects_excess_framework_memory(self):
        with patch.object(tuning, 'discover_runtime', return_value=self.runtime(peak=5*1024**3)):
            try:
                with self.assertRaisesRegex(ValueError, 'RAM|memory'):
                    tuning._stage_runtime(StudyConfig(), envelope=self.envelope)
            except TypeError as error:
                self.fail(f'recorded resource admission is unavailable: {error}')

    def test_hpo_resume_reuses_recorded_envelope(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selection, config = self.selection(root)
            calibration = root/'calibration.json'
            _atomic_json(calibration, {'confirmatory': False, 'status': 'completed',
                         'decision': {'action': 'launch_hpo'},
                         'forecast': {'admission': 'ADMITTED_WITHOUT_WALLTIME_CAP'},
                         'scientific_hash': selection.payload['scientific_hash']})
            context = {'config': replace(config, max_outer_updates=8000).as_dict(),
                       'scientific_hash': selection.payload['scientific_hash'],
                       'calibration_hash': _hash_file(calibration), 'envelope': asdict(self.envelope)}
            _atomic_json(root/'hpo-context.json', context)
            with patch.object(tuning, 'discover_runtime', return_value=self.runtime()):
                try:
                    result = tuning.tune(config, root, calibration=calibration, resume=True)
                except ValueError as error:
                    self.fail(f'unchanged HPO rejected after memory telemetry drift: {error}')
            self.assertEqual(result.as_dict(), selection.as_dict())

    def test_pilot_resume_reuses_recorded_envelope(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selected, source_config = self.selection(root)
            config = replace(source_config, phase=Phase.PILOT, max_outer_updates=2000,
                             target_tasks=128, preparations=None)
            context = {'selection_hash': selected.payload['selection_hash'],
                       'scientific_hash': selected.payload['scientific_hash'],
                       'source_config': config.as_dict(), 'envelope': asdict(self.envelope),
                       'base_root': 'variance-pilot2026110303',
                       'root': planning.pilot_root(selected.payload['selection_hash'], config.study_id),
                       'phase': 'pilot'}
            _atomic_json(root/'pilot-context.json', context)
            original = planning._publish_pilot(root/'pilot.json',
                {'phase': 'pilot', 'confirmatory': False, 'status': 'valid'})
            with patch.object(tuning, 'discover_runtime', return_value=self.runtime()):
                try:
                    result = planning.run_pilot(selected, root, resume=True)
                except ValueError as error:
                    self.fail(f'unchanged pilot rejected after memory telemetry drift: {error}')
            self.assertEqual(result.as_dict(), original.as_dict())

    def test_pilot_extension_preserves_recorded_resource_envelope(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selected, source_config = self.selection(root)
            config = replace(source_config, phase=Phase.PILOT, max_outer_updates=2000,
                             target_tasks=128, preparations=None)
            original = planning._publish_pilot(root/'pilot.json', {
                'phase': 'pilot', 'confirmatory': False, 'status': 'valid', 'task_count': 128,
                'selection_hash': selected.payload['selection_hash'],
                'scientific_hash': selected.payload['scientific_hash'],
                'selection_artifact': {'path': 'selection.json', 'sha256': _hash_file(selected.path)},
                'source_config': config.as_dict(), 'envelope': asdict(self.envelope),
                'preparation_records': [], 'initial_blocks': [], 'costs': {}})
            # No new target tasks at T128; the real extension still admits the
            # runtime, checks artifacts and publishes a child pilot manifest.
            with patch.object(tuning, 'discover_runtime', return_value=self.runtime()), \
                 patch.object(planning, '_load_pilot_rows', return_value=[]), \
                 patch.object(planning, 'variance_stability', return_value={}), \
                 patch.object(planning, 'publication_resource_profile', return_value={}):
                try:
                    result = planning.extend_pilot(original, 128)
                except ValueError as error:
                    self.fail(f'extension rejected only because free RAM changed: {error}')
            self.assertEqual(result.payload['envelope']['ram_bytes'], 4*1024**3)
            self.assertEqual(result.payload['previous_pilot_hash'], original.payload['pilot_hash'])
            self.assertEqual(result.payload['task_count'], 128)
