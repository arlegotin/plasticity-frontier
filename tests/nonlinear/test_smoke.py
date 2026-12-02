"""Actual primary-shape exercise, with explicitly exploratory evidence."""
import importlib.util
import unittest
if importlib.util.find_spec('torch') is None:
    raise unittest.SkipTest('optional nonlinear dependency torch is absent')

import contextlib
import importlib
import io
import json
from pathlib import Path
import tempfile

from prepared_learning.nonlinear.cli import main
from prepared_learning.nonlinear.config import METHOD_IDS, Phase, StudyConfig, load_config
from prepared_learning.nonlinear.store import read_json


class SmokeTests(unittest.TestCase):
    def test_smoke_all_methods_2_then5_primary_shape(self):
        api = importlib.import_module('prepared_learning.nonlinear.tuning')
        config = load_config(Path('configs/nonlinear_v1/smoke.json'))
        with tempfile.TemporaryDirectory() as directory:
            ref = api.run_smoke(config, Path(directory))
            payload = read_json(Path(directory)/ref.path)
            self.assertEqual(payload['status'], 'completed')
            self.assertFalse(payload['confirmatory'])
            self.assertEqual(payload['dimensions'], {'d': 8, 'width': 32, 'support_size': 16, 'inner_coordinates': 320})
            self.assertEqual(set(payload['methods']), set(METHOD_IDS))
            for name, result in payload['methods'].items():
                self.assertEqual(result['steps_exercised'], [2, 5])
                self.assertEqual(len(result['loss_rows']), 16)
                self.assertTrue(all(row['phase'] == 'smoke' for row in result['loss_rows']))
                if name not in ('B0', 'B8'):
                    self.assertEqual(result['training']['updates_completed'], 20)

    def test_smoke_never_confirmatory(self):
        api = importlib.import_module('prepared_learning.nonlinear.tuning')
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                api.run_smoke(StudyConfig(phase=Phase.CONFIRM, preparations=24), Path(directory))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(['smoke'])
        self.assertNotEqual(code, 0)
        self.assertEqual(json.loads(output.getvalue())['status'], 'error')

    def test_mechanism_cli_actual_json_path(self):
        with tempfile.TemporaryDirectory() as directory:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = main(['check-mechanism', '--output', directory])
            self.assertEqual(code, 0, output.getvalue())
            payload = json.loads(output.getvalue())
            self.assertEqual(payload['status'], 'completed')
            self.assertTrue(Path(payload['artifact_path']).is_file())
            self.assertFalse(payload['confirmatory'])
