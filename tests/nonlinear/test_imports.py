"""Tests exercise the optional dependency and actual command boundary."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile


ROOT = Path(__file__).resolve().parents[2]


class ImportTests(unittest.TestCase):
    def test_independent_numpy_mechanism_report_without_torch(self):
        code = '''
import sys,runpy
class NoTorch:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise RuntimeError('reference depends on Torch')
sys.meta_path.insert(0, NoTorch())
runpy.run_module('checks.nonlinear_reference',run_name='__main__')
'''
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report['status'], 'pass')
        self.assertEqual(report['adversarial']['status'], 'pass')

    def test_lazy_import_without_torch(self):
        code = '''
import sys
class NoTorch:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise RuntimeError('eager Torch dependency')
sys.meta_path.insert(0, NoTorch())
import prepared_learning
import prepared_learning.nonlinear
from prepared_learning.nonlinear.config import StudyConfig
assert 'torch' not in sys.modules
'''
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_config_cli_json_success_and_missing_arguments(self):
        result = subprocess.run([sys.executable, '-m', 'prepared_learning.nonlinear', 'validate-config', '--config', str(ROOT/'configs/nonlinear_v1/explore.json')], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr+result.stdout)
        self.assertEqual(json.loads(result.stdout)['status'], 'valid')
        result = subprocess.run([sys.executable, '-m', 'prepared_learning.nonlinear', 'tune'], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(json.loads(result.stdout)['status'], 'error')

    def test_installed_import_outside_repository(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, '-c', 'from prepared_learning.nonlinear.config import StudyConfig; assert StudyConfig().inner_scalar_count == 320'], cwd=directory, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_built_wheel_ships_standalone_verifier(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable,'-m','pip','wheel','--no-deps','--no-build-isolation','--no-index','--wheel-dir',directory,str(ROOT)],cwd=directory,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            wheel = next(Path(directory).glob('*.whl'))
            with zipfile.ZipFile(wheel) as archive:
                members = [name for name in archive.namelist() if name.endswith('/share/plasticity-frontier/scripts/verify_nonlinear_results.py')]
                self.assertEqual(len(members),1,'installed CLI must ship its independent verifier')
                self.assertEqual(archive.read(members[0]),(ROOT/'scripts/verify_nonlinear_results.py').read_bytes())
