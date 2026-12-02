"""Exported evidence must verify after its original paths disappear."""
import importlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
import json

from tests.nonlinear.test_verifier import make_bundle, SCRIPT


class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.bundle = cls.root/'fixture'
        cls.bundle.mkdir()
        make_bundle(cls.bundle)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.api = importlib.import_module('prepared_learning.nonlinear.reporting')

    def test_export_relocates_without_original_paths(self):
        source = self.root/'relocation-source'
        shutil.copytree(self.bundle,source)
        output = self.root/'export'
        artifact = self.api.export_bundle(source/'run',output)
        archive = output/artifact.path
        shutil.rmtree(source)
        fresh = self.root/'fresh'
        fresh.mkdir()
        relocated = fresh/'evidence.zip'
        shutil.copy2(archive,relocated)
        result = subprocess.run([sys.executable,str(SCRIPT),'--run',str(relocated)],cwd=fresh,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        with zipfile.ZipFile(relocated) as package:
            self.assertIn('bundle.json',package.namelist())
            self.assertIn('run/analysis.json',package.namelist())

    def test_missing_member_or_path_symlink_escape_rejected(self):
        source = self.root/'escape-source'
        shutil.copytree(self.bundle,source)
        external = self.root/'external.json'
        external.write_text('{}')
        (source/'run/escape.json').symlink_to(external)
        with self.assertRaises(ValueError):
            self.api.export_bundle(source/'run',self.root/'escape-output')

    def test_required_external_replay_reference_rejected(self):
        source = self.root/'external-replay-source'
        shutil.copytree(self.bundle,source)
        receipt = {'result_ref':{'base':'external','path':str(self.root/'missing/replay.json'),'sha256':'a'*64,'bytes':1},'result':{'mode':'retrain','status':'matched'}}
        (source/'run/receipts/replay-summary-fixture.json').write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError,'external|replay|portable'):
            self.api.export_bundle(source/'run',self.root/'external-replay-output')
