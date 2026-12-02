"""Every method, missing diagnostic and cost limit stays visible in reports."""
import csv
import importlib
from pathlib import Path
import tempfile
import unittest
import contextlib
import io
import json

from prepared_learning.nonlinear.store import read_json
from tests.nonlinear.test_verifier import make_bundle


class ReportingTests(unittest.TestCase):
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
        self.output = self.root/self._testMethodName

    def test_report_all_methods_and_failures(self):
        artifact = self.api.report(self.bundle/'run',self.output)
        payload = read_json(self.output/artifact.path)
        directory = (self.output/artifact.path).parent
        with (directory/'risks.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows),11)
        self.assertEqual({row['method'] for row in rows},{'F',*(f'B{i}' for i in range(10))})
        self.assertTrue(all('failure_count' in row for row in rows))
        self.assertEqual(payload['verdict'],'EXPLORATORY_ONLY')
        self.assertEqual(payload['training_replay_status'],'NOT_RUN')
        with (directory/'contrasts.csv').open() as stream:
            contrasts = list(csv.DictReader(stream))
        self.assertEqual(len(contrasts),10)
        self.assertTrue(all(row['interval_units']=='noiseless_query_mse' for row in contrasts))

    def test_notrun_arms_visible_and_figures_have_csvs(self):
        artifact = self.api.report(self.bundle/'run',self.output)
        directory = (self.output/artifact.path).parent
        payload = read_json(self.output/artifact.path)
        self.assertEqual(payload['secondary_arms']['width8']['status'],'NOT_RUN')
        self.assertEqual(payload['secondary_arms']['width64']['status'],'NOT_RUN')
        self.assertEqual(payload['secondary_arms']['high_frequency_shift']['status'],'NOT_RUN')
        for name in ('k_risk','preparation_contrasts','risk_cost','drift_risk','saturation'):
            self.assertTrue((directory/(name+'.csv')).is_file())
            self.assertTrue((directory/(name+'.png')).is_file())
        with (directory/'drift_risk.csv').open() as stream:
            columns = set(csv.DictReader(stream).fieldnames)
        self.assertTrue({'c','eta','initial_weight_norm_squared_E0','kernel_trace','kernel_min_eigenvalue','kernel_max_eigenvalue','full_parameter_l2','feature_gram_relative_change'}<=columns)
        self.assertTrue((directory/'controls.csv').is_file())
        self.assertIn('NOT_RECORDED',(directory/'results.md').read_text())

    def test_cost_break_even_only_positive_savings(self):
        value = self.api.amortization(10.,1.,20.,.5)
        self.assertEqual(value['break_even_tasks'],20.)
        self.assertEqual(value['status'],'ACCURACY_COST_TRADEOFF')
        self.assertIsNone(self.api.amortization(10.,1.,20.,2.)['break_even_tasks'])
        self.assertEqual(self.api.amortization(10.,1.,20.,2.)['status'],'NO_TARGET_TIME_SAVINGS')

    def test_report_refuses_corrupted_primary_arithmetic(self):
        import json
        import shutil
        changed = self.root/'corrupt-report'
        shutil.copytree(self.bundle,changed)
        path = changed/'run/analysis.json'
        value = read_json(path)
        value['risks']['F']['mean']=0.
        path.write_text(json.dumps(value))
        with self.assertRaises(ValueError):
            self.api.report(changed/'run',self.output)

    def test_report_cli_writes_reviewable_artifact(self):
        from prepared_learning.nonlinear.cli import main
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(['report','--run',str(self.bundle/'run'),'--output',str(self.output)])
        self.assertEqual(code,0,output.getvalue())
        value = json.loads(output.getvalue())
        self.assertTrue(Path(value['artifact_path']).is_file())
        self.assertEqual(value['verdict'],'EXPLORATORY_ONLY')

    def test_failed_family_keeps_all_methods_without_completecase_risks(self):
        failed = self.root/'failed-family'
        failed.mkdir()
        make_bundle(failed,failed=True)
        artifact = self.api.report(failed/'run',self.output)
        value = read_json(self.output/artifact.path)
        self.assertEqual(value['status'],'incomplete')
        self.assertEqual(value['failures']['F'],1)
        self.assertEqual(len(value['risks']),11)
        self.assertTrue(all(row['mean'] is None for row in value['risks'].values()))
