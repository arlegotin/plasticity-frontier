"""Preparation-level inference fixtures with independent expected arithmetic."""
import importlib
from pathlib import Path
import tempfile
import unittest
import tracemalloc

import numpy as np
from scipy.stats import t

from prepared_learning.nonlinear.data import content_hash
from prepared_learning.nonlinear.protocol import FrozenManifest
from tests.nonlinear.analysis_fixtures import arithmetic_fixture


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.manifest, cls.rows, cls.terminals = arithmetic_fixture(cls.temp.name)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.api = importlib.import_module('prepared_learning.nonlinear.analysis')

    def result(self, rows=None, manifest=None, terminals=None):
        return self.api.analyze(manifest or self.manifest, iter(self.rows if rows is None else rows), self.terminals if terminals is None else terminals).as_dict()

    def test_J_not_JT_or_queries(self):
        result = self.result()
        self.assertEqual((result['J'],result['T'],result['df']), (24,128,23))
        expected = .98*(.825+.003*np.arange(24))-(.425+.002*np.arange(24))
        interval = result['contrasts']['B1']
        self.assertAlmostEqual(interval['standard_error'], np.std(expected,ddof=1)/np.sqrt(24), places=14)
        self.assertEqual(result['inference_unit'], 'independent_preparation')

    def test_D_sign_098_and_C10_student(self):
        result = self.result()
        expected = .98*(.825+.003*np.arange(24))-(.425+.002*np.arange(24))
        self.assertAlmostEqual(result['critical_value'],t.ppf(1-.05/(2*10),23),places=13)
        self.assertAlmostEqual(result['contrasts']['B1']['mean_margin'],np.mean(expected),places=14)
        self.assertEqual(len(result['risks']),11)
        self.assertEqual(len(result['contrasts']),10)

    def test_absolute_margin_not_percent_interval(self):
        contrast = self.result()['contrasts']['B1']
        self.assertEqual(contrast['interval_units'],'noiseless_query_mse')
        self.assertAlmostEqual(contrast['upper']-contrast['lower'],2*contrast['halfwidth'],places=14)

    def test_meanrisk_ratio_not_mean_task_percent(self):
        result = self.result()
        F = .425+.002*np.arange(24)
        baseline = .825+.003*np.arange(24)
        expected = 1-np.mean(F)/np.mean(baseline)
        self.assertAlmostEqual(result['contrasts']['B1']['descriptive_relative_reduction'],expected,places=14)
        self.assertNotAlmostEqual(expected,np.mean(1-F/baseline),places=7)

    def test_any_uppernegative_rules_out(self):
        rows = [dict(row,loss_mse=2.) if row['method']=='F' else row for row in self.rows]
        result = self.result(rows)
        self.assertEqual(result['statistical_verdict'],'PRIMARY_MINIMUM_ADVANTAGE_RULED_OUT')
        self.assertEqual(result['verdict'],'EXPLORATORY_ONLY')

    def test_all_lowerpositive_supports_with_integrity(self):
        result = self.result()
        self.assertEqual(result['statistical_verdict'],'ALL_MARGIN_LOWER_BOUNDS_POSITIVE')
        self.assertEqual(self.api.scientific_verdict(result['statistical_verdict'],True,True,True),'SUPPORTED_IN_SCOPE')
        self.assertEqual(self.api.scientific_verdict(result['statistical_verdict'],False,True,True),'DESIGN_INVALID')
        self.assertEqual(self.api.scientific_verdict(result['statistical_verdict'],True,False,True),'BASELINE_INADEQUATE')
        self.assertFalse(result['confirmatory'])

    def test_precision_unmet_separate(self):
        payload = self.manifest.as_dict()
        payload['h'] = {name:1e-6 for name in payload['h']}
        payload.pop('protocol_hash')
        payload['protocol_hash'] = content_hash(payload)
        manifest = FrozenManifest(self.manifest.path,payload)
        rows = [dict(row,protocol_hash=payload['protocol_hash']) for row in self.rows]
        result = self.result(rows,manifest)
        self.assertEqual(result['statistical_verdict'],'ALL_MARGIN_LOWER_BOUNDS_POSITIVE')
        self.assertEqual(result['precision_status'],'PRECISION_TARGET_UNMET')
        self.assertFalse(result['scaling_gate'])

    def test_missing_nonfinite_no_completecase(self):
        for rows in (self.rows[:-1],self.rows+[self.rows[-1]], [dict(row,loss_mse=float('nan')) if index==0 else row for index,row in enumerate(self.rows)], [row for row in self.rows if row['method']!='B9']):
            with self.subTest(count=len(rows)), self.assertRaises((ValueError,TypeError)):
                self.result(rows)
        failed = [dict(row,status='failed',loss_mse=None,failure_reason='fixture numerical failure') if index==0 else row for index,row in enumerate(self.rows)]
        terminals = [dict(row,status='failed',failure_reason='fixture numerical failure') if index==0 else row for index,row in enumerate(self.terminals)]
        result = self.result(failed,terminals=terminals)
        self.assertEqual(result['statistical_verdict'],'REFUSED_INCOMPLETE')
        self.assertIsNone(result['risks']['F']['mean'])

    def test_B0_sampled_same_queries(self):
        result = self.result()
        self.assertAlmostEqual(result['risks']['B0']['mean'],1.025+.004*11.5,places=14)
        bad = [dict(row,query_hash='9'*64) if row['method']=='B0' and row['task']==0 else row for row in self.rows]
        with self.assertRaises(ValueError):
            self.result(bad)

    def test_hash_identity_and_terminal_inventory(self):
        for changes in ({'scientific_hash':'8'*64},{'protocol_hash':'9'*64},{'step':1},{'query_count':128}):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                self.result([dict(self.rows[0],**changes),*self.rows[1:]])
        with self.assertRaises(ValueError):
            self.result(terminals=self.terminals[:-1])

    def test_outer_bootstrap_pairs_preparations_and_does_not_change_primary(self):
        result = self.result()
        sensitivity = self.api.outer_bootstrap(self.manifest,result,draws=100)
        self.assertEqual(sensitivity['resampling_unit'],'independent_preparation')
        self.assertEqual(sensitivity['role'],'sensitivity_only')
        self.assertEqual(sensitivity,self.api.outer_bootstrap(self.manifest,result,draws=100))
        self.assertEqual(result,self.result())

    def test_streaming_losses_collect_terminal_ledger_without_second_raw_copy(self):
        terminals = []
        def rows():
            yield from self.rows
            terminals.extend(self.terminals)
        result = self.api.analyze(self.manifest,rows(),terminals).as_dict()
        self.assertEqual(result,self.result())

    def test_bounded_memory_for_raw_stream(self):
        # 33,792 rows already exist outside the measured window. Retaining a
        # second dict/JSON copy of the campaign breaches this working budget;
        # compact loss/hash arrays and a bounded record stream fit comfortably.
        tracemalloc.start()
        try:
            self.result()
            _,peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak,32*1024**2)
