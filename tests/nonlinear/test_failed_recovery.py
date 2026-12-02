# SPDX-License-Identifier: AGPL-3.0-only
"""Final-review regression cases; failure remains failed through crash recovery."""
import importlib.util
import unittest
if importlib.util.find_spec('torch') is None:
    raise unittest.SkipTest('optional nonlinear dependency torch is absent')
import importlib
from dataclasses import replace
from unittest.mock import patch

class RecoveryCrashTests(unittest.TestCase):
    def fixture(self):
        fixture=importlib.import_module('tests.nonlinear.test_execution').ExecutionTests()
        fixture.setUp();self.addCleanup(fixture.temp.cleanup)
        fixture.config=replace(fixture.config,preparations=1,target_tasks=2)
        return fixture

    def test_failed_terminal_before_stage_receipt_recovers_without_new_updates(self):
        for before_checkpoint in (False,True):
            with self.subTest(before_checkpoint=before_checkpoint):
                fixture=self.fixture();meta=importlib.import_module('prepared_learning.nonlinear.meta');store=importlib.import_module('prepared_learning.nonlinear.store')
                commit=store.EvidenceStore.commit_block;gradients=meta.outer_gradients;validate=meta.validate
                def fail_grad(procedure,*args,**kwargs):
                    if procedure.method_id=='F':raise FloatingPointError('retained fixture divergence')
                    return gradients(procedure,*args,**kwargs)
                def fail_validate(state,method,*args,**kwargs):
                    if method.method_id=='F':raise FloatingPointError('retained fixture initial validation divergence')
                    return validate(state,method,*args,**kwargs)
                def crash_after_commit(instance,unit,*args,**kwargs):
                    result=commit(instance,unit,*args,**kwargs)
                    if str(unit).startswith('training:F:failed:'):raise OSError('crash after committed failure terminal')
                    return result
                with patch.object(meta,'outer_gradients',side_effect=fail_grad),patch.object(meta,'validate',side_effect=fail_validate if before_checkpoint else validate),patch.object(store.EvidenceStore,'commit_block',crash_after_commit):
                    with self.assertRaises(OSError):fixture.run_fixture(diagnostics=False)
                def no_retry(procedure,*args,**kwargs):
                    if procedure.method_id=='F':raise AssertionError('failed source fit must not rerun')
                    return gradients(procedure,*args,**kwargs)
                with patch.object(meta,'outer_gradients',side_effect=no_retry):result=fixture.run_fixture(diagnostics=False,resume=True)
                self.assertEqual(result['status'],'failed')
                rows=fixture.rows();losses=[r for r in rows if r['kind']=='loss'];self.assertEqual(len(losses),22)
                self.assertEqual(len([r for r in rows if r['kind']=='terminal']),11)
                self.assertTrue(all(r['status']=='failed' and r['loss_mse'] is None for r in losses if r['method']=='F'))
                prepared=importlib.import_module('prepared_learning.nonlinear.store').read_json(fixture.root/'preparations/0/assets/F.json')
                self.assertTrue(prepared['asset']['costs']['failure_terminal_recovered'])
                fixture.run_fixture(diagnostics=False,resume=True);self.assertEqual(fixture.rows(),rows)

    def test_asset_json_without_checksum_recovers_failure_without_duplicates(self):
        fixture=self.fixture();meta=importlib.import_module('prepared_learning.nonlinear.meta');tuning=importlib.import_module('prepared_learning.nonlinear.tuning')
        gradients=meta.outer_gradients;atomic=tuning._atomic_json
        def fail(procedure,*args,**kwargs):
            if procedure.method_id=='F':raise FloatingPointError('retained fixture source failure')
            return gradients(procedure,*args,**kwargs)
        def crash_checksum(path,payload):
            if path.name=='F.sha256.json' and path.parent.name=='assets':raise OSError('crash before asset checksum')
            return atomic(path,payload)
        with patch.object(meta,'outer_gradients',side_effect=fail),patch.object(tuning,'_atomic_json',side_effect=crash_checksum):
            with self.assertRaises(OSError):fixture.run_fixture(diagnostics=False)
        self.assertTrue((fixture.root/'preparations/0/assets/F.json').exists())
        with patch.object(meta,'outer_gradients',side_effect=fail):result=fixture.run_fixture(diagnostics=False,resume=True)
        self.assertEqual(result['status'],'failed');self.assertEqual(len([r for r in fixture.rows() if r['kind']=='loss']),22)
        self.assertTrue(list((fixture.root/'preparations/0/assets').glob('F.json.uncommitted-*')))
        receipts=list((fixture.root/'preparations/0/training/F/receipts').glob('training-stage-*.json'))
        self.assertEqual(len(receipts),1,'recovery must not duplicate paid stage cost')

    def test_hpo_missing_fit_ledger_recovers_failed_result(self):
        fixture=importlib.import_module('tests.nonlinear.test_training').TrainingTests();fixture.setUp();self.addCleanup(fixture.temp.cleanup)
        tuning=importlib.import_module('prepared_learning.nonlinear.tuning');meta=importlib.import_module('prepared_learning.nonlinear.meta');attempt=fixture.store('hpo-container').path/'attempt';attempt.mkdir()
        gradients=meta.outer_gradients;writer=tuning._write_fit_receipt
        def fail(*args,**kwargs):raise FloatingPointError('retained HPO source failure')
        def crash(path,payload):
            if path.parent.name=='fit-ledger':raise OSError('crash before HPO fit receipt')
            return writer(path,payload)
        args=(fixture.method,0,2,fixture.config,fixture.bank,fixture.key,attempt,fixture.envelope,'2'*64)
        with patch.object(meta,'outer_gradients',side_effect=fail),patch.object(tuning,'_write_fit_receipt',side_effect=crash):
            with self.assertRaises(OSError):tuning._fit_hpo_candidate(*args)
        with patch.object(meta,'outer_gradients',side_effect=AssertionError('failed HPO must not rerun')):result=tuning._fit_hpo_candidate(*args)
        self.assertEqual(result['status'],'failed');self.assertIsNone(result['score']);self.assertEqual(result['updates_completed'],0)
        self.assertEqual(tuning._fit_hpo_candidate(*args),result)

    def test_pilot_failed_terminal_recovers_other_paired_methods(self):
        from pathlib import Path
        import tempfile
        fixture_module=importlib.import_module('tests.nonlinear.test_planning')
        fixture=fixture_module.PilotDriverTests();fixture.setUp() if hasattr(fixture,'setUp') else None
        api,config,selection,envelope=fixture.fixture(2)
        meta=importlib.import_module('prepared_learning.nonlinear.meta');store=importlib.import_module('prepared_learning.nonlinear.store');commit=store.EvidenceStore.commit_block;gradients=meta.outer_gradients
        def fail(procedure,*args,**kwargs):
            if procedure.method_id=='F':raise FloatingPointError('retained pilot failure')
            return gradients(procedure,*args,**kwargs)
        def crash(instance,unit,*args,**kwargs):
            result=commit(instance,unit,*args,**kwargs)
            if str(unit).startswith('training:F:failed:'):raise OSError('crash before pilot asset')
            return result
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with patch.object(meta,'outer_gradients',side_effect=fail),patch.object(store.EvidenceStore,'commit_block',crash):
                with self.assertRaises(OSError):api._run_pilot_preparation(selection,config,0,0,2,root,envelope)
            def no_retry(procedure,*args,**kwargs):
                if procedure.method_id=='F':raise AssertionError('failed pilot fit must not rerun')
                return gradients(procedure,*args,**kwargs)
            with patch.object(meta,'outer_gradients',side_effect=no_retry):result=api._run_pilot_preparation(selection,config,0,0,2,root,envelope)
            self.assertEqual(result['status'],'failed');self.assertEqual(len(result['rows']),22)
            self.assertTrue(all(r['loss_mse'] is None for r in result['rows'] if r['method']=='F'))

if __name__=='__main__':unittest.main(verbosity=2)
