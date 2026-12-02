"""The public arithmetic checker runs without the learning implementation."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import csv
import tempfile
import unittest

from prepared_learning.nonlinear.data import content_hash
from prepared_learning.nonlinear.store import EvidenceStore, _atomic_json, _hash_file, read_json
from tests.nonlinear.analysis_fixtures import arithmetic_fixture


SCRIPT = Path(__file__).resolve().parents[2]/'scripts/verify_nonlinear_results.py'


def make_bundle(root,*,failed=False):
    from prepared_learning.nonlinear.analysis import analyze
    manifest, rows, terminals = arithmetic_fixture(root)
    if failed:
        rows[0] = dict(rows[0],status='failed',loss_mse=None,failure_reason='fixture legitimate numerical failure')
        terminals[0] = dict(terminals[0],status='failed',failure_reason='fixture legitimate numerical failure')
    run = root/'run'
    identity = {'study_id':manifest.payload['study_id'],'phase':'confirmation','config_hash':'3'*64,'scientific_hash':manifest.payload['scientific_manifest']['content_hash'],'protocol_hash':manifest.payload['protocol_hash'],'study_config':dict(manifest.payload['study_config'])}
    store = EvidenceStore.create(run,identity)
    with store.append_session():
        for preparation in range(24):
            block = [row for row in rows+terminals if row['preparation']==preparation]
            store.commit_block('arithmetic_fixture:'+str(preparation),block,{})
    store.finalize('failed' if failed else 'completed')
    _atomic_json(run/'protocol.json',manifest.as_dict())
    _atomic_json(run/'analysis.json',analyze(manifest,iter(rows),terminals).as_dict())
    inventory = {str(path.relative_to(root)):{'sha256':_hash_file(path),'bytes':path.stat().st_size} for path in root.rglob('*') if path.is_file() and path.name!='.lock'}
    _atomic_json(root/'bundle.json',{'schema_version':1,'role':'arithmetic_fixture','run_path':'run','protocol_path':'run/protocol.json','analysis_path':'run/analysis.json','scientific_root':'source','files':inventory})


class VerifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = tempfile.TemporaryDirectory()
        cls.bundle = Path(cls.base.name)/'bundle'
        cls.bundle.mkdir()
        make_bundle(cls.bundle)

    @classmethod
    def tearDownClass(cls):
        cls.base.cleanup()

    def setUp(self):
        if not SCRIPT.exists():
            self.fail('independent nonlinear verifier is not implemented')
        spec = importlib.util.spec_from_file_location('independent_nonlinear_verifier',SCRIPT)
        self.api = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.api)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def test_independent_verifier_no_torch(self):
        code = '''
import importlib.abc,runpy,sys
class DenyLearning(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname == 'torch' or fullname.startswith('torch.') or fullname.startswith('prepared_learning'):
            raise AssertionError('independent verifier imported training stack: '+fullname)
sys.meta_path.insert(0,DenyLearning())
sys.argv=[sys.argv[1],'--run',sys.argv[2]]
runpy.run_path(sys.argv[0],run_name='__main__')
'''
        result = subprocess.run([sys.executable,'-c',code,str(SCRIPT),str(self.bundle)],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        value = json.loads(result.stdout)
        self.assertEqual(value['status'],'verified')
        self.assertFalse(value['training_rerun'])
        self.assertEqual(value['analysis']['J'],24)

    def test_all_risks_and_intervals_reconstructed(self):
        result = self.api.verify_bundle(self.bundle)
        reference = read_json(self.bundle/'run/analysis.json')
        self.assertEqual(len(result['analysis']['risks']),11)
        for name,row in reference['contrasts'].items():
            self.assertAlmostEqual(result['analysis']['contrasts'][name]['lower'],row['lower'],places=13)
            self.assertAlmostEqual(result['analysis']['contrasts'][name]['raw_risk_difference'],row['raw_risk_difference'],places=13)

    def test_verify_cli_uses_independent_arithmetic(self):
        import contextlib
        import io
        from prepared_learning.nonlinear.cli import main
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(['verify','--run',str(self.bundle)])
        self.assertEqual(code,0,output.getvalue())
        value = json.loads(output.getvalue())
        self.assertEqual(value['status'],'verified')
        self.assertFalse(value['training_rerun'])

    def test_raw_hash_and_report_corruption_rejected(self):
        root = Path(self.temp.name)/'changed'
        shutil.copytree(self.bundle,root)
        path = root/'run/analysis.json'
        value = read_json(path)
        value['contrasts']['B1']['mean_margin'] *= -1
        path.write_text(json.dumps(value))
        with self.assertRaises(ValueError):
            self.api.verify_bundle(root)
        inventory = read_json(root/'bundle.json')
        inventory['files']['run/analysis.json'] = {'sha256':_hash_file(path),'bytes':path.stat().st_size}
        (root/'bundle.json').write_text(json.dumps(inventory))
        with self.assertRaisesRegex(ValueError,'arithmetic|reported|contrast'):
            self.api.verify_bundle(root)

    def test_report_cannot_promote_fixture_to_supported_claim(self):
        root = Path(self.temp.name)/'changed'
        shutil.copytree(self.bundle,root)
        path = root/'run/analysis.json'
        value = read_json(path)
        value['verdict'] = 'SUPPORTED_IN_SCOPE'
        path.write_text(json.dumps(value))
        inventory = read_json(root/'bundle.json')
        inventory['files']['run/analysis.json'] = {'sha256':_hash_file(path),'bytes':path.stat().st_size}
        (root/'bundle.json').write_text(json.dumps(inventory))
        with self.assertRaisesRegex(ValueError,'reported|verdict'):
            self.api.verify_bundle(root)

    def test_reported_outer_bootstrap_is_independently_reconstructed(self):
        from prepared_learning.nonlinear.analysis import outer_bootstrap
        from prepared_learning.nonlinear.protocol import FrozenManifest
        root = Path(self.temp.name)/'bootstrap'
        shutil.copytree(self.bundle,root)
        protocol = read_json(root/'run/protocol.json')
        manifest = FrozenManifest(root/'run/protocol.json',protocol)
        path = root/'run/analysis.json'
        value = read_json(path)
        value['outer_bootstrap_sensitivity']=outer_bootstrap(manifest,value,draws=50)
        def publish():
            path.write_text(json.dumps(value))
            inventory = read_json(root/'bundle.json')
            inventory['files']['run/analysis.json']={'sha256':_hash_file(path),'bytes':path.stat().st_size}
            (root/'bundle.json').write_text(json.dumps(inventory))
        publish()
        self.api.verify_bundle(root)
        value['outer_bootstrap_sensitivity']['intervals']['B1']['lower']=-999.
        publish()
        with self.assertRaisesRegex(ValueError,'bootstrap|arithmetic|reported'):
            self.api.verify_bundle(root)

    def test_reported_primary_csv_is_reconstructed_after_hash_repair(self):
        root = Path(self.temp.name)/'csv-report'
        shutil.copytree(self.bundle,root)
        directory = root/'report'
        directory.mkdir()
        analysis = read_json(root/'run/analysis.json')
        path = directory/'risks.csv'
        rows = [{'method':name,'mean':value['mean'],'failure_count':analysis['failure_counts'][name],'loss_units':'noiseless_query_mse'} for name,value in analysis['risks'].items()]
        def publish():
            with path.open('w',newline='') as stream:
                writer = csv.DictWriter(stream,fieldnames=('method','mean','failure_count','loss_units'))
                writer.writeheader()
                writer.writerows(rows)
            inventory = read_json(root/'bundle.json')
            inventory['files']['report/risks.csv']={'sha256':_hash_file(path),'bytes':path.stat().st_size}
            (root/'bundle.json').write_text(json.dumps(inventory))
        publish()
        self.api.verify_bundle(root)
        rows[0]['mean']=0.
        publish()
        with self.assertRaisesRegex(ValueError,'CSV|reported|arithmetic'):
            self.api.verify_bundle(root)

    def test_missing_member_and_escape_rejected(self):
        root = Path(self.temp.name)/'changed'
        shutil.copytree(self.bundle,root)
        (root/'run/analysis.json').unlink()
        with self.assertRaises(ValueError):
            self.api.verify_bundle(root)
        (root/'run/analysis.json').symlink_to(self.bundle/'run/analysis.json')
        with self.assertRaises(ValueError):
            self.api.verify_bundle(root)

    def test_admissible_large_inventory_has_separate_bounded_reader(self):
        root=Path(self.temp.name)/'large-inventory'
        root.mkdir()
        inventory={'schema_version':1,'role':'arithmetic_fixture','run_path':'run','protocol_path':'run/protocol.json','analysis_path':'run/analysis.json','scientific_root':'source','files':{f'target-blocks/{index:06d}/'+('a'*64):{'sha256':'b'*64,'bytes':1} for index in range(196608)}}
        path=root/'bundle.json'
        path.write_text(json.dumps(inventory,separators=(',',':')))
        self.assertGreater(path.stat().st_size,16*1024**2)
        # The inventory must parse and reach member validation. These are
        # deliberately absent placeholder members, not fabricated evidence.
        with self.assertRaisesRegex(ValueError,'member checksum mismatch'):
            self.api.verify_bundle(root)
        with self.assertRaisesRegex(ValueError,'bounded record size'):
            self.api.load(path)  # Ordinary raw records retain the16MiB bound.

    def test_missing_comparison_even_with_new_checksums_rejected(self):
        root = Path(self.temp.name)/'changed'
        shutil.copytree(self.bundle,root)
        path = next((root/'run/blocks').glob('*/records.json'))
        rows = read_json(path)
        path.write_text(json.dumps([row for row in rows if row['method']!='B9']))
        # A hash failure is independently sufficient; arithmetic-only validation
        # must also reject the missing tenth contrast when given bare rows.
        with self.assertRaises(ValueError):
            self.api.verify_bundle(root)
        protocol = read_json(root/'run/protocol.json')
        with self.assertRaises(ValueError):
            self.api.reconstruct(protocol,[row for row in rows if row['kind']=='loss' and row['method']!='B9'],[row for row in rows if row['kind']=='terminal'])
