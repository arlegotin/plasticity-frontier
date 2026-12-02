"""Freeze is a scientific admission gate, not a hand-written status flag."""
from dataclasses import replace
import importlib
import importlib.util
from pathlib import Path
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
import unittest

from prepared_learning.nonlinear.config import METHOD_IDS, TRAINED_IDS, MethodConfig, Phase, StudyConfig
from prepared_learning.nonlinear.data import RngKey, content_hash, protected_case
from prepared_learning.nonlinear.planning import Design
from prepared_learning.nonlinear.store import _atomic_json


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.api = importlib.import_module('prepared_learning.nonlinear.protocol')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.files = ('src/prepared_learning/nonlinear/config.py', 'src/prepared_learning/shared.py', 'locks/nonlinear_v1/fixture/requirements.lock.txt', 'pyproject.toml')
        for name in self.files:
            path = self.root/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('from prepared_learning.shared import VALUE\n' if name.endswith('config.py') else 'VALUE=1\n' if name.endswith('.py') else 'fixture=1\n')
        self.git('init', '-q')
        self.git('add', '.')
        self.git('-c', 'user.name=Protocol Fixture', '-c', 'user.email=fixture@example.invalid', 'commit', '-qm', 'scientific fixture')
        self.commit = self.git('rev-parse', 'HEAD').strip()

    def git(self, *args):
        result = subprocess.run(['git', *args], cwd=self.root, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def family(self):
        return {name: MethodConfig(name, **({'penalty': .01, 'outer_rate': .0003} if name in ('B7', 'B9') else {'inner_rate': .01, 'outer_rate': .0003} if name in TRAINED_IDS else {'inner_rate': .01} if name == 'B8' else {'predictor_mode': 'zero'})).as_dict() for name in METHOD_IDS}

    def manifest(self, **changes):
        scientific = self.api.scientific_manifest(self.root, [self.root/self.files[0], self.root/self.files[2], self.root/self.files[3]])
        config = StudyConfig(phase=Phase.CONFIRM, preparations=24, target_tasks=128)
        payload = {'schema_version': 1, 'campaign_role': 'fixture', 'study_id': 'nonlinear_v1', 'study_config': config.as_dict(), 'methods': self.family(), 'source_commit': self.commit, 'scientific_manifest': scientific, 'protected_root': 'ab'*16, 'design_hash': '1'*64, 'gate_evidence': {}, 'failure_policy': 'no complete-case inference', 'replay_subset': {'preparations': [0, 1], 'tasks': list(range(16)), 'methods': list(METHOD_IDS)}, **changes}
        payload['protocol_hash'] = content_hash(payload)
        path = self.root/'fixture-manifest.json'
        return self.api.FrozenManifest(path, payload)

    def test_freeze_exact_primary_contract_and_test_inventory(self):
        config = StudyConfig(phase=Phase.CONFIRM, preparations=24, target_tasks=128)
        self.api.validate_primary_contract(config.as_dict(), self.family())
        for name, value in (('d', 7), ('width', 8), ('steps', 1), ('support_size', 8), ('contrasts', 9)):
            with self.subTest(field=name), self.assertRaises(ValueError):
                self.api.validate_primary_contract(dict(config.as_dict(), **{name: value}), self.family())
        with self.assertRaises(ValueError):
            self.api.validate_primary_contract(config.as_dict(), {name: value for name, value in self.family().items() if name != 'B9'})
        good = {'role': 'nonlinear_cpu_acceptance', 'execution_completed': True, 'executed_ids': ['cpu.a', 'cpu.b'], 'failures': [], 'errors': [], 'skipped_cpu': []}
        self.api.validate_cpu_inventory(good, ('cpu.a', 'cpu.b'))
        with self.assertRaises(ValueError):
            self.api.validate_cpu_inventory(dict(good, executed_ids=['cpu.a'], skipped_cpu=['cpu.b']), ('cpu.a', 'cpu.b'))

    def test_requires_complete_HPO_pilot_adequacy(self):
        evidence = self.api.GateEvidence(self.root, self.commit, {})
        design = Design({'status': 'PLANNED', 'J': 24, 'T': 128, 'C': 10, 'margin': .02, 'alpha': .05})
        with self.assertRaisesRegex(ValueError, 'gate|evidence|missing'):
            self.api.freeze(design, evidence, self.root/'confirmation.json')
        self.assertFalse((self.root/'confirmation.json').exists())

    def test_smoke_fixture_never_admitted(self):
        fixture = self.manifest()
        with self.assertRaises((ValueError, PermissionError)):
            self.api.issue_capability(fixture, self.root)
        config = StudyConfig(phase=Phase.CONFIRM, preparations=24, target_tasks=128)
        with self.assertRaises(PermissionError):
            protected_case(config, RngKey('ab'*16, Phase.CONFIRM), object())
        for phase in (Phase.FIXTURE, Phase.SMOKE):
            config = StudyConfig(phase=phase) if phase == Phase.FIXTURE else StudyConfig(phase=phase, train_tasks=16, validation_tasks=8, logical_meta_batch=2, max_outer_updates=20, target_tasks=8)
            with self.subTest(phase=phase), self.assertRaises(ValueError):
                self.api.validate_pilot_preparations({'source_config': config.as_dict()}, {}, self.root)

    def test_random_protected_root_no_overlap(self):
        roots = {self.api.fresh_protected_root({'HPO2026110301', 'variance-pilot2026110303'}) for _ in range(8)}
        self.assertEqual(len(roots), 8)
        self.assertTrue(all(len(root) == 32 and len(bytes.fromhex(root)) == 16 for root in roots))

    def test_hash_excludes_only_own_field(self):
        manifest = self.manifest()
        data = manifest.as_dict()
        expected = data.pop('protocol_hash')
        self.assertEqual(content_hash(data), expected)
        data['failure_policy'] = 'drop failures'
        with self.assertRaises(ValueError):
            self.api.FrozenManifest(manifest.path, dict(data, protocol_hash=expected))

    def test_confirmation_requires_explicit_replay_tolerances(self):
        manifest = self.manifest()
        payload = manifest.as_dict()
        payload.update(campaign_role='confirmation',inference={'unit':'independent_preparation','contrast':'0.98*R_b-R_F','C':10,'alpha':.05,'loss_units':'noiseless_query_mse'})
        payload.pop('protocol_hash')
        payload['protocol_hash']=content_hash(payload)
        with self.assertRaisesRegex(ValueError,'replay|tolerance'):
            self.api.FrozenManifest(manifest.path,payload)

    def test_transitive_module_or_lock_change_refused(self):
        manifest = self.manifest()
        self.assertIn(self.files[1], manifest.payload['scientific_manifest']['files'])
        self.api.validate_scientific_identity(manifest, self.root)
        for name in (self.files[1], self.files[2]):
            path = self.root/name
            original = path.read_bytes()
            path.write_bytes(original+b'changed\n')
            with self.assertRaises(ValueError):
                self.api.validate_scientific_identity(manifest, self.root)
            path.write_bytes(original)
        new = self.root/'src/prepared_learning/nonlinear/shadow.py'
        new.write_text('VALUE=1\n')
        with self.assertRaises(ValueError):
            self.api.validate_scientific_identity(manifest, self.root)

    def test_staged_scientific_change_refused_even_if_worktree_restored(self):
        manifest = self.manifest()
        path = self.root/self.files[0]
        original = path.read_bytes()
        path.write_bytes(original+b'VALUE=2\n')
        self.git('add', self.files[0])
        path.write_bytes(original)
        with self.assertRaises(ValueError):
            self.api.validate_scientific_identity(manifest, self.root)

    def test_dirty_revert_against_new_HEAD_refused(self):
        manifest = self.manifest()
        path = self.root/self.files[0]
        original = path.read_bytes()
        path.write_bytes(original+b'VALUE=2\n')
        self.git('add', self.files[0])
        self.git('-c', 'user.name=Protocol Fixture', '-c', 'user.email=fixture@example.invalid', 'commit', '-qm', 'new scientific bytes')
        path.write_bytes(original)
        self.git('add', self.files[0])
        with self.assertRaises(ValueError):
            self.api.validate_scientific_identity(manifest, self.root)

    def test_later_docs_commit_allowed(self):
        manifest = self.manifest()
        (self.root/'report.md').write_text('fixture narrative\n')
        self.git('add', 'report.md')
        self.git('-c', 'user.name=Protocol Fixture', '-c', 'user.email=fixture@example.invalid', 'commit', '-qm', 'later narrative')
        self.assertNotEqual(self.git('rev-parse', 'HEAD').strip(), manifest.payload['source_commit'])
        self.api.validate_scientific_identity(manifest, self.root)

    def test_changed_resolved_config_refused(self):
        manifest = self.manifest()
        changed = manifest.as_dict()
        changed['study_config']['steps'] = 1
        changed.pop('protocol_hash')
        changed['protocol_hash'] = content_hash(changed)
        with self.assertRaises(ValueError):
            self.api.FrozenManifest(manifest.path, changed)

    def test_inactive_or_missing_primary_rates_refused(self):
        config = StudyConfig(phase=Phase.CONFIRM, preparations=24, target_tasks=128)
        for method, field in (('F', 'inner_rate'), ('B7', 'penalty'), ('B9', 'penalty')):
            family = self.family()
            family[method][field] = None
            with self.subTest(method=method), self.assertRaises(ValueError):
                self.api.validate_primary_contract(config.as_dict(), family)

    def test_frozen_capability_cannot_construct_from_dict(self):
        with self.assertRaises((TypeError, PermissionError)):
            self.api.FrozenCapability({'phase': 'confirmation'})

    def test_fixture_cannot_enter_internal_capability_constructor(self):
        fixture = self.manifest()
        _atomic_json(fixture.path, fixture.as_dict())
        with self.assertRaises(PermissionError):
            self.api.FrozenCapability(fixture, self.root, _token=self.api._CAPABILITY_TOKEN)

    @unittest.skipUnless(importlib.util.find_spec('torch') is not None, 'optional nonlinear dependency torch is absent')
    def test_frozen_protocol_cannot_enter_tuner(self):
        # The public CLI also rejects its unknown fields at config decoding.
        from prepared_learning.nonlinear.tuning import tune
        with self.assertRaises(ValueError):
            tune(self.manifest(), self.root/'tuning')

    def test_manifest_no_overwrite_race(self):
        payload = self.manifest().as_dict()
        path = self.root/'immutable-fixture.json'
        def publish():
            try:
                self.api.immutable_manifest_write(path, payload)
                return 'created'
            except (ValueError, FileExistsError):
                return 'refused'
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: publish(), range(2)))
        self.assertEqual(sorted(results), ['created', 'refused'])
        import json
        self.assertEqual(json.loads(path.read_text()), payload)
