"""Immutable scientific identity and capability-gated protected data access."""
import ast
import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import unittest
import uuid

from .config import DEVELOPMENT_ROOTS, METHOD_IDS, TRAINED_IDS, MethodConfig, Phase, validate_config
from .data import RngKey, canonical_bytes, content_hash, rng_spec
from .planning import Design
from .store import ArtifactRef, _atomic_json, _freeze_json, _fsync_directory, _hash_file, _json_record, _write_bytes, read_json, safe_member


REQUIRED_MODULES = ('__init__', '__main__', 'config', 'data', 'models', 'adaptation', 'meta', 'baselines', 'diagnostics', 'store', 'protocol', 'analysis', 'reporting', 'cli', 'runtime', 'tuning', 'planning', 'execution', 'replay')
REQUIRED_GATES = ('cpu_tests', 'historical_checks', 'mechanism', 'calibration', 'selection', 'pilot', 'environment', 'diagnostics')
_CAPABILITY_TOKEN = object()


def _git(root, *args):
    result = subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True)
    if result.returncode:
        raise ValueError('scientific Git provenance unavailable: '+result.stderr.strip())
    return result.stdout.strip()


def scientific_paths(root, *, strict=False):
    root = Path(root).resolve()
    paths = set()
    for pattern in ('src/prepared_learning/**/*.py', 'checks/**/*.py', 'scripts/**/*.py', 'tests/**/*.py', 'configs/nonlinear_v1/*.json', 'locks/nonlinear_v1/**/*', 'docs/superpowers/specs/*nonlinear*.md'):
        paths.update(path for path in root.glob(pattern) if path.is_file())
    required = ['pyproject.toml', 'requirements.lock.txt', 'LICENSING.md', 'protocol/nonlinear_v1/rng-v1.json', 'scripts/verify_nonlinear_results.py', 'docs/superpowers/specs/2026-11-03-nonlinear-iteration-v1-design.md']
    if strict:
        required += ['src/prepared_learning/nonlinear/'+name+'.py' for name in REQUIRED_MODULES]
        required += ['checks/nonlinear_reference.py']
    for name in required:
        path = root/name
        if path.is_file():
            paths.add(path)
        elif strict:
            raise ValueError('missing mandatory scientific file: '+name)
    return tuple(sorted(path.relative_to(root) for path in paths))


def _local_module(root, name):
    parts = name.split('.')
    if not parts or parts[0] not in ('prepared_learning', 'checks'):
        return None
    base = root/'src' if parts[0] == 'prepared_learning' else root
    path = base.joinpath(*parts)
    for candidate in (path.with_suffix('.py'), path/'__init__.py'):
        if candidate.is_file():
            return candidate
    return None


def _imports(root, path):
    relative = path.relative_to(root)
    parts = list(relative.with_suffix('').parts)
    if parts[0] == 'src':
        parts.pop(0)
    if parts[-1] == '__init__':
        package = parts[:-1]
    else:
        package = parts[:-1]
    names = []
    for node in ast.walk(ast.parse(path.read_text(), filename=str(relative))):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            prefix = package[:len(package)-node.level+1] if node.level else []
            module = prefix+node.module.split('.') if node.module else prefix
            name = '.'.join(module)
            names.append(name)
            names.extend('.'.join((*module, alias.name)) for alias in node.names if alias.name != '*')
    result = []
    for name in names:
        candidate = _local_module(root, name)
        if candidate is not None:
            result.append(candidate)
    # Python executes parent package initializers as well as the imported module.
    for index in range(1, len(parts)):
        candidate = _local_module(root, '.'.join(parts[:index]))
        if candidate is not None and candidate.name == '__init__.py':
            result.append(candidate)
    return result


def scientific_manifest(root: Path, paths):
    root = Path(root).resolve()
    pending = [Path(path) if Path(path).is_absolute() else root/path for path in paths]
    selected = {}
    while pending:
        path = pending.pop().resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError('scientific member missing or outside source root')
        relative = str(path.relative_to(root))
        if relative in selected:
            continue
        selected[relative] = _hash_file(path)
        if path.suffix == '.py':
            pending.extend(_imports(root, path))
    payload = {'schema_version': 1, 'files': dict(sorted(selected.items())), 'closure': 'explicit scientific files plus AST local imports and parent initializers'}
    payload['content_hash'] = content_hash(payload)
    return payload


def validate_primary_contract(study_config, methods):
    config = validate_config(study_config, Phase.CONFIRM)
    if config.inner_scalar_count != 320 or set(methods) != set(METHOD_IDS) or config.preparations < 24 or config.target_tasks not in (128, 256, 512, 1024, 2048):
        raise ValueError('exact primary P320/eleven-method/ten-contrast/J/T contract required')
    for method_id, raw in methods.items():
        config_method = MethodConfig(**dict(raw))
        if config_method.method_id != method_id or (config_method.input_dimension, config_method.width, config_method.steps) != (8, 32, 5):
            raise ValueError('resolved method identity/shape differs from primary')
        if method_id in TRAINED_IDS and config_method.predictor_mode != 'zero' and config_method.outer_rate is None:
            raise ValueError('missing source preparation rate')
        if config_method.predictor_mode != 'zero' and method_id in ('B7', 'B9') and config_method.penalty is None:
            raise ValueError('active ridge procedure needs its source-selected positive penalty')
        if config_method.predictor_mode != 'zero' and method_id not in ('B0', 'B7', 'B9') and config_method.inner_rate is None:
            raise ValueError('active adaptation needs its source-selected scalar/initial coordinate rate')
        if method_id == 'B0' and config_method.predictor_mode != 'zero':
            raise ValueError('B0 must be categorical zero')
    return config


def replay_tolerances():
    return {'same_build_only':True,'prediction_rtol':1e-9,'prediction_atol':1e-11,'loss_rtol':1e-9,'loss_atol':1e-11,'state_comparison':'scientific tensor hashes and selected update; timing-bearing checkpoint hashes may differ'}


def validate_cpu_inventory(inventory, expected):
    if inventory.get('role') != 'nonlinear_cpu_acceptance' or inventory.get('execution_completed') is not True or not expected:
        raise ValueError('actual completed mandatory CPU inventory required')
    executed = inventory.get('executed_ids', [])
    if len(executed) != len(set(executed)) or set(executed) != set(expected) or inventory.get('failures') or inventory.get('errors') or inventory.get('skipped_cpu'):
        raise ValueError('all mandatory CPU tests must execute with zero skips/failures/errors')


@dataclass(frozen=True)
class FrozenManifest:
    path: Path
    payload: Mapping

    def __post_init__(self):
        payload = _json_record(self.payload)
        expected = payload.pop('protocol_hash', None)
        if expected != content_hash(payload) or type(payload.get('schema_version')) is not int or payload.get('schema_version') != 1 or payload.get('campaign_role') not in ('confirmation', 'fixture'):
            raise ValueError('frozen protocol canonical identity differs')
        validate_primary_contract(payload['study_config'], payload['methods'])
        if not isinstance(payload.get('source_commit'), str) or not re.fullmatch(r'(?:[0-9a-f]{40}|[0-9a-f]{64})', payload['source_commit']):
            raise ValueError('immutable scientific source commit hash required')
        root = payload.get('protected_root')
        if not isinstance(root, str) or len(root) != 32 or root != root.lower():
            raise ValueError('recorded128-bit protected root required')
        try:
            bytes.fromhex(root)
        except ValueError as exc:
            raise ValueError('protected root must be hexadecimal') from exc
        payload['protocol_hash'] = expected
        if payload['campaign_role'] == 'confirmation':
            inference = payload.get('inference', {})
            if any(inference.get(name) != value for name, value in {'unit': 'independent_preparation', 'contrast': '0.98*R_b-R_F', 'C': 10, 'alpha': .05, 'loss_units': 'noiseless_query_mse'}.items()):
                raise ValueError('primary frozen inference configuration changed')
            if payload.get('replay_tolerances') != replay_tolerances():
                raise ValueError('explicit same-build replay tolerances required before protection')
            if payload.get('envelope', {}).get('disk_bytes') is None:
                capacity = payload.get('storage_capacity', {})
                if capacity.get('mode') != 'actual_filesystem' or type(capacity.get('free_disk_bytes')) is not int or capacity['free_disk_bytes'] < 0:
                    raise ValueError('uncapped confirmation requires its recorded actual-capacity snapshot')
                projection = payload.get('storage_projection', {})
                required = projection.get('required_additional_storage_bytes')
                if type(required) not in (int, float) or not math.isfinite(required) or required < 0:
                    raise ValueError('uncapped confirmation requires its destination storage projection')
        object.__setattr__(self, 'path', Path(self.path).resolve())
        object.__setattr__(self, 'payload', _freeze_json(payload))

    def as_dict(self):
        return _json_record(self.payload)


@dataclass(frozen=True)
class GateEvidence:
    source_root: Path
    source_commit: str
    artifacts: Mapping

    def __post_init__(self):
        if not isinstance(self.source_commit, str) or not re.fullmatch(r'(?:[0-9a-f]{40}|[0-9a-f]{64})', self.source_commit):
            raise ValueError('immutable scientific source commit hash required')
        object.__setattr__(self, 'source_root', Path(self.source_root).resolve())
        object.__setattr__(self, 'artifacts', _freeze_json(_json_record(self.artifacts)))


def load_gate_evidence(path):
    raw = read_json(path)
    if set(raw) != {'source_root', 'source_commit', 'artifacts'}:
        raise ValueError('explicit source root/commit and immutable artifact references required')
    return GateEvidence(Path(raw['source_root']), raw['source_commit'], raw['artifacts'])


def validate_scientific_identity(manifest: FrozenManifest, root: Path):
    if type(manifest) is not FrozenManifest:
        raise ValueError('checked frozen manifest required')
    _validate_source_identity(manifest.payload['scientific_manifest'], manifest.payload['source_commit'], root)


def _validate_source_identity(payload, source_commit, root):
    root = Path(root).resolve()
    declaration = {name: _json_record(value) for name, value in payload.items() if name != 'content_hash'}
    if content_hash(declaration) != payload['content_hash']:
        raise ValueError('scientific declaration content hash differs')
    current = scientific_manifest(root, tuple(payload['files']))
    if current != _json_record(payload):
        raise ValueError('scientific files/transitive imports changed')
    discovered = set(map(str, scientific_paths(root)))
    if discovered-set(payload['files']):
        raise ValueError('new/unmanifested scientific files are present')
    files = list(payload['files'])
    # Compare both index and worktree against the recorded source commit. A later
    # narrative/protocol commit is allowed when every scientific blob is identical.
    if _git(root, 'diff', '--name-only', source_commit, '--', *files):
        raise ValueError('scientific worktree differs from committed source')
    if _git(root, 'diff', '--cached', '--name-only', source_commit, '--', *files):
        raise ValueError('staged scientific files differ from committed source')
    if _git(root, 'diff', '--name-only', 'HEAD', '--', *files) or _git(root, 'diff', '--cached', '--name-only', 'HEAD', '--', *files):
        raise ValueError('scientific files are dirty against current HEAD')
    tracked = set(_git(root, 'ls-files', '--', *files).splitlines())
    if tracked != set(files):
        raise ValueError('uncommitted/untracked scientific files cannot authorize protection')
    for relative in files:
        blob = subprocess.run(['git', '-C', str(root), 'show', source_commit+':'+relative], capture_output=True)
        if blob.returncode or hashlib.sha256(blob.stdout).hexdigest() != payload['files'][relative]:
            raise ValueError('recorded source commit does not contain scientific bytes')


def fresh_protected_root(existing_roots):
    for _ in range(16):
        root = secrets.token_hex(16)
        if root not in set(existing_roots):
            return root
    raise ValueError('system-random protected root repeatedly overlaps existing domains')


class FrozenCapability:
    __slots__ = ('_manifest', '_root', '_token', '_signature', '_watch_paths', '_protocol_file_hash')
    def __init__(self, manifest, root=None, *, _token=None):
        if _token is not _CAPABILITY_TOKEN or type(manifest) is not FrozenManifest or manifest.payload['campaign_role'] != 'confirmation':
            raise PermissionError('protected capability can only be issued from validated frozen evidence')
        source_root = Path(root).resolve()
        paths = _integrity_watch_paths(source_root, manifest)
        for name, value in (('_manifest', manifest), ('_root', source_root), ('_token', _token), ('_watch_paths', paths), ('_signature', _integrity_signature(paths)), ('_protocol_file_hash', _hash_file(manifest.path))):
            object.__setattr__(self, name, value)

    def __setattr__(self, name, value):
        raise AttributeError('protected capability is immutable')


def issue_capability(manifest, root=None):
    if type(manifest) is not FrozenManifest or manifest.payload['campaign_role'] != 'confirmation':
        raise PermissionError('fixture/smoke manifests cannot authorize protected keys')
    root = Path(__file__).resolve().parents[3] if root is None else Path(root).resolve()
    _validate_frozen_admission(manifest, root)
    return FrozenCapability(manifest, root, _token=_CAPABILITY_TOKEN)


def validate_capability(capability, config, key):
    if type(capability) is not FrozenCapability or getattr(capability, '_token', None) is not _CAPABILITY_TOKEN or capability._manifest.payload['campaign_role'] != 'confirmation':
        raise PermissionError('valid frozen-manifest capability required')
    manifest = capability._manifest
    if config.as_dict() != _json_record(manifest.payload['study_config']) or key.phase != Phase.CONFIRM or key.root != manifest.payload['protected_root'] or not 0 <= key.replicate < config.preparations or not 0 <= key.task < config.target_tasks:
        raise PermissionError('protected key/configuration differs from frozen scope')
    if _hash_file(manifest.path) != capability._protocol_file_hash:
        raise PermissionError('frozen protocol file changed after capability issuance')
    if _integrity_signature(capability._watch_paths) != capability._signature:
        validate_scientific_identity(manifest, capability._root)
        # Narrative-only Git commits can change the index without changing any
        # scientific bytes. Refresh only after the full check succeeds.
        object.__setattr__(capability, '_signature', _integrity_signature(capability._watch_paths))


def load_frozen(path):
    manifest = FrozenManifest(path, read_json(path))
    if manifest.payload['campaign_role'] != 'confirmation':
        raise ValueError('unit fixture is not a confirmation manifest')
    return manifest


def _validate_frozen_admission(manifest, root):
    if read_json(manifest.path) != manifest.as_dict():
        raise ValueError('in-memory frozen payload differs from immutable file')
    validate_scientific_identity(manifest, root)
    required = set(map(str, scientific_paths(root, strict=True)))
    if not required <= set(manifest.payload['scientific_manifest']['files']):
        raise ValueError('frozen scientific manifest omits required files')
    if set(manifest.payload['gate_evidence']) != set(REQUIRED_GATES):
        raise ValueError('missing immutable scientific gate evidence')
    evidence = GateEvidence(root, manifest.payload['source_commit'], manifest.payload['gate_evidence'])
    admitted = _admit_gates(evidence, manifest.payload['scientific_manifest']['content_hash'])
    if admitted['selection']['selection_hash'] != manifest.payload['selection_hash'] or admitted['pilot']['pilot_hash'] != manifest.payload['pilot_hash']:
        raise ValueError('frozen selection/pilot identity changed')
    expected_methods = {name: admitted['selection']['methods'][name]['predictor_config'] for name in METHOD_IDS}
    expected_preparation = {name: admitted['selection']['methods'][name]['training_config'] for name in TRAINED_IDS}
    if _json_record(manifest.payload['methods']) != expected_methods or _json_record(manifest.payload['preparation_methods']) != expected_preparation:
        raise ValueError('frozen resolved method configurations changed')
    from .config import OperationalEnvelope
    from .planning import PilotManifest, plan_design
    pilot = PilotManifest(evidence.source_root/evidence.artifacts['pilot']['path'], admitted['pilot'])
    design = plan_design(pilot, OperationalEnvelope(**dict(pilot.payload['envelope'])), free_disk_bytes=manifest.payload.get('storage_capacity',{}).get('free_disk_bytes'), storage_path=manifest.payload.get('storage_destination'))
    if (manifest.payload['study_config']['preparations'], manifest.payload['study_config']['target_tasks']) != (design.payload['J'], design.payload['T']):
        raise ValueError('frozen J/T differs from admitted precision plan')
    if pilot.payload['envelope']['disk_bytes'] is None and _json_record(manifest.payload['storage_capacity']) != _json_record(design.payload['storage_capacity']):
        raise ValueError('frozen capacity snapshot differs from admitted precision plan')


def _integrity_watch_paths(root, manifest):
    files = [safe_member(root, path) for path in manifest.payload['scientific_manifest']['files']]
    directories = {root}
    for path in files:
        directories.update(parent for parent in path.parents if parent.is_relative_to(root))
    git_dir = Path(_git(root, 'rev-parse', '--absolute-git-dir'))
    files.extend(path for path in (git_dir/'HEAD', git_dir/'index', git_dir/'packed-refs') if path.exists())
    directories.add(git_dir)
    branch = subprocess.run(['git', '-C', str(root), 'symbolic-ref', '-q', 'HEAD'], capture_output=True, text=True)
    if branch.returncode == 0:
        ref = git_dir/branch.stdout.strip()
        if ref.is_file():
            files.append(ref)
        directories.update(parent for parent in ref.parents if parent.is_relative_to(git_dir) and parent.is_dir())
    return tuple(sorted(set(files)|directories))


def _integrity_signature(paths):
    result = []
    for path in paths:
        try:
            stat = path.stat()
        except OSError as exc:
            raise PermissionError('scientific integrity member disappeared') from exc
        result.append((stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return tuple(result)


def mandatory_cpu_test_ids(root):
    loader = unittest.TestLoader()
    suite = loader.discover(str(Path(root)/'tests/nonlinear'), top_level_dir=str(root))
    if loader.errors:
        raise ValueError('mandatory CPU test inventory could not be discovered')
    def leaves(value):
        if isinstance(value, unittest.TestSuite):
            for child in value:
                yield from leaves(child)
        else:
            yield value.id()
    return tuple(sorted(leaves(suite)))


def _read_gate(evidence, name):
    reference = ArtifactRef(**dict(evidence.artifacts[name]))
    path = safe_member(evidence.source_root, reference.path)
    if not path.is_file() or path.stat().st_size != reference.bytes or _hash_file(path) != reference.sha256:
        raise ValueError('scientific gate artifact checksum differs: '+name)
    payload = read_json(path)
    if payload.get('fixture') or payload.get('unit_fixture') or payload.get('confirmatory') is True:
        raise ValueError('fixture/smoke/protected artifact cannot supply preconfirmation gates')
    return payload, path


def validate_pilot_preparations(pilot, selected, root):
    """Validate paid full-size source preparations, not just pilot moments."""
    from .planning import pilot_root
    from .store import EvidenceStore
    config = validate_config(pilot['source_config'], Phase.PILOT)
    if config.max_outer_updates != selected['maximum_updates'] or config.study_id != selected['config']['study_id']:
        raise ValueError('pilot source budget/study differs from locked selection')
    expected_root = pilot_root(selected['selection_hash'], config.study_id)
    seen = {}
    for record in pilot['preparation_records']:
        preparation = record['preparation']
        key = RngKey(expected_root, Phase.PILOT, replicate=preparation)
        if record['source_key'] != key.as_dict() or record['unique_source_labels'] != 118784:
            raise ValueError('pilot source key/role/label budget invalid')
        if preparation in seen:
            if record['source_hash'] != seen[preparation]['source_hash'] or record['initializer_hashes'] != seen[preparation]['initializer_hashes']:
                raise ValueError('pilot extension changed its prepared assets')
            continue
        seen[preparation] = record
        path = safe_member(root, record['prepared_path'])
        if _hash_file(path) != record['prepared_sha256']:
            raise ValueError('pilot prepared-asset receipt changed')
        prepared = read_json(path)
        context = prepared['context']
        if context['source_config'] != config.as_dict() or context['key'] != key.as_dict() or context['selection_hash'] != selected['selection_hash'] or context['scientific_hash'] != pilot['scientific_hash']:
            raise ValueError('pilot preparation identity differs from resolved source procedure')
        if set(prepared['assets']) != set(METHOD_IDS) or any(asset['status'] != 'completed' for asset in prepared['assets'].values()):
            raise ValueError('pilot has missing/failed source preparation methods')
        for method_id in TRAINED_IDS:
            asset = prepared['assets'][method_id]
            if asset['training_config'] != selected['methods'][method_id]['training_config'] or asset['source_hash'] != record['source_hash']:
                raise ValueError('pilot trained procedure/source cohort changed')
            store = EvidenceStore.open(safe_member(root, asset['store_path']), asset['store_identity'])
            updates = [row['update'] for row in store.iter_rows() if row['kind'] == 'training_update']
            if sorted(updates) != list(range(1, config.max_outer_updates+1)):
                raise ValueError('pilot method did not complete its full frozen training budget')
            checkpoint = store.load_checkpoint(ArtifactRef(**asset['fitted_checkpoint']))
            if checkpoint.metadata['dtype'] != 'float64' or checkpoint.metadata['source_hash'] != record['source_hash'] or checkpoint.metadata['method_config'] != selected['methods'][method_id]['training_config']:
                raise ValueError('pilot fitted checkpoint is incompatible with its source procedure')
    if set(seen) != set(range(16 if len(pilot['initial_blocks']) == 2 else 24)):
        raise ValueError('pilot lacks the prescribed independent preparation blocks')


def _admit_gates(evidence, scientific_hash):
    from .planning import _load_pilot_rows, initial_halfwidths, load_pilot, plan_design, variance_block
    from .runtime import discover_runtime
    from .tuning import SelectionManifest, _current_rows, candidate_id, rank_candidates, training_adequacy
    if set(evidence.artifacts) != set(REQUIRED_GATES):
        raise ValueError('missing required scientific gate evidence')
    for name, module in tuple(sys.modules.items()):
        if name == 'prepared_learning' or name.startswith('prepared_learning.') or name == 'checks' or name.startswith('checks.'):
            origin = getattr(module, '__file__', None)
            if origin is not None and not Path(origin).resolve().is_relative_to(evidence.source_root):
                raise ValueError('loaded scientific module comes from a different source tree: '+name)
    gates, paths = {}, {}
    for name in REQUIRED_GATES:
        gates[name], paths[name] = _read_gate(evidence, name)
    environment = gates['environment']
    if environment.get('status') != 'ok' or not environment['environment']['torch'].get('cpu_float64'):
        raise ValueError('CPU float64/determinism environment gate did not pass')
    current = discover_runtime()
    if not current['torch'].get('cpu_float64') or current['packages'] != environment['environment']['packages'] or current['python'] != environment['environment']['python'] or current['machine'] != environment['environment']['machine']:
        raise ValueError('current numerical environment differs from tested pinned environment')
    inventory = gates['cpu_tests']
    validate_cpu_inventory(inventory, mandatory_cpu_test_ids(evidence.source_root))
    for name in ('cpu_tests', 'mechanism', 'calibration', 'selection', 'pilot', 'diagnostics'):
        if gates[name].get('scientific_hash') != scientific_hash:
            raise ValueError('stale scientific content in gate: '+name)
    historical = gates['historical_checks']
    if historical.get('status') != 'passed' or historical.get('new_historical_regressions') != 0 or historical.get('portable_core_failures') != 0 or historical.get('public_verifier_status') != 'passed' or historical.get('theory_status') != 'passed' or historical.get('geometry_status') != 'passed':
        raise ValueError('historical integrity/portable regression gates incomplete')
    mechanism = gates['mechanism']
    if mechanism.get('status') != 'completed' or mechanism['reference']['status'] != 'pass' or mechanism['adversarial']['status'] != 'pass' or mechanism['outer_gradient_checks']['status'] != 'pass' or set(mechanism['outer_gradient_checks']['methods']) != set(TRAINED_IDS):
        raise ValueError('independent mechanism/all-baseline outer-gradient gate incomplete')
    calibration = gates['calibration']
    if calibration.get('status') != 'completed' or calibration['decision']['action'] != 'launch_hpo' or calibration['forecast']['admission'] not in ('ADMITTED_WITHOUT_WALLTIME_CAP', 'ADMITTED_WITHIN_SUPPLIED_CAP'):
        raise ValueError('source-only calibration/resource admission unresolved')
    if set(row['method_id'] for row in calibration['stage_results'] if row['updates_completed'] == 20 and row['status'] == 'completed') != set(TRAINED_IDS):
        raise ValueError('missing actual20-update primary-shape calibration fits')
    selection = SelectionManifest(paths['selection'], gates['selection'])
    selected = selection.as_dict()
    if selected['status'] != 'resolved' or set(selected['methods']) != set(METHOD_IDS) or selected['maximum_updates'] not in (2000, 4000, 8000):
        raise ValueError('HPO/full-family budget or baseline adequacy unresolved')
    validate_config(selected['config'], Phase.HPO)
    for method_id in TRAINED_IDS:
        entry = selected['methods'][method_id]
        ranking = rank_candidates(entry['fits'], entry['cohort_ids'])
        if len(ranking) < 2 or ranking[0] != candidate_id(MethodConfig(**entry['training_config'])):
            raise ValueError('selected HPO winner lacks complete paired finalist fits: '+method_id)
        rows = _current_rows(entry)
        if any(row['status'] != 'completed' or row['updates_completed'] != selected['maximum_updates'] or row['unique_source_labels'] != 118784 for row in rows):
            raise ValueError('required HPO fit/source-label budget incomplete')
        adequacy = training_adequacy({row['preparation']: row['validation_trajectory'] for row in rows}, selected['maximum_updates'], entry['cohort_ids'])
        screens = entry.get('zero_penalty_screens', [])
        expected_screens = 2 if entry['predictor_config']['predictor_mode'] == 'zero' else 1
        if method_id in ('B7', 'B9') and (len(screens) != expected_screens or len(entry.get('svd_endpoints', [])) != len(entry['cohort_ids'])):
            raise ValueError('missing required same-checkpoint zero-penalty screen: '+method_id)
        if adequacy['trigger'] or any(check['code'] != 'ADEQUATE_SCREEN' for check in screens):
            raise ValueError('source training/baseline adequacy unresolved: '+method_id)
    pilot = load_pilot(paths['pilot'])
    if pilot.payload['selection_hash'] != selected['selection_hash'] or pilot.payload.get('selected_T') is None:
        raise ValueError('fresh extended variance pilot does not match locked selection')
    validate_pilot_preparations(pilot.as_dict(), selected, paths['pilot'].parent)
    raw = _load_pilot_rows(pilot)
    for block in pilot.payload['blocks']:
        reconstructed = variance_block([row for row in raw if row['preparation'] in block['preparation_ids']], pilot.payload['selected_T'])
        if reconstructed != _json_record(block):
            raise ValueError('pilot moments do not reconstruct from complete raw rows')
    if dict(pilot.payload['h']) != initial_halfwidths(pilot.payload['initial_blocks']):
        raise ValueError('pilot precision scales changed after initial128-task phase')
    diagnostics = gates['diagnostics']
    if diagnostics.get('status') != 'completed' or diagnostics.get('meta_trained') is not False or len(diagnostics.get('candidates', [])) != 36 or {row['preparation'] for row in diagnostics['candidates']} != {0, 1, 2, 3}:
        raise ValueError('source-only UNPREPARED_F diagnostic rate selection incomplete')
    from .config import RANDOM_RATES
    candidates = diagnostics['candidates']
    if {(row['preparation'], row['rate']) for row in candidates} != {(preparation, rate) for preparation in range(4) for rate in RANDOM_RATES}:
        raise ValueError('diagnostic rate candidate family is missing/duplicated')
    scores = []
    for rate in RANDOM_RATES:
        records = [row for row in candidates if row['rate'] == rate]
        if all(row['status'] == 'completed' for row in records):
            values = [row['mean_noisy_query_mse'] for row in records]
            if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in values):
                raise ValueError('nonfinite diagnostic selection score')
            scores.append((math.fsum(values)/4, content_hash({'rate': rate}), rate))
    if not scores or diagnostics['unprepared_F_rate'] != min(scores)[2]:
        raise ValueError('diagnostic rate does not reproduce source-only selection')
    return dict(gates, selection=selected, pilot=pilot.as_dict())


def immutable_manifest_write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.parent/('.pending-protocol-'+uuid.uuid4().hex)
    try:
        _write_bytes(pending, canonical_bytes(_json_record(payload)))
        os.chmod(pending, 0o444)
        try:
            os.link(pending, path)
        except FileExistsError as exc:
            raise ValueError('frozen manifest already exists; a new campaign/path is required') from exc
        _fsync_directory(path.parent)
    finally:
        pending.unlink(missing_ok=True)


def freeze(design: Design, evidence: GateEvidence, output: Path):
    if type(design) is not Design or type(evidence) is not GateEvidence or set(evidence.artifacts) != set(REQUIRED_GATES):
        raise ValueError('missing required scientific gate evidence')
    if Path(output).exists():
        raise ValueError('frozen manifest cannot be overwritten')
    if design.payload.get('status') != 'PLANNED' or design.payload.get('evidence_origin') != 'validated_pilot_manifest':
        raise ValueError('actual complete precision-planned design required')
    scientific = scientific_manifest(evidence.source_root, scientific_paths(evidence.source_root, strict=True))
    if _git(evidence.source_root, 'rev-parse', evidence.source_commit+'^{commit}') != evidence.source_commit:
        raise ValueError('record an immutable scientific source commit, not a moving reference')
    _validate_source_identity(scientific, evidence.source_commit, evidence.source_root)
    gates = _admit_gates(evidence, scientific['content_hash'])
    from .planning import PilotManifest, plan_design
    from .config import OperationalEnvelope
    pilot = PilotManifest(evidence.source_root/evidence.artifacts['pilot']['path'], gates['pilot'])
    envelope = OperationalEnvelope(**dict(pilot.payload['envelope']))
    planned = plan_design(pilot, envelope, free_disk_bytes=design.payload.get('storage_capacity',{}).get('free_disk_bytes'), storage_path=design.payload.get('storage_destination'))
    for name in ('J', 'T', 'C', 'margin', 'alpha', 'h', 'planning_variance', 'pilot_hash', 'selection_hash','forecast_storage_bytes','forecast_total_study_storage_bytes','storage_reservation','storage_capacity','storage_destination','available_confirmation_storage_bytes'):
        if _json_record(design.payload[name]) != _json_record(planned.payload[name]):
            raise ValueError('design differs from independently reconstructed pilot plan: '+name)
    from .planning import check_storage_admission
    storage_admission = check_storage_admission(planned,pilot.path.parent,envelope,destination=planned.payload['storage_destination'])
    selected = gates['selection']
    source_config = validate_config(selected['config'], Phase.HPO)
    from dataclasses import replace
    study = replace(source_config, phase=Phase.CONFIRM, preparations=design.payload['J'], target_tasks=design.payload['T'], max_outer_updates=selected['maximum_updates'])
    methods = {name: selected['methods'][name]['predictor_config'] for name in METHOD_IDS}
    validate_primary_contract(study.as_dict(), methods)
    existing_roots = set(DEVELOPMENT_ROOTS)
    for record in gates['pilot']['preparation_records']:
        existing_roots.add(record['source_key']['root'][1])
    for previous in (evidence.source_root/'protocol').rglob('*.json'):
        record = read_json(previous)
        if isinstance(record, dict) and isinstance(record.get('protected_root'), str):
            existing_roots.add(record['protected_root'])
            if record.get('campaign_role') == 'confirmation' and record.get('study_id') == study.study_id:
                raise ValueError('study identity already frozen; amendment needs a new identity/path/root')
    root = fresh_protected_root(existing_roots)
    payload = {'schema_version': 1, 'campaign_role': 'confirmation', 'study_id': study.study_id, 'study_config': study.as_dict(), 'methods': methods, 'preparation_methods': {name: selected['methods'][name]['training_config'] for name in TRAINED_IDS}, 'source_commit': evidence.source_commit, 'scientific_manifest': scientific, 'protected_root': root, 'development_roots': sorted(existing_roots), 'rng_policy': rng_spec(), 'design_hash': design.payload['design_hash'], 'selection_hash': selected['selection_hash'], 'pilot_hash': pilot.payload['pilot_hash'], 'gate_evidence': _json_record(evidence.artifacts), 'h': _json_record(design.payload['h']), 'environment': gates['environment']['environment'], 'envelope': _json_record(envelope), 'storage_capacity': _json_record(planned.payload['storage_capacity']), 'storage_destination': planned.payload['storage_destination'], 'storage_projection': storage_admission, 'inference': {'unit': 'independent_preparation', 'contrast': '0.98*R_b-R_F', 'C': 10, 'alpha': .05, 'procedure': 'approximate simultaneous95% two-sided Bonferroni Student intervals, dfJ-1', 'loss_units': 'noiseless_query_mse', 'precision_separate_from_statistical_verdict': True}, 'population_contract': {'generator_version': study.generator_version, 'dimension': 8, 'environment': 'positive-R-diagonal QR; O diag(4^(-r/7)) O^T', 'teacher': 'sqrt(24/13)*A*sin(omega*u^T*x+phase); u=Gaussian(Sigma)/norm; zero norm fails', 'x': 'N(0,I8)', 'A': [.5, 1.5], 'omega': [.75, 1.5], 'phase': 'uniform[-pi,pi]', 'observation_noise_sd': .2, 'train_query_truth': 'noisy observed labels only', 'target_query_truth': 'latent evaluator only', 'unique_source_labels': 118784}, 'checkpoint_rule': 'validation0/every250; min noisy-query MSE, ZERO first forB7/B9 ties then earliest update/configuration ID', 'inner_algorithm': 'five simultaneous old-state SGD updates; signed coordinate rates onlyB5; selected SGD/Adam onlyB8; no clipping/decay/momentum except specified Adam', 'failure_policy': 'every required unit terminal; finite outliers retained; missing/nonfinite results forbid complete-case primary inference; no fallback predictor', 'numerical_policy': {'dtype': 'float64', 'device': 'cpu', 'deterministic': True, 'jitter': 0., 'numerical_risk_resolution_allowance': 1e-9}, 'allowed_operational_changes': ['execution_microbatch_only_with_serial_equivalence_receipt; logical batch16 and keys/updates unchanged', 'deterministic resume at committed update/task boundaries', 'output relocation after actual destination-capacity admission; frozen scientific units/keys unchanged'], 'diagnostics': {'first_tasks': list(range(32)), 'steps': [0, 1, 2, 5, 10], 'kernel_inputs': 'first16 query inputs; full matrices retained', 'rate_inputs': 'first256 distinct source training inputs in canonical order', 'UNPREPARED_F_rate': gates['diagnostics']['unprepared_F_rate'], 'same_asset_ridge_positive_grid': [.001, .01, .1], 'frozen_original_U_inner_count': 41}, 'replay_subset': {'preparations': [0, 1], 'tasks': list(range(16)), 'methods': list(METHOD_IDS)}}
    payload['replay_tolerances'] = replay_tolerances()
    payload['protocol_hash'] = content_hash(payload)
    immutable_manifest_write(output, payload)
    return load_frozen(output)
