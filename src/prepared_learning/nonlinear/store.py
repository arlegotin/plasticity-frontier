"""Independent, atomic evidence journal and safe named-array checkpoints."""
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, is_dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
from types import MappingProxyType
import uuid

import numpy as np

from .config import METHOD_IDS, Phase
from .data import array_hash, canonical_bytes, content_hash


MAX_JSON_BYTES = 16*1024*1024
TERMINAL_STATUSES = ('completed', 'failed', 'invalid', 'incomplete', 'interrupted')


def _json_record(value):
    if is_dataclass(value):
        return {item.name: _json_record(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise ValueError('JSON record keys must be strings')
        return {key: _json_record(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_record(item) for item in value]
    if value is None or type(value) in (str, int, bool):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise ValueError('finite JSON values required; arrays belong in separate assets')


def _freeze_json(value):
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    return value


def _hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(65536), b''):
            digest.update(block)
    return digest.hexdigest()


def _sha(value, nullable=False):
    if nullable and value is None:
        return
    if type(value) is not str or not re.fullmatch('[0-9a-f]{64}', value):
        raise ValueError('SHA-256 identity required')


def _count(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')


def _fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_bytes(path, data):
    with Path(path).open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _atomic_json(path, value):
    path = Path(path)
    if path.exists():
        raise ValueError('immutable artifact already exists')
    pending = path.parent/('.pending-'+uuid.uuid4().hex)
    try:
        _write_bytes(pending, canonical_bytes(_json_record(value)))
        os.replace(pending, path)
        _fsync_directory(path.parent)
    finally:
        pending.unlink(missing_ok=True)


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON field')
        result[key] = value
    return result


def read_json(path):
    path = Path(path)
    if path.stat().st_size > MAX_JSON_BYTES:
        raise ValueError('JSON block exceeds bounded working size')
    with path.open() as stream:
        return json.load(stream, object_pairs_hook=_unique_pairs, parse_constant=lambda value: (_ for _ in ()).throw(ValueError('nonfinite JSON')))


def safe_member(root, relative):
    path = Path(relative)
    root = Path(root).resolve()
    if path.is_absolute() or '..' in path.parts or not path.parts:
        raise ValueError('artifact reference must stay inside evidence package')
    target = (root/path).resolve()
    if not target.is_relative_to(root):
        raise ValueError('artifact symlink escapes evidence package')
    return target


@dataclass(frozen=True)
class ArtifactRef:
    path: str
    sha256: str
    bytes: int
    kind: str

    def __post_init__(self):
        _sha(self.sha256)
        _count(self.bytes, 'bytes')
        if Path(self.path).is_absolute() or '..' in Path(self.path).parts:
            raise ValueError('artifact reference must be portable and relative')


@dataclass(frozen=True)
class LossRow:
    study_id: str
    phase: str
    preparation: int
    task: int
    method: str
    step: int
    status: str
    loss_mse: float | None
    query_count: int
    support_hash: str
    query_hash: str
    initializer_hash: str
    checkpoint_hash: str | None
    config_hash: str
    protocol_hash: str | None
    scientific_hash: str
    failure_reason: str | None = None
    loss_units: str = 'noiseless_query_mse'
    timing: Mapping = field(default_factory=dict)
    schema_version: int = field(default=1, init=False)
    kind: str = field(default='loss', init=False)

    def __post_init__(self):
        Phase(self.phase)
        for name in ('preparation', 'task', 'step'):
            _count(getattr(self, name), name)
        _count(self.query_count, 'query_count', 1)
        if not self.study_id or self.method not in METHOD_IDS or self.status not in ('completed', 'failed', 'invalid'):
            raise ValueError('invalid scientific row identity/status')
        for name in ('support_hash', 'query_hash', 'initializer_hash', 'config_hash', 'scientific_hash'):
            _sha(getattr(self, name))
        _sha(self.checkpoint_hash, nullable=True)
        _sha(self.protocol_hash, nullable=self.phase != Phase.CONFIRM.value)
        if self.status == 'completed':
            if type(self.loss_mse) not in (int, float) or not math.isfinite(self.loss_mse) or self.loss_mse < 0 or self.failure_reason is not None:
                raise ValueError('completed result requires finite nonnegative loss')
        elif self.loss_mse is not None or not isinstance(self.failure_reason, str) or not self.failure_reason:
            raise ValueError('failure needs explicit reason and unavailable loss')
        if self.loss_units != 'noiseless_query_mse':
            raise ValueError('unexpected primary loss units')
        object.__setattr__(self, 'timing', _freeze_json(_json_record(self.timing)))


@dataclass(frozen=True)
class TerminalRecord:
    study_id: str
    phase: str
    preparation: int
    method: str
    status: str
    failure_reason: str | None = None
    details: Mapping = field(default_factory=dict)
    schema_version: int = field(default=1, init=False)
    kind: str = field(default='terminal', init=False)

    def __post_init__(self):
        _count(self.preparation, 'preparation')
        Phase(self.phase)
        if self.method not in METHOD_IDS or self.status not in TERMINAL_STATUSES:
            raise ValueError('invalid terminal unit')
        if self.status != 'completed' and not self.failure_reason:
            raise ValueError('unsuccessful terminal requires a reason')
        object.__setattr__(self, 'details', _freeze_json(_json_record(self.details)))


@dataclass(frozen=True)
class TrainingRow:
    study_id: str
    phase: str
    preparation: int
    method: str
    update: int
    objective_half_mse: float
    gradient_norm: float
    wall_ns: int
    episode_ids: tuple[int, ...]
    source_hash: str
    method_config_hash: str
    timing: Mapping = field(default_factory=dict)
    schema_version: int = field(default=1, init=False)
    kind: str = field(default='training_update', init=False)

    def __post_init__(self):
        Phase(self.phase)
        _count(self.preparation, 'preparation')
        _count(self.update, 'update', 1)
        _count(self.wall_ns, 'wall_ns')
        if self.method not in METHOD_IDS or not self.study_id:
            raise ValueError('invalid training row identity')
        for value in (self.objective_half_mse, self.gradient_norm):
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError('finite nonnegative training diagnostics required')
        if not isinstance(self.episode_ids, (list, tuple)) or not self.episode_ids:
            raise ValueError('exact episode schedule required')
        for value in self.episode_ids:
            _count(value, 'episode ID')
        object.__setattr__(self, 'episode_ids', tuple(self.episode_ids))
        _sha(self.source_hash)
        object.__setattr__(self, 'timing', _freeze_json(_json_record(self.timing)))
        _sha(self.method_config_hash)


@dataclass(frozen=True)
class TrainingCheckpointRow:
    study_id: str
    phase: str
    preparation: int
    method: str
    update: int
    checkpoint_ref: Mapping
    source_hash: str
    method_config_hash: str
    schema_version: int = field(default=1, init=False)
    kind: str = field(default='training_checkpoint', init=False)

    def __post_init__(self):
        Phase(self.phase)
        _count(self.preparation, 'preparation')
        _count(self.update, 'update')
        if self.method not in METHOD_IDS or not self.study_id:
            raise ValueError('invalid training checkpoint identity')
        ArtifactRef(**self.checkpoint_ref)
        object.__setattr__(self, 'checkpoint_ref', _freeze_json(_json_record(self.checkpoint_ref)))
        _sha(self.source_hash)
        _sha(self.method_config_hash)


@dataclass(frozen=True)
class DiagnosticRow:
    study_id: str
    phase: str
    preparation: int
    task: int
    method: str
    status: str
    artifact: Mapping | None
    failure_reason: str | None = None
    schema_version: int = field(default=1, init=False)
    kind: str = field(default='diagnostic', init=False)

    def __post_init__(self):
        Phase(self.phase)
        _count(self.preparation, 'preparation')
        _count(self.task, 'task')
        if not self.study_id or self.method != 'F' or self.status not in ('completed', 'failed'):
            raise ValueError('invalid diagnostic unit')
        if self.status == 'completed':
            if self.artifact is None or self.failure_reason is not None:
                raise ValueError('completed diagnostic needs immutable artifact')
            ArtifactRef(**self.artifact)
            object.__setattr__(self, 'artifact', _freeze_json(_json_record(self.artifact)))
        elif self.artifact is not None or not self.failure_reason:
            raise ValueError('failed diagnostic needs explicit reason and no result')


@dataclass(frozen=True)
class Checkpoint:
    metadata: Mapping
    arrays: Mapping[str, np.ndarray]

    def __post_init__(self):
        metadata = _json_record(self.metadata)
        required = {'method_id', 'update', 'dtype', 'key_policy', 'source_hash', 'config_hash', 'scientific_hash', 'protocol_hash'}
        if not required <= set(metadata) or metadata['method_id'] not in METHOD_IDS or metadata['dtype'] != 'float64':
            raise ValueError('incomplete checkpoint identity')
        _count(metadata['update'], 'update')
        for name in ('source_hash', 'config_hash', 'scientific_hash'):
            _sha(metadata[name])
        _sha(metadata['protocol_hash'], nullable=True)
        copied = {}
        for name, array in self.arrays.items():
            if type(name) is not str or not name:
                raise ValueError('checkpoint arrays need names')
            value = np.asarray(array)
            if value.dtype.kind not in 'biufc' or not np.all(np.isfinite(value)):
                raise ValueError('safe finite checkpoint arrays required')
            contiguous = np.ascontiguousarray(value)
            copied[name] = np.frombuffer(contiguous.tobytes(), dtype=value.dtype).reshape(value.shape)
        object.__setattr__(self, 'arrays', MappingProxyType(copied))
        object.__setattr__(self, 'metadata', _freeze_json(metadata))


def _validated_row(value):
    if is_dataclass(value):
        value = _json_record(value)
    if not isinstance(value, dict) or value.get('schema_version') != 1:
        raise ValueError('versioned raw row required')
    payload = {key: item for key, item in value.items() if key not in ('schema_version', 'kind')}
    try:
        row = {'loss': LossRow, 'terminal': TerminalRecord, 'training_update': TrainingRow, 'training_checkpoint': TrainingCheckpointRow, 'diagnostic': DiagnosticRow}[value.get('kind')](**payload)
    except (KeyError, TypeError) as exc:
        raise ValueError('invalid raw evidence schema') from exc
    return _json_record(row)


def _row_key(row):
    if row['kind'] in ('training_update', 'training_checkpoint'):
        return canonical_bytes([row['kind'], row['phase'], row['preparation'], row['method'], row['update']])
    return canonical_bytes([row['kind'], row['phase'], row['preparation'], row.get('task'), row['method'], row.get('step')])


class EvidenceStore:
    def __init__(self, path, identity):
        self.path = Path(path).resolve()
        self.identity = _freeze_json(_json_record(identity))
        self._index = None

    @classmethod
    def create(cls, root, identity):
        identity = _json_record(identity)
        if not {'study_id', 'phase', 'config_hash', 'scientific_hash', 'protocol_hash'} <= set(identity):
            raise ValueError('complete store identity required')
        Phase(identity['phase'])
        for name in ('config_hash', 'scientific_hash'):
            _sha(identity[name])
        _sha(identity['protocol_hash'], nullable=identity['phase'] != Phase.CONFIRM.value)
        path = Path(root)
        path.mkdir(parents=True, exist_ok=False)
        for directory in ('blocks', 'journal', 'checkpoints', 'receipts'):
            (path/directory).mkdir()
        _write_bytes(path/'identity.json', canonical_bytes(identity))
        _write_bytes(path/'identity.sha256', _hash_file(path/'identity.json').encode())
        _fsync_directory(path)
        return cls(path, identity)

    @classmethod
    def open(cls, path, expected_identity):
        store = cls(path, expected_identity)
        with store.append_session():
            pass
        return store

    def _check_identity(self):
        if _hash_file(self.path/'identity.json') != (self.path/'identity.sha256').read_text() or read_json(self.path/'identity.json') != _json_record(self.identity):
            raise ValueError('store identity mismatch/corruption')

    def _verify_block(self, receipt):
        if content_hash(receipt['unit_id']) != receipt['block']:
            raise ValueError('journal unit identity mismatch')
        block = safe_member(self.path, 'blocks/'+receipt['block'])
        if _hash_file(block/'manifest.json') != receipt['manifest_sha256']:
            raise ValueError('block manifest corruption')
        manifest = read_json(block/'manifest.json')
        for relative, digest in manifest['files'].items():
            if _hash_file(safe_member(block, relative)) != digest:
                raise ValueError('committed block checksum corruption')
        rows = read_json(block/'records.json')
        if not isinstance(rows, list) or len(rows) != manifest['count']:
            raise ValueError('block record count mismatch')
        return [_validated_row(row) for row in rows]

    def _receipts(self):
        for path in sorted((self.path/'journal').glob('*.json')):
            yield path, read_json(path)

    def _terminal_check(self):
        path = self.path/'terminal.json'
        if not path.exists():
            return
        terminal = read_json(path)
        if terminal.get('sha256') != content_hash({key: value for key, value in terminal.items() if key != 'sha256'}) or terminal.get('status') not in TERMINAL_STATUSES:
            raise ValueError('terminal receipt content changed')
        actual = {path.name: _hash_file(path) for path, _ in self._receipts()}
        if terminal.get('journal') != actual or terminal.get('identity_hash') != _hash_file(self.path/'identity.json'):
            raise ValueError('terminal inventory/identity changed')

    @contextmanager
    def append_session(self):
        if self._index is not None:
            yield self
            return
        with (self.path/'.lock').open('a+b') as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError('evidence store is busy') from exc
            filename = None
            connection = None
            try:
                try:
                    self._check_identity()
                    descriptor, filename = tempfile.mkstemp(prefix='.index-', dir=self.path)
                    os.close(descriptor)
                    connection = sqlite3.connect(filename)
                    connection.execute('PRAGMA cache_size=-1024')
                    connection.execute('CREATE TABLE units (id BLOB PRIMARY KEY)')
                    connection.execute('CREATE TABLE preparation_blocks (preparation INTEGER, block TEXT, PRIMARY KEY (preparation, block)) WITHOUT ROWID')
                    for _, receipt in self._receipts():
                        rows = self._verify_block(receipt)
                        self._validate_rows_identity(rows)
                        try:
                            connection.executemany('INSERT INTO units VALUES (?)', [(_row_key(row),) for row in rows])
                            connection.executemany('INSERT INTO preparation_blocks VALUES (?, ?)', [(preparation, receipt['block']) for preparation in {row['preparation'] for row in rows}])
                        except sqlite3.IntegrityError as exc:
                            raise ValueError('duplicate scientific units in journal') from exc
                    self._terminal_check()
                except (OSError, KeyError, json.JSONDecodeError, sqlite3.Error) as exc:
                    from .runtime import OperationalLimitError, is_storage_exhaustion
                    if is_storage_exhaustion(exc):
                        raise OperationalLimitError('actual storage exhaustion while rebuilding evidence index; resume unchanged committed evidence') from exc
                    raise ValueError('missing/corrupt committed evidence') from exc
                self._index = connection
                yield self
            finally:
                self._index = None
                if connection is not None:
                    connection.close()
                if filename is not None:
                    Path(filename).unlink(missing_ok=True)
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def _validate_rows_identity(self, rows):
        for row in rows:
            if any(row[name] != self.identity[name] for name in ('study_id', 'phase')):
                raise ValueError('row belongs to another study/phase')
            if row['kind'] == 'loss' and any(row[name] != self.identity[name] for name in ('config_hash', 'scientific_hash', 'protocol_hash')):
                raise ValueError('row scientific identity differs')

    def commit_block(self, unit_id, rows, assets):
        if not isinstance(unit_id, str) or not unit_id:
            raise ValueError('nonempty block unit ID required')
        prepared = [_validated_row(row) for row in rows]
        self._validate_rows_identity(prepared)
        with self.append_session():
            if (self.path/'terminal.json').exists():
                raise ValueError('terminal store is immutable')
            block_id = content_hash(unit_id)
            journal = self.path/'journal'/(block_id+'.json')
            if journal.exists():
                raise ValueError('block already committed')
            keys = [_row_key(row) for row in prepared]
            if len(set(keys)) != len(keys) or any(self._index.execute('SELECT 1 FROM units WHERE id=?', (key,)).fetchone() for key in keys):
                raise ValueError('duplicate scientific unit/method')
            final = self.path/'blocks'/block_id
            if final.exists():
                os.replace(final, self.path/'blocks'/('.uncommitted-'+uuid.uuid4().hex))
            pending = Path(tempfile.mkdtemp(prefix='.pending-', dir=self.path/'blocks'))
            _write_bytes(pending/'records.json', canonical_bytes(prepared))
            (pending/'assets').mkdir()
            self._write_arrays(pending/'assets', assets)
            files = {str(path.relative_to(pending)): _hash_file(path) for path in pending.rglob('*') if path.is_file()}
            _write_bytes(pending/'manifest.json', canonical_bytes({'schema_version': 1, 'files': files, 'count': len(prepared)}))
            _fsync_directory(pending)
            os.replace(pending, final)
            _fsync_directory(final.parent)
            receipt = {'schema_version': 1, 'unit_id': unit_id, 'block': block_id, 'manifest_sha256': _hash_file(final/'manifest.json')}
            _atomic_json(journal, receipt)
            self._index.executemany('INSERT INTO units VALUES (?)', [(key,) for key in keys])
            self._index.executemany('INSERT INTO preparation_blocks VALUES (?, ?)', [(preparation, block_id) for preparation in {row['preparation'] for row in prepared}])
            return ArtifactRef(str(journal.relative_to(self.path)), _hash_file(journal), journal.stat().st_size, 'block')

    @staticmethod
    def _write_arrays(directory, arrays):
        mapping = {}
        for name, array in arrays.items():
            if type(name) is not str or not name:
                raise ValueError('asset arrays need names')
            value = np.asarray(array)
            if value.dtype.kind not in 'biufc' or not np.all(np.isfinite(value)):
                raise ValueError('safe finite asset arrays required')
            filename = content_hash(name)+'.npy'
            with (directory/filename).open('xb') as stream:
                np.save(stream, value, allow_pickle=False)
                stream.flush()
                os.fsync(stream.fileno())
            mapping[name] = filename
        _write_bytes(directory/'names.json', canonical_bytes(mapping))
        _fsync_directory(directory)
        return mapping

    def iter_rows(self, *, preparation=None):
        if preparation is not None:
            _count(preparation, 'preparation')
        with self.append_session():
            if preparation is None:
                for _, receipt in self._receipts():
                    yield from self._verify_block(receipt)
            else:
                blocks = self._index.execute('SELECT block FROM preparation_blocks WHERE preparation=? ORDER BY block', (preparation,))
                for (block_id,) in blocks:
                    receipt = read_json(self.path/'journal'/(block_id+'.json'))
                    if receipt['block'] != block_id:
                        raise ValueError('indexed journal block identity changed')
                    for row in self._verify_block(receipt):
                        if row['preparation'] == preparation:
                            yield row

    def save_checkpoint(self, checkpoint):
        if type(checkpoint) is not Checkpoint:
            raise TypeError('validated checkpoint required')
        descriptor = {'metadata': _json_record(checkpoint.metadata), 'arrays': {name: array_hash(value) for name, value in checkpoint.arrays.items()}}
        artifact_id = content_hash(descriptor)
        final = self.path/'checkpoints'/artifact_id
        with self.append_session():
            if (self.path/'terminal.json').exists():
                raise ValueError('terminal store is immutable')
            if not final.exists():
                pending = Path(tempfile.mkdtemp(prefix='.pending-', dir=final.parent))
                (pending/'assets').mkdir()
                mapping = self._write_arrays(pending/'assets', checkpoint.arrays)
                files = {str(path.relative_to(pending)): _hash_file(path) for path in pending.rglob('*') if path.is_file()}
                manifest = {'schema_version': 1, 'descriptor': descriptor, 'files': files, 'array_files': mapping}
                _write_bytes(pending/'manifest.json', canonical_bytes(manifest))
                _fsync_directory(pending)
                os.replace(pending, final)
                _fsync_directory(final.parent)
            manifest_path = final/'manifest.json'
            ref = ArtifactRef(str(manifest_path.relative_to(self.path)), _hash_file(manifest_path), manifest_path.stat().st_size, 'checkpoint')
            self.load_checkpoint(ref)
            return ref

    def load_checkpoint(self, ref):
        path = safe_member(self.path, ref.path)
        if path.stat().st_size != ref.bytes or _hash_file(path) != ref.sha256:
            raise ValueError('checkpoint manifest identity mismatch')
        manifest = read_json(path)
        if path.parent.name != content_hash(manifest['descriptor']):
            raise ValueError('checkpoint directory content identity mismatch')
        for relative, digest in manifest['files'].items():
            if _hash_file(safe_member(path.parent, relative)) != digest:
                raise ValueError('checkpoint asset checksum mismatch')
        arrays = {name: np.load(safe_member(path.parent, 'assets/'+filename), allow_pickle=False) for name, filename in manifest['array_files'].items()}
        if {name: array_hash(value) for name, value in arrays.items()} != manifest['descriptor']['arrays']:
            raise ValueError('checkpoint array identity mismatch')
        return Checkpoint(manifest['descriptor']['metadata'], arrays)

    def finalize(self, status):
        if status not in TERMINAL_STATUSES:
            raise ValueError('invalid final status')
        with self.append_session():
            path = self.path/'terminal.json'
            if path.exists():
                terminal = read_json(path)
                if terminal['status'] != status:
                    raise ValueError('terminal status is immutable')
            else:
                terminal = {'schema_version': 1, 'status': status, 'identity_hash': _hash_file(self.path/'identity.json'), 'journal': {path.name: _hash_file(path) for path, _ in self._receipts()}}
                terminal['sha256'] = content_hash(terminal)
                _atomic_json(path, terminal)
            return ArtifactRef('terminal.json', _hash_file(path), path.stat().st_size, 'terminal')

    def record_command(self, argv, cwd, exit_code, stdout, stderr, times):
        payload = {'argv': list(argv), 'cwd': str(cwd), 'exit_code': exit_code, 'stdout': stdout, 'stderr': stderr, 'times': times}
        name = content_hash(_json_record(payload))+'.json'
        with self.append_session():
            path = self.path/'receipts'/name
            if not path.exists():
                _atomic_json(path, payload)
            return ArtifactRef(str(path.relative_to(self.path)), _hash_file(path), path.stat().st_size, 'command')
