"""Stateless sinusoidal tasks and explicit observed/evaluator boundaries.

No historical Gaussian-linear generator is used. Only evaluator orchestration
may hold _EvaluatorCase; learning consumes exact observed record types.
"""
from dataclasses import dataclass, field, replace
import hashlib
import json
import math
from typing import TYPE_CHECKING

import numpy as np

from .config import GENERATOR_VERSION, Phase, StudyConfig, positive_integer

if TYPE_CHECKING:
    from .protocol import FrozenCapability


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def content_hash(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _typed(value):
    if type(value) is str and value:
        return ['text', value]
    if type(value) is int and value >= 0:
        return ['integer', value]
    raise ValueError('key components must be nonempty text or nonnegative integers')


@dataclass(frozen=True)
class RngKey:
    root: str | int
    phase: Phase
    replicate: int = 0
    task: int = 0
    stream: tuple[str | int, ...] = ()

    def __post_init__(self):
        _typed(self.root)
        try:
            object.__setattr__(self, 'phase', Phase(self.phase))
        except (TypeError, ValueError) as exc:
            raise ValueError('invalid key phase') from exc
        for name in ('replicate', 'task'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError('replicate/task must be nonnegative integers')
        if not isinstance(self.stream, tuple):
            raise ValueError('key stream must be an immutable tuple')
        for component in self.stream:
            _typed(component)

    def as_dict(self):
        return {'mapping_version': 1, 'generator': GENERATOR_VERSION, 'root': _typed(self.root), 'phase': self.phase.value, 'replicate': self.replicate, 'task': self.task, 'stream': [_typed(value) for value in self.stream]}

    @property
    def key_hash(self):
        return content_hash(self.as_dict())

    def child(self, *components):
        return replace(self, stream=self.stream+tuple(components))


def rng_for(key: RngKey) -> np.random.Generator:
    if type(key) is not RngKey:
        raise TypeError('RngKey required')
    words = np.frombuffer(bytes.fromhex(key.key_hash), dtype='<u4').tolist()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(words)))


def torch_seed(key: RngKey) -> int:
    digest = bytes.fromhex(key.child('torch-generator').key_hash)
    return int.from_bytes(digest[:8], 'little') & ((1 << 63)-1)


def rng_spec():
    return {'mapping_version': 1, 'generator': GENERATOR_VERSION, 'bit_generator': 'PCG64', 'seed_sequence': 'numpy.random.SeedSequence', 'numpy_version': np.__version__, 'key_encoding': 'canonical sorted compact UTF-8 typed JSON; SHA-256; eight little-endian uint32 entropy words', 'torch_seed': 'distinct torch-generator child; first eight SHA-256 bytes little-endian, low 63 bits'}


def _immutable(array, ndim):
    value = np.asarray(array)
    if value.dtype != np.dtype('float64') or value.ndim != ndim or not np.all(np.isfinite(value)):
        raise ValueError('finite float64 observation array of correct rank required')
    contiguous = np.ascontiguousarray(value)
    return np.frombuffer(contiguous.tobytes(), dtype=np.float64).reshape(value.shape)


def array_hash(array):
    value = np.asarray(array)
    if value.dtype.hasobject or not np.all(np.isfinite(value)):
        raise ValueError('unsafe/nonfinite array')
    canonical = np.ascontiguousarray(value.astype(value.dtype.newbyteorder('<'), copy=False))
    digest = hashlib.sha256(canonical_bytes({'shape': list(canonical.shape), 'dtype': canonical.dtype.str}))
    digest.update(canonical.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class ObservedSupport:
    X: np.ndarray
    y: np.ndarray
    role: str
    key: RngKey

    def __post_init__(self):
        object.__setattr__(self, 'X', _immutable(self.X, 2))
        object.__setattr__(self, 'y', _immutable(self.y, 1))
        if len(self.X) < 1 or self.X.shape[1] < 1 or len(self.y) != len(self.X) or type(self.key) is not RngKey:
            raise ValueError('invalid support dimensions/key')
        if self.role not in ('train', 'validation'):
            raise ValueError('observed source support requires a source role')

    @property
    def observation_hash(self):
        return content_hash({'X': array_hash(self.X), 'y': array_hash(self.y), 'role': self.role, 'key': self.key.key_hash})


@dataclass(frozen=True, slots=True)
class TargetSupport:
    X: np.ndarray
    y: np.ndarray
    role: str
    key: RngKey

    def __post_init__(self):
        object.__setattr__(self, 'X', _immutable(self.X, 2))
        object.__setattr__(self, 'y', _immutable(self.y, 1))
        if len(self.X) < 1 or self.X.shape[1] < 1 or len(self.y) != len(self.X) or type(self.key) is not RngKey:
            raise ValueError('invalid target support dimensions/key')
        if self.role not in ('exploratory_target', 'protected_target'):
            raise ValueError('target support requires an explicit target role')
        if (self.role == 'protected_target') != (self.key.phase == Phase.CONFIRM):
            raise ValueError('protected target key/role mismatch')

    @property
    def observation_hash(self):
        return content_hash({'X': array_hash(self.X), 'y': array_hash(self.y), 'role': self.role, 'key': self.key.key_hash})


SupportData = ObservedSupport | TargetSupport


def require_support(value) -> SupportData:
    if type(value) not in (ObservedSupport, TargetSupport):
        raise TypeError('exact observed support record required; truth/extra fields forbidden')
    return value


@dataclass(frozen=True, slots=True)
class QueryInputs:
    X: np.ndarray
    role: str
    key: RngKey

    def __post_init__(self):
        object.__setattr__(self, 'X', _immutable(self.X, 2))
        if len(self.X) < 1 or self.X.shape[1] < 1 or type(self.key) is not RngKey:
            raise ValueError('invalid query inputs')
        if self.role not in ('train', 'validation', 'exploratory_target', 'protected_target'):
            raise ValueError('invalid query role')
        if (self.role == 'protected_target') != (self.key.phase == Phase.CONFIRM and self.role not in ('train', 'validation')):
            raise ValueError('query role/protected key mismatch')

    @property
    def observation_hash(self):
        return content_hash({'X': array_hash(self.X), 'role': self.role, 'key': self.key.key_hash})


@dataclass(frozen=True, slots=True)
class SourceEpisode:
    support: ObservedSupport
    query_inputs: QueryInputs
    query_y: np.ndarray
    role: str
    key: RngKey

    def __post_init__(self):
        if type(self.support) is not ObservedSupport or type(self.query_inputs) is not QueryInputs:
            raise TypeError('source episode accepts observed records only')
        object.__setattr__(self, 'query_y', _immutable(self.query_y, 1))
        if self.role not in ('train', 'validation') or self.support.role != self.role or self.query_inputs.role != self.role:
            raise ValueError('source roles differ')
        if len(self.query_y) != len(self.query_inputs.X) or self.support.X.shape[1] != self.query_inputs.X.shape[1]:
            raise ValueError('source observation shape mismatch')
        if self.support.key != self.key.child('support') or self.query_inputs.key != self.key.child('query'):
            raise ValueError('source observation key mismatch')

    @property
    def observation_hash(self):
        return content_hash({'support': self.support.observation_hash, 'query': self.query_inputs.observation_hash, 'query_y': array_hash(self.query_y), 'key': self.key.key_hash})


@dataclass(frozen=True)
class SourceBank:
    train: tuple[SourceEpisode, ...]
    validation: tuple[SourceEpisode, ...]
    key: RngKey

    def __post_init__(self):
        if not self.train or not self.validation or not isinstance(self.train, tuple) or not isinstance(self.validation, tuple):
            raise ValueError('fixed disjoint source tuples required')
        seen = set()
        for role, episodes in (('train', self.train), ('validation', self.validation)):
            for episode in episodes:
                if type(episode) is not SourceEpisode or episode.role != role or episode.key.key_hash in seen:
                    raise ValueError('duplicate/unauthorized source episode')
                seen.add(episode.key.key_hash)

    @property
    def unique_labels(self):
        return sum(len(episode.support.y)+len(episode.query_y) for episodes in (self.train, self.validation) for episode in episodes)

    @property
    def source_hash(self):
        return content_hash({'train': [episode.observation_hash for episode in self.train], 'validation': [episode.observation_hash for episode in self.validation], 'key': self.key.key_hash})


@dataclass(frozen=True)
class _Environment:
    rotation: np.ndarray
    covariance: np.ndarray
    spectrum: np.ndarray
    r_diagonal: np.ndarray


def _environment(config: StudyConfig, key: RngKey):
    env_key = replace(key, task=0, stream=('environment',))
    rotation, triangular = np.linalg.qr(rng_for(env_key).normal(size=(config.d, config.d)))
    signs = np.where(np.diag(triangular) < 0, -1., 1.)
    rotation = rotation*signs
    spectrum = config.direction_decay**(-np.arange(config.d)/max(1, config.d-1))
    return _Environment(rotation, (rotation*spectrum)@rotation.T, spectrum, np.diag(triangular)*signs)


@dataclass(frozen=True)
class _Teacher:
    u: np.ndarray
    amplitude: float
    omega: float
    phase: float


def _direction_draw(config, key, environment):
    return environment.rotation@(np.sqrt(environment.spectrum)*rng_for(key.child('teacher', 'direction')).normal(size=config.d))


def _teacher(config, key):
    environment = _environment(config, key)
    vector = _direction_draw(config, key, environment)
    length = float(np.linalg.norm(vector))
    if length == 0 or not math.isfinite(length):
        raise ValueError('generator failure: numerically zero direction or nonfinite norm')
    return _Teacher(vector/length, float(rng_for(key.child('teacher', 'amplitude')).uniform(config.amplitude_min, config.amplitude_max)), float(rng_for(key.child('teacher', 'frequency')).uniform(config.omega_min, config.omega_max)), float(rng_for(key.child('teacher', 'phase')).uniform(-math.pi, math.pi)))


def _latent(teacher, X):
    return math.sqrt(24/13)*teacher.amplitude*np.sin(teacher.omega*(X@teacher.u)+teacher.phase)


def _observations(config, key, teacher, count):
    X = rng_for(key.child('inputs')).normal(size=(count, config.d))
    y = _latent(teacher, X)+config.noise_sd*rng_for(key.child('observation-noise')).normal(size=count)
    return X, y


def _protected_access(config, key, capability):
    if key.phase != Phase.CONFIRM or config.phase != Phase.CONFIRM:
        raise PermissionError('protected key and resolved confirmation config required')
    try:
        from .protocol import validate_capability
    except ImportError as exc:
        raise PermissionError('frozen manifest capability is unavailable') from exc
    validate_capability(capability, config, key)


def source_bank(config: StudyConfig, key: RngKey, capability=None) -> SourceBank:
    if key.phase == Phase.CONFIRM or config.phase == Phase.CONFIRM:
        _protected_access(config, key, capability)
    elif config.phase == Phase.CONFIRM_TEMPLATE:
        raise PermissionError('confirmation template cannot generate observations')
    groups = []
    for role, count, queries in (('train', config.train_tasks, config.train_queries), ('validation', config.validation_tasks, config.validation_queries)):
        episodes = []
        for index in range(count):
            task_key = replace(key, task=index, stream=('source', role))
            teacher = _teacher(config, task_key)
            support_key, query_key = task_key.child('support'), task_key.child('query')
            Xs, ys = _observations(config, support_key, teacher, config.support_size)
            Xq, yq = _observations(config, query_key, teacher, queries)
            episodes.append(SourceEpisode(ObservedSupport(Xs, ys, role, support_key), QueryInputs(Xq, role, query_key), yq, role, task_key))
        groups.append(tuple(episodes))
    return SourceBank(groups[0], groups[1], replace(key, task=0, stream=()))


def episode_ids(key: RngKey, update: int, logical_batch: int, train_tasks: int = 1024) -> tuple[int, ...]:
    if type(update) is not int or update < 0:
        raise ValueError('update must be a nonnegative integer')
    positive_integer(logical_batch, 'logical_batch')
    positive_integer(train_tasks, 'train_tasks')
    schedule = replace(key, task=0, stream=('minibatches', update))
    return tuple(int(rng_for(schedule.child('slot', slot)).integers(train_tasks)) for slot in range(logical_batch))


@dataclass(frozen=True, slots=True)
class _EvaluatorCase:
    support: TargetSupport
    query_inputs: QueryInputs
    _truth: np.ndarray
    _config: StudyConfig
    _key: RngKey
    _capability: object = None


EvaluatorCase = _EvaluatorCase


def _case(config, key, protected, capability=None):
    task_key = replace(key, stream=('target',))
    teacher = _teacher(config, task_key)
    Xs, ys = _observations(config, task_key.child('support'), teacher, config.support_size)
    query_key = task_key.child('query')
    Xq = rng_for(query_key.child('inputs')).normal(size=(config.target_queries, config.d))
    role = 'protected_target' if protected else 'exploratory_target'
    return _EvaluatorCase(TargetSupport(Xs, ys, role, task_key.child('support')), QueryInputs(Xq, role, query_key), _immutable(_latent(teacher, Xq), 1), config, key, capability)


def exploratory_case(config: StudyConfig, key: RngKey, role: Phase) -> EvaluatorCase:
    if Phase(role) in (Phase.CONFIRM, Phase.CONFIRM_TEMPLATE) or key.phase in (Phase.CONFIRM, Phase.CONFIRM_TEMPLATE) or config.phase in (Phase.CONFIRM, Phase.CONFIRM_TEMPLATE):
        raise PermissionError('exploratory generator cannot access protected domains')
    if key.phase != Phase(role):
        raise ValueError('exploratory role/key mismatch')
    return _case(config, key, False)


def protected_case(config: StudyConfig, key: RngKey, capability: 'FrozenCapability') -> EvaluatorCase:
    _protected_access(config, key, capability)
    return _case(config, key, True, capability)


def score_prediction(prediction: np.ndarray, case: EvaluatorCase) -> float:
    if type(case) is not _EvaluatorCase:
        raise TypeError('evaluator case required')
    if case._key.phase == Phase.CONFIRM:
        _protected_access(case._config, case._key, case._capability)
    values = np.asarray(prediction)
    if values.dtype != np.float64 or values.shape != case._truth.shape or not np.all(np.isfinite(values)):
        raise ValueError('finite float64 predictions matching query shape required')
    with np.errstate(over='raise', invalid='raise'):
        try:
            loss = float(np.mean((values-case._truth)**2))
        except FloatingPointError as exc:
            raise ValueError('nonfinite scorer loss') from exc
    if not math.isfinite(loss):
        raise ValueError('nonfinite scorer loss')
    return loss
