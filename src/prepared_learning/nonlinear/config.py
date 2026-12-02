"""Strict, immutable contracts for the new study; independent of Torch."""
from dataclasses import asdict, dataclass, fields
from enum import Enum
import json
import math
from pathlib import Path
import re
from collections.abc import Mapping


METHOD_IDS = ('F', 'B0', 'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B9')
TRAINED_IDS = ('F', 'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B9')
COMPARATOR_IDS = tuple(method for method in METHOD_IDS if method != 'F')
DEVELOPMENT_ROOTS = ('HPO2026110301', 'mechanism2026110302', 'variance-pilot2026110303', 'diagnostics2026110304')
GENERATOR_VERSION = 'nonlinear_sinusoid_v1'
OUTER_RATES = (1e-4, 3e-4, 1e-3)
INNER_RATES = (1e-3, 1e-2, 1e-1)
RANDOM_RATES = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.)


class Phase(str, Enum):
    EXPLORE = 'explore'
    SMOKE = 'smoke'
    CONFIRM_TEMPLATE = 'confirm_template'
    CONFIRM = 'confirmation'
    FIXTURE = 'fixture'
    MECHANISM = 'mechanism'
    CALIBRATION = 'calibration'
    HPO = 'hpo'
    PILOT = 'pilot'
    DIAGNOSTICS = 'diagnostics'
    SHIFT = 'shift'


def positive_integer(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f'{name} must be a positive integer')


def finite_number(value, name, *, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f'{name} must be a finite'+(' positive' if positive else '')+' number')


@dataclass(frozen=True)
class MethodConfig:
    method_id: str
    input_dimension: int = 8
    width: int = 32
    steps: int = 5
    outer_rate: float | None = None
    inner_rate: float | None = None
    penalty: float | None = None
    predictor_mode: str = 'fitted'
    optimizer_name: str = 'sgd'

    def __post_init__(self):
        if self.method_id not in METHOD_IDS:
            raise ValueError('unknown nonlinear method')
        for name in ('input_dimension', 'width', 'steps'):
            positive_integer(getattr(self, name), name)
        if self.width < 2 or self.width % 2:
            raise ValueError('complete method family needs an even width >= 2')
        for name in ('outer_rate', 'inner_rate', 'penalty'):
            value = getattr(self, name)
            if value is not None:
                finite_number(value, name, positive=True)
        if self.predictor_mode not in ('fitted', 'zero'):
            raise ValueError('invalid predictor mode')
        if self.predictor_mode == 'zero':
            if self.method_id not in ('B0', 'B7', 'B9') or self.inner_rate is not None or self.penalty is not None:
                raise ValueError('zero mode has no active penalty or adaptation rate')
        if self.optimizer_name not in ('sgd', 'adam') or (self.optimizer_name == 'adam' and self.method_id != 'B8'):
            raise ValueError('inner Adam is only admissible for RANDOM_OPT')
        if self.method_id not in ('B7', 'B9') and self.penalty is not None:
            raise ValueError('ridge penalty is inapplicable to this method')

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class StudyConfig:
    schema_version: int = 1
    study_id: str = 'nonlinear_v1'
    phase: Phase = Phase.EXPLORE
    d: int = 8
    width: int = 32
    support_size: int = 16
    steps: int = 5
    train_tasks: int = 1024
    validation_tasks: int = 256
    target_tasks: int | None = 512
    train_queries: int = 64
    validation_queries: int = 128
    target_queries: int = 256
    logical_meta_batch: int = 16
    execution_microbatch: int = 1
    max_outer_updates: int = 2000
    validation_every: int = 250
    checkpoint_every: int = 250
    checkpoint_seconds: float = 60.
    methods: tuple[str, ...] = METHOD_IDS
    contrasts: int = 10
    margin: float = .02
    alpha: float = .05
    preparations: int | None = None
    dtype: str = 'float64'
    device: str = 'cpu'
    deterministic: bool = True
    generator_version: str = GENERATOR_VERSION
    noise_sd: float = .2
    direction_decay: float = 4.
    amplitude_min: float = .5
    amplitude_max: float = 1.5
    omega_min: float = .75
    omega_max: float = 1.5

    def __post_init__(self):
        try:
            object.__setattr__(self, 'phase', Phase(self.phase))
        except (TypeError, ValueError) as exc:
            raise ValueError('unknown data phase') from exc
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError('unsupported nonlinear schema')
        if not isinstance(self.study_id, str) or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}', self.study_id):
            raise ValueError('invalid study identity')
        for name in ('d', 'width', 'support_size', 'steps', 'train_tasks', 'validation_tasks', 'train_queries', 'validation_queries', 'target_queries', 'logical_meta_batch', 'execution_microbatch', 'max_outer_updates', 'validation_every', 'checkpoint_every', 'contrasts'):
            positive_integer(getattr(self, name), name)
        for name in ('preparations', 'target_tasks'):
            if getattr(self, name) is not None:
                positive_integer(getattr(self, name), name)
        for name in ('checkpoint_seconds', 'margin', 'alpha', 'noise_sd', 'direction_decay', 'amplitude_min', 'amplitude_max', 'omega_min', 'omega_max'):
            finite_number(getattr(self, name), name, positive=True)
        if self.execution_microbatch > self.logical_meta_batch:
            raise ValueError('execution microbatch exceeds logical batch')
        if not isinstance(self.methods, (list, tuple)) or tuple(self.methods) != METHOD_IDS:
            raise ValueError('exact ordered eleven-method family is required')
        object.__setattr__(self, 'methods', tuple(self.methods))
        if (self.contrasts, self.margin, self.alpha) != (10, .02, .05):
            raise ValueError('primary multiplicity/margin/alpha require a new contract')
        if self.dtype != 'float64' or self.device != 'cpu' or self.deterministic is not True:
            raise ValueError('primary numerical policy is deterministic CPU float64')
        if self.generator_version != GENERATOR_VERSION:
            raise ValueError('unknown population generator')
        if self.phase != Phase.FIXTURE:
            if (self.d, self.width, self.support_size, self.steps) != (8, 32, 16, 5):
                raise ValueError('primary/smoke architecture must be d8/m32/n16/K5')
            if (self.noise_sd, self.direction_decay, self.amplitude_min, self.amplitude_max, self.omega_min, self.omega_max) != (.2, 4., .5, 1.5, .75, 1.5):
                raise ValueError('population change requires a recorded new contract')
            if (self.train_queries, self.validation_queries, self.target_queries) != (64, 128, 256):
                raise ValueError('query counts differ from declared population design')
            expected = (16, 8, 2, 20) if self.phase == Phase.SMOKE else (1024, 256, 16, self.max_outer_updates)
            if (self.train_tasks, self.validation_tasks, self.logical_meta_batch, self.max_outer_updates) != expected:
                raise ValueError('source counts or logical batch differ from phase contract')
            if self.phase == Phase.SMOKE and self.target_tasks != 8:
                raise ValueError('smoke needs eight exploratory target-like tasks')
            if (self.validation_every, self.checkpoint_every, self.checkpoint_seconds) != (250, 250, 60.):
                raise ValueError('validation/checkpoint policy requires the declared cadence')
        if self.width < 2 or self.width % 2:
            raise ValueError('method family requires even width')
        if self.phase == Phase.CONFIRM_TEMPLATE and (self.preparations is not None or self.target_tasks is not None):
            raise ValueError('template cannot invent a planned J or T')
        if self.phase == Phase.CONFIRM and (self.preparations is None or self.preparations < 24 or self.target_tasks not in (128, 256, 512, 1024, 2048)):
            raise ValueError('confirmation requires a planned J>=24 and admissible T')

    @property
    def inner_scalar_count(self):
        return self.width * (self.d + 2)

    @property
    def unique_source_labels(self):
        return self.train_tasks*(self.support_size+self.train_queries)+self.validation_tasks*(self.support_size+self.validation_queries)

    def as_dict(self):
        value = asdict(self)
        value['phase'] = self.phase.value
        value['methods'] = list(self.methods)
        return value


def validate_config(raw: Mapping, phase: Phase | None = None) -> StudyConfig:
    if not isinstance(raw, Mapping) or set(raw)-{field.name for field in fields(StudyConfig)}:
        raise ValueError('unknown fields or invalid nonlinear configuration')
    try:
        config = StudyConfig(**raw)
    except TypeError as exc:
        raise ValueError('invalid nonlinear configuration types') from exc
    if phase is not None and config.phase != Phase(phase):
        raise ValueError('configuration is not authorized for this phase')
    return config


def load_config(path: Path) -> StudyConfig:
    with Path(path).open() as stream:
        value = json.load(stream, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f'nonfinite JSON: {value}')))
    return validate_config(value)


@dataclass(frozen=True)
class OperationalEnvelope:
    ram_bytes: int
    disk_bytes: int | None
    intraop_threads: int
    interop_threads: int = 1
    execution_microbatch: int = 1
    walltime_seconds: float | None = None

    def __post_init__(self):
        for name in ('ram_bytes', 'intraop_threads', 'interop_threads', 'execution_microbatch'):
            positive_integer(getattr(self, name), name)
        if self.disk_bytes is not None:
            positive_integer(self.disk_bytes, 'disk_bytes')
        if self.walltime_seconds is not None:
            finite_number(self.walltime_seconds, 'walltime_seconds', positive=True)
