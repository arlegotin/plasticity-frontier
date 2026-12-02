"""Functional initialized states in the specified independent inner coordinates."""
from collections.abc import Mapping
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as functional

from .config import MethodConfig
from .data import QueryInputs, RngKey, torch_seed


MetaState = Mapping[str, torch.Tensor]
TaskState = Mapping[str, torch.Tensor]


@dataclass(frozen=True)
class ParameterCounts:
    inner_scalars: int
    meta_scalars: int
    meta_rate_scalars: int
    frozen_scalars: int
    initializer_scalars: int


@dataclass(frozen=True)
class Trajectory:
    states: Mapping[int, TaskState]
    predictions: Mapping[int, torch.Tensor]


def initialize_meta(method: MethodConfig, key: RngKey, dtype=torch.float64, device='cpu') -> MetaState:
    if dtype not in (torch.float64, 'float64') or str(device) != 'cpu':
        raise ValueError('reference initialization requires CPU float64')
    generator = torch.Generator(device='cpu')
    generator.manual_seed(torch_seed(key.child('initialization', method.method_id)))
    width, p = method.width, method.input_dimension+1
    learned = method.method_id not in ('B0', 'B8')

    def normal(shape, std):
        return (torch.randn(shape, generator=generator, dtype=torch.float64, device='cpu')*std).requires_grad_(learned)

    def gamma():
        return torch.tensor(math.log(math.expm1(1.)), dtype=torch.float64, requires_grad=True)

    if method.method_id == 'B0':
        return {}
    if method.method_id in ('F', 'B3', 'B6'):
        return {'U': normal((width-1, p), 1/math.sqrt(p)), 'gamma': gamma()}
    if method.method_id == 'B1':
        return {'U': normal((width, p), 1/math.sqrt(p))}
    if method.method_id == 'B2':
        return {'U': normal((width//2, p), 1/math.sqrt(p)), 'h': normal((width//2,), 1/math.sqrt(width))}
    if method.method_id == 'B7':
        return {'U': normal((width, p), 1/math.sqrt(p)), 'gamma': gamma()}
    if method.method_id == 'B9':
        return {'H': (torch.eye(method.input_dimension, dtype=torch.float64)/math.sqrt(method.input_dimension)).requires_grad_()}
    meta = {'V': normal((width, p), 1/math.sqrt(p)), 'a': normal((width,), 1/math.sqrt(width))}
    if method.method_id == 'B5':
        if method.inner_rate is None:
            raise ValueError('Meta-SGD needs its candidate initial rate')
        meta['alpha'] = torch.full((width*(p+1),), method.inner_rate, dtype=torch.float64, requires_grad=True)
    return meta


def initial_c(meta: MetaState):
    c = functional.softplus(meta['gamma'])
    if not bool(torch.isfinite(c)) or not bool(c > 0):
        raise FloatingPointError('positive initialization c is not representable in float64')
    return c


def construct_task(method: MethodConfig, meta: MetaState, training: bool) -> TaskState:
    width, p = method.width, method.input_dimension+1
    if method.method_id == 'B0':
        shapes = {}
    elif method.method_id in ('F', 'B3', 'B6', 'B7'):
        shapes = {'U': (width-int(method.method_id != 'B7'), p), 'gamma': ()}
    elif method.method_id == 'B1':
        shapes = {'U': (width, p)}
    elif method.method_id == 'B2':
        shapes = {'U': (width//2, p), 'h': (width//2,)}
    elif method.method_id == 'B9':
        shapes = {'H': (method.input_dimension, method.input_dimension)}
    else:
        shapes = {'V': (width, p), 'a': (width,)}
        if method.method_id == 'B5':
            shapes['alpha'] = (width*(p+1),)
    if not isinstance(meta, Mapping) or set(meta) != set(shapes):
        raise ValueError('initializer has undeclared or missing meta coordinates')
    if any(not isinstance(meta[name], torch.Tensor) or tuple(meta[name].shape) != shape for name, shape in shapes.items()):
        raise ValueError('initializer tensor shapes differ from method contract')
    for value in meta.values():
        if value.dtype != torch.float64 or value.device.type != 'cpu' or not bool(torch.isfinite(value).all()):
            raise ValueError('finite CPU float64 initializer required')
    zeros = lambda shape: torch.zeros(shape, dtype=torch.float64, requires_grad=True)
    if method.method_id == 'B0':
        return {}
    if method.method_id == 'F':
        state = {'V': torch.cat((meta['U'], zeros((1, p)))), 'a': torch.cat((zeros((width-1,)), initial_c(meta).reshape(1)))}
    elif method.method_id == 'B1':
        state = {'V': meta['U'].clone(), 'a': zeros((width,))}
    elif method.method_id == 'B2':
        state = {'V': torch.cat((meta['U'], meta['U'])), 'a': torch.cat((meta['h'], -meta['h']))}
    elif method.method_id == 'B3':
        state = {'V': meta['U'].clone(), 'a': zeros((width-1,)), 'w': zeros((p,)), 'b': initial_c(meta)}
    elif method.method_id in ('B4', 'B5', 'B8'):
        state = {'V': meta['V'].clone(), 'a': meta['a'].clone()}
    else:
        raise ValueError('coefficient/dual task construction belongs to its method solver')
    if not training:
        return {name: value.detach().clone().requires_grad_(True) for name, value in state.items()}
    return {name: value if value.requires_grad else value.clone().requires_grad_(True) for name, value in state.items()}


def augment(X: torch.Tensor):
    return torch.cat((X, torch.ones((*X.shape[:-1], 1), dtype=X.dtype, device=X.device)), dim=-1)


def predict_q(state: TaskState, q: torch.Tensor):
    if set(state) not in ({'V', 'a'}, {'V', 'a', 'w', 'b'}):
        raise ValueError('neural state must contain only declared inner coordinates')
    if state['V'].ndim != 2 or state['a'].shape != (state['V'].shape[0],) or state['V'].shape[-1] != q.shape[-1]:
        raise ValueError('invalid neural state/input shapes')
    result = torch.tanh(q@state['V'].T)@state['a']
    if 'w' in state:
        if state['w'].shape != (q.shape[-1],) or state['b'].numel() != 1:
            raise ValueError('invalid linear-floor branch')
        result = result+state['b']*(q@state['w'])
    return result


def predict_neural(state: TaskState, inputs: QueryInputs):
    if type(inputs) is not QueryInputs:
        raise TypeError('prediction requires query inputs, without labels/truth')
    if any(value.dtype != torch.float64 or value.device.type != 'cpu' for value in state.values()):
        raise ValueError('prediction reference requires CPU float64 state')
    X = torch.tensor(inputs.X, dtype=torch.float64, device='cpu')
    return predict_q(state, augment(X))


def parameter_counts(method: MethodConfig, meta: MetaState, state: TaskState | None) -> ParameterCounts:
    initialized = sum(value.numel() for value in meta.values())
    learned = 0 if method.method_id in ('B0', 'B8') else initialized
    rates = meta['alpha'].numel() if method.method_id == 'B5' else 0
    if state is not None:
        if method.method_id in ('B6', 'B7'):
            inner = state['coef'].numel() if state else 0
        elif method.method_id == 'B9':
            inner = state['dual'].numel() if state else 0
        else:
            inner = sum(value.numel() for value in state.values())
    elif method.method_id == 'B0':
        inner = 0
    elif method.method_id == 'B6':
        inner = method.width-1+method.input_dimension+1
    elif method.method_id == 'B7':
        inner = method.width+method.input_dimension+1
    elif method.method_id == 'B9':
        inner = 16
    else:
        inner = method.width*(method.input_dimension+2)
    frozen = initialized if method.method_id in ('B6', 'B7', 'B9') and (state is None or state) else 0
    return ParameterCounts(inner, learned, rates, frozen, initialized-rates)
