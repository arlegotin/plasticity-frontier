"""Simultaneous functional support updates, with serial and batched references."""
import math
from collections.abc import Sequence

import torch

from .config import MethodConfig
from .data import QueryInputs, SourceEpisode, SupportData, require_support
from .models import MetaState, TaskState, Trajectory, augment, construct_task, predict_neural, predict_q


def _validate_steps(steps):
    if type(steps) is not int or steps < 0:
        raise ValueError('adaptation steps must be a nonnegative integer')


def _coordinate_rates(method, meta, state, training, batched):
    if method.method_id != 'B5':
        if method.inner_rate is None:
            raise ValueError('a source-selected positive inner rate is required')
        return {name: method.inner_rate for name in state}
    alpha = meta['alpha'] if training else meta['alpha'].detach()
    rates = {}
    cursor = 0
    for name, value in state.items():
        shape = value.shape[1:] if batched else value.shape
        count = math.prod(shape)
        part = alpha[cursor:cursor+count].reshape(shape)
        rates[name] = part.unsqueeze(0) if batched else part
        cursor += count
    if cursor != alpha.numel():
        raise ValueError('Meta-SGD coordinate order/count mismatch')
    return rates


def _adapt_core(method, meta, state, loss_fn, steps, training, batched=False):
    _validate_steps(steps)
    rates = _coordinate_rates(method, meta, state, training, batched)
    first_moments = {name: torch.zeros_like(value) for name, value in state.items()}
    second_moments = {name: torch.zeros_like(value) for name, value in state.items()}
    for index in range(1, steps+1):
        loss = loss_fn(state)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('nonfinite support loss')
        gradient = dict(zip(state, torch.autograd.grad(loss, tuple(state.values()), create_graph=training)))
        if any(not bool(torch.isfinite(value).all()) for value in gradient.values()):
            raise FloatingPointError('nonfinite support gradient')
        if method.method_id == 'B8' and method.optimizer_name == 'adam':
            # All moments and gradients come from the old task state. No carryover.
            first_moments = {name: .9*first_moments[name]+.1*gradient[name] for name in state}
            second_moments = {name: .999*second_moments[name]+.001*gradient[name].square() for name in state}
            next_state = {name: value-rates[name]*(first_moments[name]/(1-.9**index))/((second_moments[name]/(1-.999**index)).sqrt()+1e-8) for name, value in state.items()}
        else:
            next_state = {name: value-rates[name]*gradient[name] for name, value in state.items()}
        if any(not bool(torch.isfinite(value).all()) for value in next_state.values()):
            raise FloatingPointError('nonfinite adapted parameter')
        state = next_state if training else {name: value.detach().requires_grad_(True) for name, value in next_state.items()}
    return state


def adapt_neural(method: MethodConfig, meta: MetaState, support: SupportData, steps: int, training: bool) -> TaskState:
    require_support(support)
    if support.X.shape[1] != method.input_dimension:
        raise ValueError('support dimension differs from method')
    state = construct_task(method, meta, training)
    q = augment(torch.tensor(support.X, dtype=torch.float64, device='cpu'))
    y = torch.tensor(support.y, dtype=torch.float64, device='cpu')
    return _adapt_core(method, meta, state, lambda current: (predict_q(current, q)-y).square().mean()/2, steps, training)


def adapt_serial(method: MethodConfig, meta: MetaState, episodes: Sequence[SourceEpisode], steps: int, training: bool) -> tuple[TaskState, ...]:
    if not episodes or any(type(episode) is not SourceEpisode for episode in episodes):
        raise TypeError('nonempty observed source episodes required')
    return tuple(adapt_neural(method, meta, episode.support, steps, training) for episode in episodes)


def _batched_prediction(state, q):
    hidden = torch.tanh(q@state['V'].transpose(-1, -2))
    result = (hidden*state['a'].unsqueeze(1)).sum(dim=-1)
    if 'w' in state:
        result = result+state['b'].unsqueeze(1)*(q*state['w'].unsqueeze(1)).sum(dim=-1)
    return result


def adapt_batched(method: MethodConfig, meta: MetaState, episodes: Sequence[SourceEpisode], steps: int, training: bool) -> tuple[TaskState, ...]:
    if not episodes or any(type(episode) is not SourceEpisode for episode in episodes):
        raise TypeError('nonempty observed source episodes required')
    shapes = {episode.support.X.shape for episode in episodes}
    if len(shapes) != 1 or next(iter(shapes))[1] != method.input_dimension:
        raise ValueError('batched supports need a common valid shape')
    states = [construct_task(method, meta, training) for _ in episodes]
    state = {name: torch.stack([current[name] for current in states]) for name in states[0]}
    if not training:
        state = {name: value.detach().requires_grad_(True) for name, value in state.items()}
    q = augment(torch.stack([torch.tensor(episode.support.X, dtype=torch.float64) for episode in episodes]))
    y = torch.stack([torch.tensor(episode.support.y, dtype=torch.float64) for episode in episodes])
    # SUM of task half-MSEs: no accidental 1/batch in independent inner updates.
    loss = lambda current: (_batched_prediction(current, q)-y).square().mean(dim=-1).sum()/2
    final = _adapt_core(method, meta, state, loss, steps, training, batched=True)
    return tuple({name: value[index] for name, value in final.items()} for index in range(len(episodes)))


def trajectory(method: MethodConfig, meta: MetaState, support: SupportData, steps: Sequence[int]) -> Trajectory:
    if not steps or len(set(steps)) != len(steps):
        raise ValueError('distinct diagnostic steps required')
    for step in steps:
        _validate_steps(step)
    states = {step: adapt_neural(method, meta, support, step, False) for step in sorted(steps)}
    inputs = QueryInputs(support.X, support.role, support.key)
    predictions = {step: predict_neural(state, inputs).detach() for step, state in states.items()}
    return Trajectory(states, predictions)
