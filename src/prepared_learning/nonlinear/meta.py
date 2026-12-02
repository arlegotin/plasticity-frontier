"""Exact source-query meta objectives and one logical-batch outer Adam update."""
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
import math
import time
import uuid

import numpy as np

import torch

from .adaptation import adapt_batched
from .baselines import Method, get_method
from .config import MethodConfig, OperationalEnvelope, TRAINED_IDS, finite_number, validate_config
from .data import RngKey, SourceBank, SourceEpisode, content_hash, episode_ids, rng_spec, torch_seed
from .models import MetaState
from .store import ArtifactRef, Checkpoint, EvidenceStore, TerminalRecord, TrainingCheckpointRow, TrainingRow, _atomic_json, _hash_file, _json_record, read_json


class GradientBatch(dict):
    """Detached gradients plus the loss already computed for that logical batch."""
    objective_half_mse: float
    timing: Mapping


def _validate_training(method, meta, episodes, config):
    if method.method_id != config.method_id or config.method_id not in TRAINED_IDS or config.predictor_mode != 'fitted':
        raise ValueError('outer learning requires an active trained method')
    if not episodes or any(type(episode) is not SourceEpisode or episode.role != 'train' for episode in episodes):
        raise ValueError('outer learning accepts noisy source-train episodes only')
    if not meta or any(not value.requires_grad or value.dtype != torch.float64 or value.device.type != 'cpu' for value in meta.values()):
        raise ValueError('differentiable CPU float64 meta initialization required')


def _episode_query_loss(method, state, episode):
    prediction = method.predict(state, episode.query_inputs)
    labels = torch.tensor(episode.query_y, dtype=torch.float64, device='cpu')
    return (prediction-labels).square().mean()/2


def outer_objective(method: Method, meta: MetaState, episodes: Sequence[SourceEpisode], config: MethodConfig):
    """Serial authority: average noisy query half-MSE after the stated task fit."""
    _validate_training(method, meta, episodes, config)
    losses = [_episode_query_loss(method, method.fit_task(meta, episode.support, config, True), episode) for episode in episodes]
    return torch.stack(losses).mean()


def outer_gradients(method: Method, meta: MetaState, episodes: Sequence[SourceEpisode], config: MethodConfig, microbatch: int):
    _validate_training(method, meta, episodes, config)
    if type(microbatch) is not int or not 1 <= microbatch <= len(episodes):
        raise ValueError('valid execution microbatch required')
    gradients = GradientBatch({name: torch.zeros_like(value) for name, value in meta.items()})
    objective_value = 0.
    forward_ns = backward_ns = 0
    for start in range(0, len(episodes), microbatch):
        forward_start = time.perf_counter_ns()
        group = episodes[start:start+microbatch]
        if len(group) > 1 and config.method_id in ('F', 'B1', 'B2', 'B3', 'B4', 'B5'):
            states = adapt_batched(config, meta, group, config.steps, True)
        else:
            states = tuple(method.fit_task(meta, episode.support, config, True) for episode in group)
        # Every occurrence has weight 1/logical_batch, including a partial group.
        loss = torch.stack([_episode_query_loss(method, state, episode) for state, episode in zip(states, group)]).sum()/len(episodes)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('nonfinite outer source-query objective')
        objective_value += float(loss.detach())
        forward_ns += time.perf_counter_ns()-forward_start
        backward_start = time.perf_counter_ns()
        current = torch.autograd.grad(loss, tuple(meta.values()))
        backward_ns += time.perf_counter_ns()-backward_start
        for name, gradient in zip(meta, current):
            if not bool(torch.isfinite(gradient).all()):
                raise FloatingPointError('nonfinite exact outer gradient')
            gradients[name] = gradients[name]+gradient.detach()
        del states, loss, current
    gradients.objective_half_mse = objective_value
    gradients.timing = {'forward_wall_ns': forward_ns, 'backward_wall_ns': backward_ns, 'scope': 'all execution microbatches of one logical update; CPU synchronous'}
    return gradients


def apply_outer_update(meta: MetaState, gradients: Mapping, optimizer_state: Mapping, rate: float):
    finite_number(rate, 'outer Adam rate', positive=True)
    if set(meta) != set(gradients) or not meta:
        raise ValueError('outer gradient coordinates differ from initializer')
    previous_step = optimizer_state.get('step', 0)
    if type(previous_step) is not int or previous_step < 0:
        raise ValueError('invalid outer Adam step')
    if optimizer_state and (set(optimizer_state.get('first', {})) != set(meta) or set(optimizer_state.get('second', {})) != set(meta)):
        raise ValueError('outer Adam moments differ from initializer')
    index = previous_step+1
    first, second, updated = {}, {}, {}
    scaled_norm = 0.
    largest = max(float(value.detach().abs().max()) for value in gradients.values())
    for name, parameter in meta.items():
        gradient = gradients[name].detach()
        if gradient.shape != parameter.shape or gradient.dtype != torch.float64 or not bool(torch.isfinite(gradient).all()):
            raise ValueError('invalid outer gradient')
        old_first = optimizer_state.get('first', {}).get(name, torch.zeros_like(parameter))
        old_second = optimizer_state.get('second', {}).get(name, torch.zeros_like(parameter))
        first[name] = torch.lerp(old_first, gradient, 1-.9).detach()
        # Match standard Adam's stable evaluation order. Squaring first, or
        # bias-correcting v before sqrt, can overflow despite a finite update.
        second[name] = torch.addcmul(.999*old_second, gradient, gradient, value=1-.999).detach()
        denominator = second[name].sqrt()/math.sqrt(1-.999**index)+1e-8
        value = torch.addcdiv(parameter, first[name], denominator, value=-rate/(1-.9**index))
        if not bool(torch.isfinite(value).all() and torch.isfinite(first[name]).all() and torch.isfinite(second[name]).all()):
            raise FloatingPointError('nonfinite outer Adam update or moments')
        updated[name] = value.detach().requires_grad_(True)
        if largest:
            scaled_norm += float((gradient/largest).square().sum())
    norm = largest*math.sqrt(scaled_norm)
    if not math.isfinite(norm):
        raise FloatingPointError('outer gradient norm is not representable')
    return updated, {'step': index, 'first': first, 'second': second, 'gradient_norm': norm}


@dataclass(frozen=True)
class TrainResult:
    method_id: str
    status: str
    updates_completed: int
    selected: ArtifactRef | None
    latest: ArtifactRef | None
    selected_update: int | None
    selected_validation_mse: float | None
    validation_trajectory: tuple
    episode_presentations: int
    unique_source_labels: int
    source_hash: str
    costs: Mapping
    failure_reason: str | None = None
    receipt: ArtifactRef | None = None


def checkpoint_sort_key(loss, update, configuration_id):
    finite_number(loss, 'validation query MSE')
    if loss < 0 or type(update) is not int or update < 0 or not isinstance(configuration_id, str):
        raise ValueError('invalid checkpoint candidate')
    return loss, update, configuration_id


def validate(meta, method: MethodConfig, episodes):
    if not episodes or any(type(episode) is not SourceEpisode or episode.role != 'validation' for episode in episodes):
        raise ValueError('source validation requires observed validation episodes')
    procedure = get_method(method.method_id)
    start = time.perf_counter_ns()
    losses = []
    for episode in episodes:
        state = procedure.fit_task(meta, episode.support, method, False)
        prediction = procedure.predict(state, episode.query_inputs).detach()
        labels = torch.tensor(episode.query_y, dtype=torch.float64)
        loss = float((prediction-labels).square().mean())
        if not math.isfinite(loss):
            raise FloatingPointError('nonfinite source-validation query MSE')
        losses.append(loss)
        del state, prediction
    return {'mean_noisy_query_mse': math.fsum(losses)/len(losses), 'task_mse': losses, 'wall_ns': time.perf_counter_ns()-start, 'episode_count': len(episodes)}


def _checkpoint_arrays(meta, optimizer):
    arrays = {'model.'+name: value.detach().numpy().copy() for name, value in meta.items()}
    for group in ('first', 'second'):
        for name, value in optimizer.get(group, {}).items():
            arrays['adam.'+group+'.'+name] = value.detach().numpy().copy()
    return arrays


def _restore_arrays(checkpoint):
    meta = {name.removeprefix('model.'): torch.tensor(value, dtype=torch.float64, requires_grad=True) for name, value in checkpoint.arrays.items() if name.startswith('model.')}
    optimizer = {'step': checkpoint.metadata['optimizer_step']}
    if optimizer['step']:
        for group in ('first', 'second'):
            prefix = 'adam.'+group+'.'
            optimizer[group] = {name.removeprefix(prefix): torch.tensor(value, dtype=torch.float64) for name, value in checkpoint.arrays.items() if name.startswith(prefix)}
    return meta, optimizer if optimizer['step'] else {}


def _recover_failed_training(terminal, store, source_identity, method, max_updates, resume):
    """Return the immutable failed result, never retry its scientific updates."""
    details = _json_record(terminal['details'])
    if details.get('source_identity') != _json_record(source_identity):
        raise ValueError('failed training recovery source, method or key differs, or legacy terminal lacks recovery identity')
    payload = details.get('training_result')
    if not isinstance(payload, dict):
        raise ValueError('failed training terminal lacks its durable result')
    values = dict(payload)
    for name in ('selected', 'latest', 'receipt'):
        values[name] = ArtifactRef(**values[name]) if values[name] is not None else None
    values['validation_trajectory'] = tuple(values['validation_trajectory'])
    result = TrainResult(**values)
    if (result.status != 'failed' or result.method_id != method.method_id
            or result.source_hash != source_identity['source_hash']
            or result.failure_reason != terminal['failure_reason']
            or result.updates_completed != details['update']
            or not 0 <= result.updates_completed <= max_updates
            or result.episode_presentations != result.updates_completed*source_identity['logical_batch']):
        raise ValueError('failed training result identity differs')
    if resume is not None and resume != result.latest:
        raise ValueError('failed training recovery checkpoint differs')
    for ref in (result.selected, result.latest):
        if ref is None:
            continue
        metadata = store.load_checkpoint(ref).metadata
        if any(_json_record(metadata[name]) != _json_record(value) for name, value in source_identity.items()):
            raise ValueError('failed training checkpoint source identity differs')
        if any(metadata[name] != store.identity[name] for name in ('config_hash', 'scientific_hash', 'protocol_hash')):
            raise ValueError('failed training checkpoint scientific identity differs')
    # A crash after stage publication must not duplicate its paid cost receipt.
    paths = [path for path in sorted((store.path/'receipts').glob('training-stage-*.json')) if read_json(path) == payload]
    if len(paths) > 1:
        raise ValueError('duplicate failed training stage receipts')
    path = paths[0] if paths else store.path/'receipts'/('training-stage-'+uuid.uuid4().hex+'.json')
    if not paths:
        _atomic_json(path, payload)
    costs = dict(result.costs, failure_terminal_recovered=True)
    return replace(result, costs=costs, receipt=ArtifactRef(str(path.relative_to(store.path)), _hash_file(path), path.stat().st_size, 'training_stage'))


def train_preparation(method: MethodConfig, bank: SourceBank, key: RngKey, max_updates: int, store: EvidenceStore, envelope: OperationalEnvelope, resume: ArtifactRef | None = None, *, progress=None) -> TrainResult:
    """Train to an absolute update boundary; checkpoint+curve publish atomically.

    The store identity carries the resolved StudyConfig, avoiding hidden logical
    batch/cadence defaults. Per-update rows store exact episode IDs once; model
    checkpoints contain a verified schedule-prefix hash and selected references.
    """
    started = time.perf_counter_ns()
    config = validate_config(dict(store.identity['study_config']))
    if type(bank) is not SourceBank or method.method_id not in TRAINED_IDS or method.predictor_mode != 'fitted' or method.outer_rate is None:
        raise ValueError('active learned method and fixed source bank required')
    if type(max_updates) is not int or max_updates < 0 or max_updates > config.max_outer_updates:
        raise ValueError('training target must be within the resolved budget')
    if (len(bank.train), len(bank.validation)) != (config.train_tasks, config.validation_tasks):
        raise ValueError('source cohort counts differ from resolved configuration')
    for role, episodes, queries in (('train', bank.train, config.train_queries), ('validation', bank.validation, config.validation_queries)):
        if any(episode.support.X.shape != (config.support_size, config.d) or episode.query_inputs.X.shape != (queries, config.d) for episode in episodes):
            raise ValueError('source observations differ from resolved dimensions')
    if (method.input_dimension, method.width, method.steps) != (config.d, config.width, config.steps):
        raise ValueError('method adaptation differs from resolved study')
    if not 1 <= envelope.execution_microbatch <= config.logical_meta_batch:
        raise ValueError('invalid execution microbatch for logical batch')
    from .runtime import OperationalLimitError, configure_runtime, resource_monitor
    configure_runtime(envelope)
    monitor = resource_monitor(store.path, envelope)
    procedure = get_method(method.method_id)
    source_hash = bank.source_hash
    method_hash = content_hash(method.as_dict())
    source_identity = {'source_hash': source_hash, 'method_config_hash': method_hash, 'key': key.as_dict(), 'logical_batch': config.logical_meta_batch}
    schedule_hash = content_hash({'policy': 'update-slot-v1', **source_identity})
    update = 0
    meta = procedure.initialize(method, key)
    optimizer = {}
    trajectory = []
    best_score = best_update = None
    selected = latest = None
    pending_rows = []
    status, failure = 'completed', None
    training_ns = validation_ns = checkpoint_ns = 0
    forward_ns = backward_ns = 0
    validation_episodes = 0

    with store.append_session():
        existing = list(store.iter_rows())
        failed = [row for row in existing if row['kind'] == 'terminal' and row['status'] in ('failed', 'invalid')]
        if failed:
            if len(failed) != 1 or failed[0]['status'] != 'failed':
                raise ValueError('invalid scientific fit cannot be resumed')
            return _recover_failed_training(failed[0], store, source_identity, method, max_updates, resume)
        if resume is not None:
            candidates = [row for row in existing if row['kind'] == 'training_checkpoint' and row['checkpoint_ref']['sha256'] == resume.sha256 and row['checkpoint_ref']['path'] == resume.path]
            if len(candidates) != 1:
                raise ValueError('resume checkpoint is not a committed training boundary')
            checkpoint = store.load_checkpoint(resume)
            metadata = checkpoint.metadata
            if any(_json_record(metadata[name]) != _json_record(value) for name, value in source_identity.items()):
                raise ValueError('resume source, method, key or schedule identity changed')
            if any(metadata[name] != store.identity[name] for name in ('config_hash', 'scientific_hash', 'protocol_hash')):
                raise ValueError('resume scientific identity changed')
            update = metadata['update']
            if update > max_updates:
                raise ValueError('resume cannot move backward in training')
            rows = sorted((row for row in existing if row['kind'] == 'training_update'), key=lambda row: row['update'])
            if [row['update'] for row in rows] != list(range(1, update+1)):
                raise ValueError('resume training curve is missing or extends past checkpoint')
            for row in rows:
                expected = episode_ids(key, row['update']-1, config.logical_meta_batch, config.train_tasks)
                if row['source_hash'] != source_hash or row['method_config_hash'] != method_hash or tuple(row['episode_ids']) != expected:
                    raise ValueError('resume episode schedule changed')
                schedule_hash = content_hash([schedule_hash, row['update'], list(expected)])
            if schedule_hash != metadata['schedule_prefix_hash']:
                raise ValueError('resume episode prefix identity differs')
            meta, optimizer = _restore_arrays(checkpoint)
            trajectory = [dict(row) for row in metadata['validation_trajectory']]
            best_score, best_update = metadata['best_score'], metadata['best_update']
            selected = resume if best_update == update else ArtifactRef(**metadata['best_ref']) if metadata['best_ref'] is not None else None
            latest = resume
        elif existing:
            raise ValueError('existing preparation requires explicit deterministic resume')

        def snapshot():
            nonlocal latest, selected, checkpoint_ns, pending_rows
            before = time.perf_counter_ns()
            metadata = {'method_id': method.method_id, 'method_config': method.as_dict(), 'update': update, 'optimizer_step': optimizer.get('step', 0), 'dtype': 'float64', 'key_policy': rng_spec(), 'torch_seed': torch_seed(key.child('initialization', method.method_id)), **source_identity, 'config_hash': store.identity['config_hash'], 'scientific_hash': store.identity['scientific_hash'], 'protocol_hash': store.identity['protocol_hash'], 'schedule_prefix_hash': schedule_hash, 'best_update': best_update, 'best_score': best_score, 'best_ref': None if best_update == update or selected is None else asdict(selected), 'validation_trajectory': trajectory, 'execution_microbatch': envelope.execution_microbatch}
            ref = store.save_checkpoint(Checkpoint(metadata, _checkpoint_arrays(meta, optimizer)))
            marker = TrainingCheckpointRow(config.study_id, store.identity['phase'], key.replicate, method.method_id, update, asdict(ref), source_hash, method_hash)
            store.commit_block(f'training:{method.method_id}:checkpoint:{update}', [*pending_rows, marker], {})
            pending_rows = []
            latest = ref
            if best_update == update:
                selected = ref
            checkpoint_ns += time.perf_counter_ns()-before
            if progress is not None:
                from .runtime import peak_rss_bytes
                progress({'stage': 'source_training', 'preparation': key.replicate, 'method': method.method_id, 'update': update, 'scheduled_updates': max_updates, 'peak_rss_bytes': peak_rss_bytes(), 'numerical_health': 'finite_committed_checkpoint'})

        try:
            if resume is None:
                observation = validate(meta, method, bank.validation)
                validation_ns += observation['wall_ns']
                validation_episodes += observation['episode_count']
                trajectory.append(dict(observation, update=0))
                best_score, best_update = observation['mean_noisy_query_mse'], 0
                snapshot()
            monitor.check()
            last_checkpoint = time.monotonic()
            while update < max_updates:
                before = time.perf_counter_ns()
                ids = episode_ids(key, update, config.logical_meta_batch, config.train_tasks)
                episodes = tuple(bank.train[index] for index in ids)
                gradients = outer_gradients(procedure, meta, episodes, method, envelope.execution_microbatch)
                new_meta, new_optimizer = apply_outer_update(meta, gradients, optimizer, method.outer_rate)
                meta, optimizer = new_meta, new_optimizer
                update += 1
                elapsed = time.perf_counter_ns()-before
                training_ns += elapsed
                forward_ns += gradients.timing['forward_wall_ns']
                backward_ns += gradients.timing['backward_wall_ns']
                schedule_hash = content_hash([schedule_hash, update, list(ids)])
                pending_rows.append(TrainingRow(config.study_id, store.identity['phase'], key.replicate, method.method_id, update, gradients.objective_half_mse, optimizer['gradient_norm'], elapsed, ids, source_hash, method_hash, timing=gradients.timing))
                if update % config.validation_every == 0:
                    observation = validate(meta, method, bank.validation)
                    validation_ns += observation['wall_ns']
                    validation_episodes += observation['episode_count']
                    trajectory.append(dict(observation, update=update))
                    if checkpoint_sort_key(observation['mean_noisy_query_mse'], update, method_hash) < checkpoint_sort_key(best_score, best_update, method_hash):
                        best_score, best_update = observation['mean_noisy_query_mse'], update
                now = time.monotonic()
                due = update % config.checkpoint_every == 0 or now-last_checkpoint >= config.checkpoint_seconds or update == max_updates
                if due:
                    snapshot()
                    last_checkpoint = now
                    monitor.check()
                if envelope.walltime_seconds is not None and (time.perf_counter_ns()-started)/1e9 >= envelope.walltime_seconds and update < max_updates:
                    if pending_rows:
                        snapshot()
                    status, failure = 'interrupted', 'LOCAL_RESOURCE_LIMIT: supplied invocation walltime envelope reached at completed update boundary'
                    break
        except OperationalLimitError as exc:
            if pending_rows:
                snapshot()
            status, failure = 'interrupted', 'LOCAL_RESOURCE_LIMIT: '+str(exc)
        except (FloatingPointError, RuntimeError) as exc:
            status, failure = 'failed', f'{type(exc).__name__}: {exc}'
            if pending_rows:
                # Finite completed updates are retained, with the last resumable
                # scientific state; this failure remains ineligible for selection.
                snapshot()
        from .runtime import peak_rss_bytes
        model_bytes = sum(value.numel()*value.element_size() for value in meta.values())
        optimizer_bytes = sum(value.numel()*value.element_size() for group in ('first', 'second') for value in optimizer.get(group, {}).values())
        costs = {'scope': 'this_invocation; sum all retained stage receipts for paid campaign cost', 'training_wall_ns': training_ns, 'forward_wall_ns': forward_ns, 'backward_wall_ns': backward_ns, 'validation_wall_ns': validation_ns, 'checkpoint_io_wall_ns': checkpoint_ns, 'end_to_end_wall_ns': time.perf_counter_ns()-started, 'validation_episode_presentations': validation_episodes, 'model_meta_bytes': model_bytes, 'optimizer_bytes': optimizer_bytes, 'peak_rss_bytes': peak_rss_bytes(), 'peak_scope': 'process_lifetime_high_water; includes earlier methods', 'store_bytes_before_this_receipt': sum(path.stat().st_size for path in store.path.rglob('*') if path.is_file())}
        result = TrainResult(method.method_id, status, update, selected, latest, best_update, best_score, tuple(trajectory), update*config.logical_meta_batch, bank.unique_labels, source_hash, costs, failure)
        if status == 'failed':
            costs['timing_qualification'] = 'Invocation timing ends before failed-terminal and stage-receipt publication; crash-boundary publication I/O is unmeasured. Recovery never counts a new training invocation.'
            terminal = TerminalRecord(config.study_id, store.identity['phase'], key.replicate, method.method_id, 'failed', failure, {'update': update, **source_identity, 'source_identity': source_identity, 'training_result': _json_record(result)})
            store.commit_block(f'training:{method.method_id}:failed:{update}', [terminal], {})
        path = store.path/'receipts'/('training-stage-'+uuid.uuid4().hex+'.json')
        _atomic_json(path, _json_record(result))
        return TrainResult(**{**result.__dict__, 'receipt': ArtifactRef(str(path.relative_to(store.path)), _hash_file(path), path.stat().st_size, 'training_stage')})
