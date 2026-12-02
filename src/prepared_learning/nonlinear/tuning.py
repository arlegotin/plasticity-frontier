"""Exploratory smoke, source-only calibration and measured resource forecasts.

These stages cannot issue protected capabilities. A completed smoke is software
evidence; the calibration threshold is an engineering launch heuristic.
"""
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
import itertools
import math
from pathlib import Path
import time
import uuid

import numpy as np
import torch

from .baselines import feature_map, get_method, rbf_kernel
from .config import INNER_RATES, METHOD_IDS, OUTER_RATES, RANDOM_RATES, TRAINED_IDS, MethodConfig, OperationalEnvelope, Phase, StudyConfig
from .data import RngKey, array_hash, canonical_bytes, content_hash, exploratory_case, score_prediction, source_bank
from .meta import outer_gradients, outer_objective, train_preparation
from .models import construct_task, predict_neural
from .runtime import OperationalLimitError, configure_runtime, discover_runtime, peak_rss_bytes, resolve_envelope, timed_call
from .store import ArtifactRef, EvidenceStore, LossRow, _atomic_json, _freeze_json, _hash_file, _json_record, read_json


DEFAULT_SCHEDULE = {'hpo_updates_per_method': 26000, 'pilot_preparations': 16, 'confirmation_preparations': 24, 'maximum_updates': 2000, 'pilot_tasks': 128, 'confirmation_tasks': 512, 'logical_batch': 16}


def _attempt(output, stage):
    path = Path(output).resolve()/(datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8])
    path.mkdir(parents=True, exist_ok=False)
    _atomic_json(path/'stage.json', {'schema_version': 1, 'stage': stage, 'confirmatory': False, 'started_utc': datetime.now(UTC).isoformat()})
    return path


def _publish(output, attempt, name, payload):
    path = attempt/name
    _atomic_json(path, dict(payload, artifact_path=str(path), attempt_path=str(attempt)))
    return ArtifactRef(str(path.relative_to(Path(output).resolve())), _hash_file(path), path.stat().st_size, name.removesuffix('.json'))


def _stage_runtime(config=None, *, storage_path=None, envelope=None):
    runtime = discover_runtime(storage_path=storage_path)
    if not runtime['torch'].get('cpu_float64'):
        raise ValueError('required CPU float64 higher-order runtime unavailable')
    overrides = (asdict(envelope) if envelope is not None else
                 {'execution_microbatch': config.execution_microbatch} if config is not None else {})
    envelope = resolve_envelope(runtime, overrides)
    configure_runtime(envelope)
    return runtime, envelope


def _draft_scientific_hash():
    # Exploratory content identity, explicitly not a frozen/committed identity.
    from .protocol import scientific_manifest, scientific_paths
    root = Path(__file__).resolve().parents[3]
    return scientific_manifest(root, scientific_paths(root))['content_hash']


def default_method(method_id, config, *, rate=.01, outer=3e-4):
    kwargs = {'input_dimension': config.d, 'width': config.width, 'steps': config.steps}
    if method_id == 'B0':
        return MethodConfig(method_id, **kwargs, predictor_mode='zero')
    if method_id in ('B7', 'B9'):
        return MethodConfig(method_id, **kwargs, penalty=rate, outer_rate=outer)
    return MethodConfig(method_id, **kwargs, inner_rate=rate, outer_rate=None if method_id == 'B8' else outer)


def _store_identity(config, phase, scientific_hash):
    return {'study_id': config.study_id, 'phase': phase.value, 'config_hash': content_hash(config.as_dict()), 'scientific_hash': scientific_hash, 'protocol_hash': None, 'study_config': config.as_dict()}


def _meta_from_checkpoint(store, reference):
    checkpoint = store.load_checkpoint(reference)
    return {name.removeprefix('model.'): torch.tensor(value, dtype=torch.float64, requires_grad=True) for name, value in checkpoint.arrays.items() if name.startswith('model.')}


def _meta_hash(meta):
    return content_hash({name: array_hash(value.detach().numpy()) for name, value in meta.items()})


def _tensor_bytes(mapping):
    return sum(value.numel()*value.element_size() for value in mapping.values())


def _support_descent(method, meta, support):
    """Nonstationary support fixture, one small gradient step in task coordinates."""
    procedure = get_method(method.method_id)
    X = torch.tensor(support.X, dtype=torch.float64)
    y = torch.tensor(support.y, dtype=torch.float64)
    if method.method_id in ('B6', 'B7'):
        design = feature_map(meta, X).detach()
        coordinate = torch.zeros(design.shape[1], dtype=torch.float64, requires_grad=True)
        parameters = {'coefficient': coordinate}
        prediction = lambda values: design@values['coefficient']
    elif method.method_id == 'B9':
        design = rbf_kernel(meta['H'], X, X).detach()
        parameters = {'dual': torch.zeros(len(X), dtype=torch.float64, requires_grad=True)}
        prediction = lambda values: design@values['dual']
    else:
        parameters = construct_task(method, meta, False)
        from .data import QueryInputs
        inputs = QueryInputs(support.X, support.role, support.key)
        prediction = lambda values: predict_neural(values, inputs)
    loss = (prediction(parameters)-y).square().mean()/2
    gradients = torch.autograd.grad(loss, tuple(parameters.values()))
    norm2 = math.fsum(float(value.square().sum()) for value in gradients)
    if not math.isfinite(norm2) or norm2 <= 0:
        raise FloatingPointError('degenerate/nonfinite support-descent fixture')
    rate = 1e-6
    after = float(((prediction({name: value-rate*gradient for (name, value), gradient in zip(parameters.items(), gradients)})-y).square().mean()/2).detach())
    before = float(loss.detach())
    if not after < before:
        raise FloatingPointError('small support gradient step did not descend')
    return {'before_half_mse': before, 'after_half_mse': after, 'rate': rate, 'gradient_squared_norm': norm2, 'scope': 'support data only; fixed features for coefficient/dual fixture'}


def run_smoke(config, output):
    if config.phase != Phase.SMOKE:
        raise ValueError('smoke requires the explicit nonconfirmatory smoke configuration')
    attempt = _attempt(output, 'smoke')
    runtime, envelope = _stage_runtime(config, storage_path=attempt)
    scientific_hash = _draft_scientific_hash()
    key = RngKey('diagnostics2026110304', Phase.SMOKE)
    bank = source_bank(config, key)
    cases = tuple(exploratory_case(config, replace(key, task=index), Phase.SMOKE) for index in range(config.target_tasks))
    evaluation_store = EvidenceStore.create(attempt/'evaluation', _store_identity(config, Phase.SMOKE, scientific_hash))
    methods, failures = {}, []
    for method_id in METHOD_IDS:
        method = default_method(method_id, config)
        procedure = get_method(method_id)
        meta = procedure.initialize(method, key)
        initial_hash = _meta_hash(meta)
        training = None
        checkpoint_hash = None
        try:
            # Exercise the exact two-step outer graph separately; the training
            # run below always uses the declared five-step smoke algorithm.
            if method_id in TRAINED_IDS:
                outer_gradients(procedure, meta, bank.train[:2], replace(method, steps=2), 1)
                training_store = EvidenceStore.create(attempt/'training'/method_id, _store_identity(config, Phase.SMOKE, scientific_hash))
                result = train_preparation(method, bank, key, 20, training_store, envelope)
                training = _json_record(result)
                if result.status != 'completed':
                    raise FloatingPointError(result.failure_reason or 'incomplete smoke fit')
                # Smoke evaluates the final state to exercise learned coordinates;
                # formal selection remains the source-validation checkpoint rule.
                meta = _meta_from_checkpoint(training_store, result.latest)
                checkpoint_hash = result.latest.sha256
            losses = []
            for steps in (2, 5):
                active = replace(method, steps=steps)
                for index, case in enumerate(cases):
                    state, adaptation_timing = timed_call('task_adaptation', lambda: procedure.fit_task(meta, case.support, active, False))
                    prediction, prediction_timing = timed_call('query_prediction', lambda: procedure.predict(state, case.query_inputs).detach().numpy())
                    row = LossRow(config.study_id, 'smoke', 0, index, method_id, steps, 'completed', score_prediction(prediction, case), config.target_queries, case.support.observation_hash, case.query_inputs.observation_hash, initial_hash, checkpoint_hash, evaluation_store.identity['config_hash'], None, scientific_hash, timing={'adaptation': adaptation_timing, 'prediction': prediction_timing, 'method_config': active.as_dict()})
                    losses.append(_json_record(row))
                    with evaluation_store.append_session():
                        evaluation_store.commit_block(f'{method_id}:{steps}:{index}', [row], {})
                    del state, prediction
            methods[method_id] = {'status': 'completed', 'steps_exercised': [2, 5], 'training': training, 'loss_rows': losses, 'meta_bytes': _tensor_bytes(meta), 'initializer_hash': initial_hash}
        except (FloatingPointError, RuntimeError) as exc:
            failures.append({'method': method_id, 'reason': str(exc)})
            methods[method_id] = {'status': 'failed', 'training': training, 'reason': str(exc)}
    evaluation_store.finalize('completed' if not failures else 'failed')
    return _publish(output, attempt, 'smoke.json', {'schema_version': 1, 'status': 'completed' if not failures else 'failed', 'confirmatory': False, 'claim_scope': 'software exercise only; no population or superiority inference', 'dimensions': {'d': config.d, 'width': config.width, 'support_size': config.support_size, 'inner_coordinates': config.inner_scalar_count}, 'config': config.as_dict(), 'key': key.as_dict(), 'source_hash': bank.source_hash, 'unique_source_labels': bank.unique_labels, 'scientific_hash': scientific_hash, 'environment': runtime, 'envelope': asdict(envelope), 'methods': methods, 'failures': failures})


def calibration_decision(trajectories, zero_risks, *, bracket_complete=False):
    if set(trajectories) != set(TRAINED_IDS) or set(zero_risks) != set(TRAINED_IDS):
        raise ValueError('all nine source-trained trajectories and ZERO scales required')
    improvements, maxima = {}, []
    for method_id in TRAINED_IDS:
        zero = zero_risks[method_id]
        if type(zero) not in (int, float) or not math.isfinite(zero) or zero <= 0:
            raise ValueError('ZERO source-validation risk must be finite positive; zero is degenerate')
        curve = trajectories[method_id]
        if not curve:
            raise ValueError('missing calibration trajectory')
        losses = [row['mean_noisy_query_mse'] for row in curve]
        if any(not math.isfinite(loss) or loss < 0 for loss in losses):
            raise ValueError('invalid calibration trajectory')
        maxima.append(max(row['update'] for row in curve))
        improvements[method_id] = (zero-min(losses))/zero
    common = min(maxima)
    base = {'methods': list(TRAINED_IDS), 'relative_source_validation_improvements': improvements, 'criterion': 'any fitted method at least1% below paired noisy source-validation ZERO; engineering heuristic'}
    if common < 250:
        return dict(base, code='CALIBRATION_CONTINUE', action='continue_uniformly', next_updates=250)
    if any(value >= .01 for value in improvements.values()):
        return dict(base, code='SOURCE_LEARNING_OBSERVED', action='launch_hpo', next_updates=None)
    if common < 2000:
        return dict(base, code='CALIBRATION_CONTINUE', action='continue_uniformly', next_updates=2000)
    if not bracket_complete:
        return dict(base, code='CALIBRATION_NO_LEARNING', action='independent_check_then_bracket', next_updates=None, bracket_configs_per_method=9, bracket_updates=250)
    return dict(base, code='EXPLORATORY_FEASIBILITY_UNRESOLVED', action='hold_hpo', next_updates=None)


def forecast_family(measurements, schedule, envelope, *, free_disk_bytes=None, storage_path=None):
    if not set(TRAINED_IDS) <= set(measurements):
        raise ValueError('complete trained-family cost measurements required')
    schedule = DEFAULT_SCHEDULE | dict(schedule)
    updates_per_method = schedule['hpo_updates_per_method']+(schedule['pilot_preparations']+schedule['confirmation_preparations'])*schedule['maximum_updates']
    if any(type(value) is not int or value <= 0 for value in schedule.values()):
        raise ValueError('positive integer forecast schedule required')
    seconds = 0.
    peak = 0
    checkpoint_bytes = row_bytes = 0
    validation_seconds = checkpoint_seconds = 0.
    preparations = schedule['pilot_preparations']+schedule['confirmation_preparations']
    # Initial HPO has18 short trajectories and4 fresh finalist trajectories;
    # continued trajectories reuse their already-paid update0 validation.
    validation_scans = schedule['hpo_updates_per_method']/250+22+preparations*(schedule['maximum_updates']/250+1)
    tasks = schedule['pilot_preparations']*schedule['pilot_tasks']+schedule['confirmation_preparations']*schedule['confirmation_tasks']
    for method_id, record in measurements.items():
        if method_id in TRAINED_IDS:
            rate = record['outer_update_seconds']
            if not math.isfinite(rate) or rate <= 0:
                raise ValueError('positive measured update cost required')
            seconds += updates_per_method*rate
            validation_seconds += validation_scans*record.get('validation_cohort_seconds', 0.)
            snapshots = max(math.ceil(validation_scans), math.ceil(updates_per_method*rate/60)+22+preparations)
            checkpoint_seconds += snapshots*record.get('checkpoint_io_seconds', 0.)
            checkpoint_bytes += snapshots*record.get('checkpoint_bytes', 0)
            row_bytes += updates_per_method*record.get('training_row_bytes', 0)
        task_rate = record.get('task_seconds', 0.)
        if not math.isfinite(task_rate) or task_rate < 0:
            raise ValueError('finite nonnegative task cost required')
        seconds += tasks*task_rate
        peak = max(peak, record.get('peak_rss_bytes', 0))
    seconds += validation_seconds+checkpoint_seconds
    # Two source cohorts for grid fits, finalists on two fresh cohorts, plus all
    # pilot/confirmation preparations. Every paid failed checkpoint is extra.
    storage_lower = checkpoint_bytes+row_bytes
    bounds = [record.get('outer_update_seconds', 0.) for record in measurements.values()]
    admission = 'ADMITTED_WITHOUT_WALLTIME_CAP' if envelope.walltime_seconds is None else 'ADMITTED_WITHIN_SUPPLIED_CAP'
    reasons = []
    if envelope.disk_bytes is None:
        from .runtime import available_disk_bytes
        if free_disk_bytes is None and storage_path is None:
            raise ValueError('actual forecast destination or free-space snapshot required')
        available_storage=available_disk_bytes(storage_path) if free_disk_bytes is None else free_disk_bytes
        if type(available_storage) is not int or available_storage<0:
            raise ValueError('actual free disk snapshot must be nonnegative integer bytes')
    else:
        available_storage=envelope.disk_bytes
    if peak > envelope.ram_bytes or storage_lower > available_storage:
        admission = 'LOCAL_RESOURCE_LIMIT'
        reasons.append('measured peak RAM or additional checkpoint-storage forecast exceeds actual available resources or explicitly supplied external limit')
    if envelope.walltime_seconds is not None and seconds > envelope.walltime_seconds:
        admission = 'LOCAL_RESOURCE_LIMIT'
        reasons.append('forecast exceeds explicitly supplied walltime cap')
    return {'schema_version': 1, 'outer_updates': updates_per_method*len(TRAINED_IDS), 'episode_presentations': updates_per_method*len(TRAINED_IDS)*schedule['logical_batch'], 'estimated_wall_seconds': seconds, 'validation_wall_seconds': validation_seconds, 'checkpoint_io_wall_seconds': checkpoint_seconds, 'retained_training_row_bytes': row_bytes, 'planning_range_seconds': [seconds*.5, seconds*2], 'uncertainty': 'engineering factor-of-two sensitivity, not a statistical confidence interval; checkpoint metadata grows with trajectories', 'schedule': schedule, 'admission': admission, 'reasons': reasons, 'peak_rss_bytes': peak, 'checkpoint_storage_lower_bound_bytes': storage_lower, 'not_a_power_guarantee': True, 'omissions': ['diagnostics, result I/O, grid expansions, failed attempts, longer budgets, larger pilot/planned J/T, replay, export and larger checkpoint metadata add cost'], 'method_update_seconds': bounds}


def _zero_validation_risk(bank):
    return math.fsum(float(np.mean(episode.query_y**2)) for episode in bank.validation)/len(bank.validation)


def _fit_calibration_stage(method, maximum, bank, key, config, attempt, envelope, previous=None):
    directory = attempt/'fits'/method.method_id/content_hash(method.as_dict())
    identity = _store_identity(config, Phase.CALIBRATION, _draft_scientific_hash())
    store = EvidenceStore.create(directory, identity) if previous is None else EvidenceStore.open(directory, identity)
    resume = ArtifactRef(**previous['latest']) if previous is not None else None
    result = train_preparation(method, bank, key, maximum, store, envelope, resume)
    disk_bytes = sum(path.stat().st_size for path in directory.rglob('*') if path.is_file())
    rows = iter(store.iter_rows())
    first_row = next((row for row in rows if row['kind'] == 'training_update'), None)
    latest_directory = directory/result.latest.path if result.latest is not None else None
    checkpoint_bytes = sum(path.stat().st_size for path in latest_directory.parent.rglob('*') if path.is_file()) if latest_directory is not None else 0
    return dict(_json_record(result), store_path=str(directory.relative_to(attempt)), method_config=method.as_dict(), storage_bytes=disk_bytes, checkpoint_storage_bytes=checkpoint_bytes, training_row_bytes=len(canonical_bytes(first_row)) if first_row else 0)


def _calibration_measurements(config, bank, key, envelope, attempt):
    measurements = {}
    episodes = bank.train[:config.logical_meta_batch]
    from .data import QueryInputs
    query_parts = [episode.query_inputs.X for episode in bank.validation]
    copies = math.ceil(config.target_queries/sum(len(part) for part in query_parts))
    query_X = np.concatenate(query_parts*copies)[:config.target_queries]
    timing_inputs = QueryInputs(query_X, 'validation', key.child('timing-query-inputs'))
    # Balanced cyclic method order is recorded; technical timing repetitions
    # are not independent preparations. The 20-update trajectories follow.
    for method_id in METHOD_IDS:
        method = default_method(method_id, config)
        procedure = get_method(method_id)
        meta = procedure.initialize(method, key)
        forward_ns = backward_ns = 0
        blocks, fixture = {}, None
        if method_id in TRAINED_IDS:
            outer_gradients(procedure, meta, episodes[:1], method, 1)  # separate warmup
            started = time.perf_counter_ns()
            objective = outer_objective(procedure, meta, episodes, method)
            forward_ns = time.perf_counter_ns()-started
            started = time.perf_counter_ns()
            gradients = torch.autograd.grad(objective, tuple(meta.values()))
            backward_ns = time.perf_counter_ns()-started
            blocks = {name: float(torch.linalg.vector_norm(value.detach())) for name, value in zip(meta, gradients)}
            if any(not math.isfinite(value) or value == 0 for value in blocks.values()):
                raise FloatingPointError('calibration expected gradient block degenerate: '+method_id)
            fixture = _support_descent(method, meta, bank.train[0].support)
            del objective, gradients
        else:
            # Adapt/predict warmup, separated from the timing repetition below.
            warm_state = procedure.fit_task(meta, bank.validation[0].support, method, False)
            procedure.predict(warm_state, timing_inputs)
            del warm_state
        state, adaptation = timed_call('source_support_adaptation', lambda: procedure.fit_task(meta, bank.validation[0].support, method, False))
        _, prediction = timed_call('source_inputs_prediction', lambda: procedure.predict(state, timing_inputs).detach())
        counts = asdict(procedure.counts(meta, state))
        measurements[method_id] = {'forward_wall_ns': forward_ns, 'backward_wall_ns': backward_ns, 'outer_update_seconds': (forward_ns+backward_ns)/1e9, 'task_seconds': (adaptation['wall_ns']+prediction['wall_ns'])/1e9, 'adaptation': adaptation, 'prediction': prediction, 'task_query_count': config.target_queries, 'timing_input_hash': timing_inputs.observation_hash, 'peak_rss_bytes': peak_rss_bytes(), 'checkpoint_bytes': _tensor_bytes(meta)*3, 'checkpoint_bytes_scope': 'raw model+two Adam moments; metadata/storage measured after fit', 'model_meta_bytes': _tensor_bytes(meta), 'task_state_bytes': _tensor_bytes(state), 'counts': counts, 'gradient_block_norms': blocks, 'support_descent': fixture, 'warmup': 'one episode, excluded from timing; paid exposure recorded', 'measured_episode_presentations': config.logical_meta_batch+1 if method_id in TRAINED_IDS else 2, 'timing_scope': 'one full logical-batch forward/backward probe; 20-update timing recorded separately'}
        del state, meta
    return {'status': 'valid', 'methods': measurements, 'method_order': list(METHOD_IDS)}


def calibrate_runtime(config, output):
    if config.phase not in (Phase.EXPLORE, Phase.CALIBRATION):
        raise ValueError('calibration requires exploratory primary configuration')
    config = replace(config, phase=Phase.CALIBRATION, max_outer_updates=2000)
    attempt = _attempt(output, 'calibration')
    runtime, envelope = _stage_runtime(config, storage_path=attempt)
    key = RngKey('diagnostics2026110304', Phase.CALIBRATION)
    bank = source_bank(config, key)
    zero = _zero_validation_risk(bank)
    measurements = _calibration_measurements(config, bank, key, envelope, attempt)
    stages, latest, decision, bracket = [], {}, None, []
    for maximum in (20, 250, 2000):
        for method_id in TRAINED_IDS:
            method = default_method(method_id, config)
            result = _fit_calibration_stage(method, maximum, bank, key, config, attempt, envelope, latest.get(method_id))
            latest[method_id] = result
            stages.append(result)
        if any(result['status'] != 'completed' for result in latest.values()):
            decision = {'action': 'hold_hpo', 'code': 'NUMERICAL_UNRESOLVED', 'reason': 'required calibration trajectory incomplete; retain failures and diagnose'}
            break
        decision = calibration_decision({name: result['validation_trajectory'] for name, result in latest.items()}, {name: zero for name in TRAINED_IDS})
        if maximum == 20:
            # Preserve the measured full-shape20 result before the longer stage.
            _atomic_json(attempt/'calibration20.json', {'stage_results': stages, 'measurements': measurements, 'confirmatory': False})
        if decision['action'] == 'launch_hpo':
            break
    independent = None
    if decision['action'] == 'independent_check_then_bracket':
        from .diagnostics import mechanism_report
        independent_root = attempt/'independent-check'
        independent_ref = mechanism_report(independent_root)
        independent = read_json(independent_root/independent_ref.path)
        if independent['status'] != 'completed':
            decision = {'action': 'hold_hpo', 'code': 'IMPLEMENTATION_INVALID', 'reason': 'independent algebra fixture failed'}
        else:
            best = {name: list(result['validation_trajectory']) for name, result in latest.items()}
            for method_id in TRAINED_IDS:
                for outer, rate in itertools.product(OUTER_RATES, INNER_RATES):
                    method = default_method(method_id, config, rate=rate, outer=outer)
                    # A distinct store avoids overwriting default trajectory; same
                    # source/init/schedule domains compare rates on observed data.
                    result = _fit_calibration_stage(method, 250, bank, key, config, attempt/'bracket', envelope)
                    bracket.append(result)
                    if result['status'] == 'completed':
                        best[method_id].extend(result['validation_trajectory'])
            decision = calibration_decision(best, {name: zero for name in TRAINED_IDS}, bracket_complete=True)
            if any(row['status'] != 'completed' for row in bracket):
                decision = dict(decision, action='hold_hpo', code='NUMERICAL_UNRESOLVED', reason='bounded bracket has failed required fits; no favorable-subset selection')
    forecast = None
    if measurements['methods']:
        for method_id in TRAINED_IDS:
            measurement = measurements['methods'][method_id]
            initial = next(row for row in stages if row['method_id'] == method_id)
            measurement['outer_update_seconds'] = initial['costs']['training_wall_ns']/20/1e9
            measurement['validation_cohort_seconds'] = initial['costs']['validation_wall_ns']/1e9
            measurement['checkpoint_io_seconds'] = initial['costs']['checkpoint_io_wall_ns']/2/1e9
            measurement['checkpoint_bytes'] = initial['checkpoint_storage_bytes']
            measurement['training_row_bytes'] = initial['training_row_bytes']
        forecast = forecast_family(measurements['methods'], DEFAULT_SCHEDULE, envelope, storage_path=attempt)
    return _publish(output, attempt, 'calibration.json', {'schema_version': 1, 'status': 'completed' if decision['action'] == 'launch_hpo' else 'blocked', 'confirmatory': False, 'claim_scope': 'source-only feasibility and measured resource forecast; no primary hypothesis inference', 'scientific_hash': _draft_scientific_hash(), 'config': config.as_dict(), 'key': key.as_dict(), 'source_hash': bank.source_hash if bank is not None else None, 'unique_source_labels': bank.unique_labels if bank is not None else None, 'zero_noisy_validation_mse': zero, 'measurements': measurements, 'stage_results': stages, 'bounded_bracket': bracket, 'independent_check': independent, 'decision': decision, 'forecast': forecast, 'environment': runtime, 'envelope': asdict(envelope)})


@dataclass(frozen=True)
class SelectionManifest:
    path: Path
    payload: Mapping

    def __post_init__(self):
        payload = _json_record(self.payload)
        expected = payload.pop('selection_hash', None)
        if expected != content_hash(payload) or payload.get('phase') != Phase.HPO.value or payload.get('confirmatory') is not False:
            raise ValueError('invalid source-only selection manifest identity')
        payload['selection_hash'] = expected
        object.__setattr__(self, 'path', Path(self.path).resolve())
        object.__setattr__(self, 'payload', _freeze_json(payload))

    def as_dict(self):
        return _json_record(self.payload)


def load_selection(path):
    result = SelectionManifest(path, read_json(path))
    if result.payload['status'] != 'resolved':
        raise ValueError('tuning/adequacy unresolved; fresh variance pilot forbidden')
    return result


def candidate_id(config):
    return config.method_id+'-'+content_hash(config.as_dict())


def method_grid(method_id, config):
    if method_id not in TRAINED_IDS:
        raise ValueError('nine-configuration grid is for trained methods')
    return tuple(default_method(method_id, config, outer=outer, rate=rate) for outer, rate in itertools.product(OUTER_RATES, INNER_RATES))


def rank_candidates(rows, cohort_ids):
    """Rank only complete scheduled fits on exactly the current paired block."""
    if not cohort_ids or len(set(cohort_ids)) != len(cohort_ids):
        raise ValueError('distinct comparison preparation IDs required')
    relevant = [row for row in rows if row['preparation'] in cohort_ids]
    seen, grouped = set(), {}
    target_maximum = max((row['scheduled_maximum'] for row in relevant), default=0)
    for row in relevant:
        key = (row['candidate_id'], row['preparation'], row['scheduled_maximum'])
        if key in seen:
            raise ValueError('duplicate scheduled fit; repairs need an explicit new attempt contract')
        seen.add(key)
        grouped.setdefault(row['candidate_id'], {}).setdefault(row['preparation'], []).append(row)
    ranked = []
    for candidate, cohorts in grouped.items():
        if set(cohorts) != set(cohort_ids):
            continue
        final = [max(cohorts[cohort], key=lambda row: row['scheduled_maximum']) for cohort in cohort_ids]
        scheduled = [row for fits in cohorts.values() for row in fits]
        if any(row['status'] != 'completed' or row['updates_completed'] != row['scheduled_maximum'] or row.get('score') is None or not math.isfinite(row['score']) or row['score'] < 0 for row in scheduled):
            continue
        if any(row['scheduled_maximum'] != target_maximum for row in final):
            continue
        ranked.append((math.fsum(row['score'] for row in final)/len(final), math.fsum(row.get('selected_update', 0) for row in final), candidate))
    return tuple(row[2] for row in sorted(ranked))


def _run_initial_hpo(method_id, config, fit):
    grid = method_grid(method_id, config)
    by_id = {candidate_id(method): method for method in grid}
    rows = []
    for method in grid:
        for cohort in (0, 1):
            rows.append(fit(method, cohort, 500))
    top3 = rank_candidates(rows, [0, 1])[:3]
    if len(top3) != 3:
        return {'status': 'blocked', 'code': 'NUMERICAL_UNRESOLVED', 'fits': rows, 'reason': 'fewer than three fully eligible initial candidates'}
    for identity in top3:
        for cohort in (0, 1):
            previous = next(row for row in rows if row['candidate_id'] == identity and row['preparation'] == cohort)
            rows.append(fit(by_id[identity], cohort, 2000, previous))
    top2 = rank_candidates(rows, [0, 1])[:2]
    if len(top2) != 2:
        return {'status': 'blocked', 'code': 'NUMERICAL_UNRESOLVED', 'fits': rows, 'reason': 'fewer than two fully eligible continued candidates'}
    for identity in top2:
        for cohort in (2, 3):
            rows.append(fit(by_id[identity], cohort, 2000))
    ranked = rank_candidates(rows, [0, 1, 2, 3])
    if len(ranked) != 2:
        return {'status': 'blocked', 'code': 'NUMERICAL_UNRESOLVED', 'fits': rows, 'reason': 'all four finalist fits must be complete and finite'}
    return {'status': 'complete', 'fits': rows, 'cohort_ids': [0, 1, 2, 3], 'selected_config': by_id[ranked[0]].as_dict(), 'finalist_configs': [by_id[identity].as_dict() for identity in ranked], 'candidate_union': [method.as_dict() for method in grid], 'grid': {'outer_rate': list(OUTER_RATES), 'penalty' if method_id in ('B7', 'B9') else 'inner_rate': list(INNER_RATES)}, 'method_id': method_id}


def random_optimizer_schedule(config):
    result = []
    for cohort in range(4):
        key = RngKey('HPO2026110301', Phase.HPO, replicate=cohort)
        for optimizer, rate in itertools.product(('sgd', 'adam'), RANDOM_RATES):
            method = replace(default_method('B8', config, rate=rate), optimizer_name=optimizer)
            result.append({'preparation': cohort, 'method_config': method.as_dict(), 'initializer_key_hash': key.child('initialization', 'B8').key_hash})
    return result


def select_predictor(config, fitted_score, zero_score, checkpoint, paid_costs):
    if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in (fitted_score, zero_score)):
        raise ValueError('finite nonnegative fitted and ZERO validation scores required')
    use_zero = config.method_id in ('B7', 'B9') and zero_score <= fitted_score
    predictor = replace(config, predictor_mode='zero', penalty=None, inner_rate=None) if use_zero else config
    return {'config': predictor.as_dict(), 'checkpoint': None if use_zero else checkpoint, 'score': zero_score if use_zero else fitted_score, 'fitted_score': fitted_score, 'paid_costs': _json_record(paid_costs), 'selection_reason': 'zero_preferred_on_tie' if use_zero else 'fitted_checkpoint', 'training_config': config.as_dict()}


def expand_grid(selection, round):
    selected = MethodConfig(**dict(selection['selected_config']))
    if selected.predictor_mode == 'zero':
        return {'action': 'none', 'code': 'CATEGORICAL_ZERO', 'grid': selection['grid']}
    axes = ('outer_rate', 'penalty' if selected.method_id in ('B7', 'B9') else 'inner_rate') if selected.method_id in TRAINED_IDS else ('inner_rate',)
    source_grid = selection['grid']
    if selected.method_id == 'B8' and 'optimizer_grids' in selection:
        source_grid = {'inner_rate': selection['optimizer_grids'][selected.optimizer_name]}
    old_grid = {axis: sorted(source_grid[axis]) for axis in axes}
    new_grid = {axis: list(values) for axis, values in old_grid.items()}
    edges = []
    for axis in axes:
        value, values = getattr(selected, axis), old_grid[axis]
        if value == values[0]:
            new_grid[axis].insert(0, values[0]/10)
            edges.append((axis, 'lower'))
        if value == values[-1]:
            new_grid[axis].append(values[-1]*10)
            edges.append((axis, 'upper'))
    if not edges:
        return {'action': 'none', 'code': 'INTERIOR', 'grid': old_grid}
    if type(round) is not int or round < 1:
        raise ValueError('positive expansion round required')
    if round > 3:
        return {'action': 'hold', 'code': 'TUNING_UNRESOLVED', 'edges': edges}
    candidates = {candidate_id(MethodConfig(**dict(value))): dict(value) for value in selection['finalist_configs']}
    for values in itertools.product(*(new_grid[axis] for axis in axes)):
        if any(value not in old_grid[axis] for axis, value in zip(axes, values)):
            method = replace(selected, **dict(zip(axes, values)))
            candidates[candidate_id(method)] = method.as_dict()
    return {'action': 'expand', 'code': 'PAIRED_EXPANSION_REQUIRED', 'round': round, 'edges': edges, 'grid': new_grid, 'candidate_configs': list(candidates.values()), 'comparison': 'fresh_paired_block_only', 'preparations_required': 2, 'pool_previous_scores': False}


def training_adequacy(trajectory, maximum, cohort_ids):
    if maximum not in (2000, 4000, 8000) or not cohort_ids or len(set(cohort_ids)) != len(cohort_ids) or set(trajectory) != set(cohort_ids):
        raise ValueError('exact common comparison block and allowed budget required')
    early_updates = (int(.75*maximum)-250, int(.75*maximum))
    late_updates = (maximum-250, maximum)
    early, late = [], []
    for cohort in cohort_ids:
        rows = trajectory[cohort]
        if len({row['update'] for row in rows}) != len(rows):
            raise ValueError('duplicate chronological validation update')
        values = {row['update']: row['mean_noisy_query_mse'] for row in rows}
        if any(update not in values for update in (*early_updates, *late_updates)):
            raise ValueError('missing chronological adequacy checkpoints')
        early.extend(values[update] for update in early_updates)
        late.extend(values[update] for update in late_updates)
    if any(not math.isfinite(value) or value < 0 for value in (*early, *late)):
        raise ValueError('nonfinite/invalid chronological validation loss')
    before, after = math.fsum(early)/len(early), math.fsum(late)/len(late)
    if before == 0:
        raise ValueError('zero chronological denominator requires diagnosis')
    improvement = (before-after)/before
    trigger = improvement > .01
    return {'trigger': trigger, 'early_mean': before, 'late_mean': after, 'relative_chronological_improvement': improvement, 'early_updates': list(early_updates), 'late_updates': list(late_updates), 'next_maximum': maximum*2 if trigger and maximum < 8000 else None, 'code': 'BASELINE_INADEQUATE' if trigger and maximum == 8000 else 'EXTEND_ALL_TRAINED' if trigger else 'ADEQUATE_TRAJECTORY_HEURISTIC'}


def common_budget_extension(decisions, maximum):
    if set(decisions) != set(TRAINED_IDS) or maximum not in (2000, 4000, 8000):
        raise ValueError('all nine adequacy decisions at a common budget required')
    if not any(row['trigger'] for row in decisions.values()):
        return {'action': 'none', 'code': 'ADEQUATE_TRAJECTORY_HEURISTIC', 'maximum': maximum}
    if maximum == 8000:
        return {'action': 'hold', 'code': 'BASELINE_INADEQUATE', 'maximum': maximum}
    return {'action': 'extend', 'code': 'EXTEND_ALL_TRAINED', 'maximum': maximum*2, 'methods': list(TRAINED_IDS), 'fresh_shared_preparations': 2, 'pool_previous_scores': False}


def zero_penalty_screen(fitted_scores, svd_scores, *, zero_scores=None, predictor_mode='fitted'):
    if not fitted_scores or len(fitted_scores) != len(svd_scores) or predictor_mode not in ('zero', 'fitted'):
        raise ValueError('paired selected-checkpoint SVD screening scores required')
    reference = zero_scores if predictor_mode == 'zero' else fitted_scores
    if reference is None or len(reference) != len(fitted_scores) or any(not math.isfinite(value) or value < 0 for value in (*reference, *fitted_scores, *svd_scores)):
        raise ValueError('finite paired fitted/ZERO/SVD scores required')
    before, after = math.fsum(reference)/len(reference), math.fsum(svd_scores)/len(svd_scores)
    if before == 0:
        raise ValueError('zero endpoint-screen denominator requires diagnosis')
    improvement = (before-after)/before
    hold = improvement > .01
    return {'code': 'BASELINE_INADEQUATE' if hold else 'ADEQUATE_SCREEN', 'relative_improvement': improvement, 'selected_mean': before, 'svd_mean': after, 'predictor_mode': predictor_mode, 'requires_independently_trained_zero_penalty_amendment': hold, 'claim_scope': 'same selected positive-penalty initializer/H diagnostic, not independent training at zero penalty'}


def _current_rows(entry):
    identity = candidate_id(MethodConfig(**entry['selected_config']))
    return [max((row for row in entry['fits'] if row['candidate_id'] == identity and row['preparation'] == cohort), key=lambda row: row['scheduled_maximum']) for cohort in entry['cohort_ids']]


def _active_config(entry):
    config = MethodConfig(**entry['selected_config'])
    rows = _current_rows(entry)
    if config.method_id in ('B7', 'B9') and all('zero_score' in row for row in rows):
        zero = math.fsum(row['zero_score'] for row in rows)/len(rows)
        fitted = math.fsum(row['score'] for row in rows)/len(rows)
        if zero <= fitted:
            return replace(config, predictor_mode='zero', penalty=None, inner_rate=None).as_dict()
    return config.as_dict()


def _tune_procedures(config, fit, random_fit, screen):
    """Source-only scheduler; callbacks perform/retain actual fits and SVD screens."""
    methods, events, all_fits, random_rows = {}, [], [], []
    rounds = {name: 0 for name in TRAINED_IDS}
    maximum = 2000

    def hold(code, reason):
        return {'status': 'blocked', 'code': code, 'reason': reason, 'methods': methods, 'fits': all_fits, 'random_fits': random_rows, 'events': events, 'maximum_updates': maximum}

    def record_fit(method, cohort, budget, previous=None):
        row = fit(method, cohort, budget, previous)
        all_fits.append(row)
        return row

    def compare(entry, candidate_configs, cohorts, budget):
        fresh = [record_fit(MethodConfig(**candidate), cohort, budget) for candidate in candidate_configs for cohort in cohorts]
        entry['fits'].extend(fresh)
        ranking = rank_candidates(fresh, cohorts)
        if len(ranking) < 2:
            return False
        lookup = {candidate_id(MethodConfig(**candidate)): candidate for candidate in candidate_configs}
        entry.update(cohort_ids=list(cohorts), selected_config=lookup[ranking[0]], finalist_configs=[lookup[identity] for identity in ranking[:2]])
        return True

    def resolve_boundaries(entry):
        name = entry['method_id']
        while True:
            active = _active_config(entry)
            expansion = expand_grid(dict(entry, selected_config=active), rounds[name]+1)
            if expansion['action'] == 'none':
                return None
            if expansion['action'] == 'hold':
                return hold('TUNING_UNRESOLVED', name+' remains at an artificial tuned-axis edge after three expansions')
            rounds[name] += 1
            cohorts = [10000+maximum+2*rounds[name], 10001+maximum+2*rounds[name]]
            events.append(dict(expansion, method_id=name, cohort_ids=cohorts, maximum=maximum))
            entry['grid'] = expansion['grid']
            union = {candidate_id(MethodConfig(**candidate)): candidate for candidate in entry['candidate_union']}
            union.update({candidate_id(MethodConfig(**candidate)): candidate for candidate in expansion['candidate_configs']})
            entry['candidate_union'] = list(union.values())
            if not compare(entry, expansion['candidate_configs'], cohorts, maximum):
                return hold('NUMERICAL_UNRESOLVED', name+' paired expansion lacks two complete eligible candidates')

    for name in TRAINED_IDS:
        entry = _run_initial_hpo(name, config, record_fit)
        methods[name] = entry
        if entry['status'] != 'complete':
            return hold(entry['code'], entry['reason'])
        blocked = resolve_boundaries(entry)
        if blocked is not None:
            return blocked

    # Any selected fitted trajectory triggers a common fresh paired budget block,
    # even when its active prediction endpoint is categorical ZERO.
    while True:
        adequacy = {}
        for name in TRAINED_IDS:
            entry = methods[name]
            curves = {row['preparation']: row['validation_trajectory'] for row in _current_rows(entry)}
            adequacy[name] = training_adequacy(curves, maximum, entry['cohort_ids'])
            entry['adequacy'] = adequacy[name]
        extension = common_budget_extension(adequacy, maximum)
        events.append(dict(extension, adequacy=adequacy))
        if extension['action'] == 'none':
            break
        if extension['action'] == 'hold':
            return hold('BASELINE_INADEQUATE', 'chronological validation still improves at the8000-update limit')
        maximum = extension['maximum']
        cohorts = [20000+maximum, 20001+maximum]
        for name in TRAINED_IDS:
            entry = methods[name]
            if not compare(entry, entry['finalist_configs'], cohorts, maximum):
                return hold('NUMERICAL_UNRESOLVED', name+' common budget block has incomplete finalist fits')
            blocked = resolve_boundaries(entry)
            if blocked is not None:
                return blocked

    for name in ('B7', 'B9'):
        entry = methods[name]
        current = _current_rows(entry)
        endpoints = [screen(row) for row in current]
        entry['svd_endpoints'] = endpoints
        if any(row['status'] != 'valid' for row in endpoints):
            return hold('NUMERICAL_UNRESOLVED', name+' zero-penalty independent SVD check unresolved')
        checks = [zero_penalty_screen([row.get('fitted_score', row['score']) for row in current], [row['svd_mse'] for row in endpoints])]
        if _active_config(entry)['predictor_mode'] == 'zero':
            checks.append(zero_penalty_screen([row['fitted_score'] for row in current], [row['svd_mse'] for row in endpoints], zero_scores=[row['zero_score'] for row in current], predictor_mode='zero'))
        entry['zero_penalty_screens'] = checks
        if any(check['code'] != 'ADEQUATE_SCREEN' for check in checks):
            return hold('BASELINE_INADEQUATE', name+' zero-penalty screen requires an independently trained/tuned amendment before confirmation')

    for plan in random_optimizer_schedule(config):
        random_rows.append(random_fit(MethodConfig(**plan['method_config']), plan['preparation']))
    random_ranking = rank_candidates(random_rows, [0, 1, 2, 3])
    optimizer_bests = []
    for optimizer in ('sgd', 'adam'):
        ranking = rank_candidates([row for row in random_rows if row['method_config']['optimizer_name'] == optimizer], [0, 1, 2, 3])
        if not ranking:
            return hold('NUMERICAL_UNRESOLVED', 'B8 lacks a complete four-cohort candidate for '+optimizer)
        optimizer_bests.append(ranking[0])
    random_lookup = {row['candidate_id']: row['method_config'] for row in random_rows}
    selected = random_lookup[random_ranking[0]]
    entry = {'method_id': 'B8', 'selected_config': selected, 'finalist_configs': [random_lookup[identity] for identity in optimizer_bests], 'grid': {'inner_rate': list(RANDOM_RATES)}, 'optimizer_grids': {name: list(RANDOM_RATES) for name in ('sgd', 'adam')}, 'cohort_ids': [0, 1, 2, 3], 'initial_configurations': 18}
    for round in range(1, 5):
        expansion = expand_grid(entry, round)
        if expansion['action'] == 'none':
            break
        if expansion['action'] == 'hold':
            methods['B8'] = entry
            return hold('TUNING_UNRESOLVED', 'B8 selected optimizer remains at an artificial rate edge after three expansions')
        entry['optimizer_grids'][entry['selected_config']['optimizer_name']] = expansion['grid']['inner_rate']
        cohorts = [30000+2*round, 30001+2*round]
        fresh = [random_fit(MethodConfig(**candidate), cohort) for candidate in expansion['candidate_configs'] for cohort in cohorts]
        random_rows.extend(fresh)
        ranking = rank_candidates(fresh, cohorts)
        if len(ranking) < 2:
            return hold('NUMERICAL_UNRESOLVED', 'B8 paired edge expansion incomplete')
        random_lookup.update({row['candidate_id']: row['method_config'] for row in fresh})
        # Retain the best current candidate from each optimizer, not merely two
        # rates of the winning optimizer, for the next edge comparison.
        finalists = []
        for optimizer in ('sgd', 'adam'):
            options = rank_candidates([row for row in fresh if row['method_config']['optimizer_name'] == optimizer], cohorts)
            if not options:
                return hold('NUMERICAL_UNRESOLVED', 'B8 paired expansion lost an optimizer control')
            finalists.append(random_lookup[options[0]])
        entry.update(selected_config=random_lookup[ranking[0]], finalist_configs=finalists, grid=expansion['grid'], cohort_ids=cohorts)
        events.append(dict(expansion, method_id='B8', cohort_ids=cohorts))
    methods['B8'] = entry
    methods['B0'] = {'predictor_config': default_method('B0', config).as_dict(), 'no_source_preparation': True}
    for name in TRAINED_IDS:
        methods[name]['predictor_config'] = _active_config(methods[name])
        methods[name]['training_config'] = methods[name]['selected_config']
        methods[name]['checkpoint_rule'] = 'noisy source-validation minimum at0/every250; ZERO preferred on ties forB7/B9; earliest update then configuration ID'
        methods[name]['prepare_even_if_zero'] = True
    entry['predictor_config'] = entry['selected_config']
    return {'status': 'resolved', 'code': 'SOURCE_ONLY_SELECTION_RESOLVED', 'methods': methods, 'fits': all_fits, 'random_fits': random_rows, 'events': events, 'maximum_updates': maximum, 'expansion_rounds': rounds}


def _hpo_svd_screen(row, banks, attempt):
    """Re-evaluate each selected positive checkpoint, with independent SVD solves."""
    from .baselines import svd_endpoint
    method = MethodConfig(**row['method_config'])
    bank = banks[row['preparation']]
    directory = attempt/'svd-screens'
    directory.mkdir(exist_ok=True)
    path = directory/(row['candidate_id']+'-'+str(row['preparation'])+'-'+str(row['scheduled_maximum'])+'.json')
    if path.exists():
        cached = _read_fit_receipt(path)
        if cached is not None:
            if cached['source_hash'] != bank.source_hash or cached['selected_positive_checkpoint'] != row['fitted_checkpoint']:
                raise ValueError('cached SVD screen source/checkpoint differs')
            return {'status': 'valid', 'svd_mse': cached['svd_mse'], 'artifact': asdict(ArtifactRef(str(path.relative_to(attempt)), _hash_file(path), path.stat().st_size, 'svd-screen'))}
    store = EvidenceStore.open(attempt/row['store_path'], row['store_identity'])
    meta = _meta_from_checkpoint(store, ArtifactRef(**row['fitted_checkpoint']))
    losses, diagnostics = [], []
    for episode in bank.validation:
        Xs, Xq, y = torch.tensor(episode.support.X), torch.tensor(episode.query_inputs.X), episode.support.y
        if method.method_id == 'B7':
            design = feature_map(meta, Xs).detach().numpy()
            query = feature_map(meta, Xq).detach().numpy()
        else:
            design = rbf_kernel(meta['H'], Xs, Xs).detach().numpy()
            query = rbf_kernel(meta['H'], Xq, Xs).detach().numpy()
        coefficient, diagnostic = svd_endpoint(design, y, {'relative_cutoff': None, 'absolute_cutoff': 0.})
        independent = np.linalg.lstsq(design, y, rcond=diagnostic['relative_cutoff'])[0]
        actual, reference = query@coefficient, query@independent
        error = float(np.linalg.norm(actual-reference))
        scale = float(np.linalg.norm(reference))
        bound = 1e-9*scale+1e-11*float(np.linalg.norm(y))
        if not math.isfinite(error) or error > bound:
            raise FloatingPointError('independent SVD/lstsq endpoint predictions disagree')
        loss = float(np.mean((actual-episode.query_y)**2))
        if not math.isfinite(loss):
            raise FloatingPointError('nonfinite validation SVD endpoint')
        losses.append(loss)
        diagnostics.append(dict(diagnostic, independent_prediction_error=error, comparison_bound=bound))
    payload = {'status': 'valid', 'svd_mse': math.fsum(losses)/len(losses), 'task_noisy_query_mse': losses, 'diagnostics': diagnostics, 'source_hash': bank.source_hash, 'selected_positive_checkpoint': row['fitted_checkpoint'], 'candidate_id': row['candidate_id'], 'preparation': row['preparation']}
    _write_fit_receipt(path, payload)
    return {'status': 'valid', 'svd_mse': payload['svd_mse'], 'artifact': asdict(ArtifactRef(str(path.relative_to(attempt)), _hash_file(path), path.stat().st_size, 'svd-screen'))}


def _write_fit_receipt(path, payload):
    _atomic_json(path, payload)
    _atomic_json(path.with_suffix('.sha256.json'), {'sha256': _hash_file(path), 'bytes': path.stat().st_size})


def _read_fit_receipt(path):
    checksum = path.with_suffix('.sha256.json')
    if not checksum.exists():
        # The receipt was not committed. Its training store remains authoritative.
        path.rename(path.with_name(path.name+'.uncommitted-'+uuid.uuid4().hex))
        return None
    expected = read_json(checksum)
    if _hash_file(path) != expected['sha256'] or path.stat().st_size != expected['bytes']:
        raise ValueError('HPO fit receipt checksum mismatch')
    return read_json(path)


def _fit_hpo_candidate(method, cohort, maximum, config, bank, key, attempt, envelope, scientific_hash, previous=None):
    attempt = Path(attempt)
    fit_directory = attempt/'fit-ledger'
    fit_directory.mkdir(exist_ok=True)
    path = fit_directory/(candidate_id(method)+'-'+str(cohort)+'-'+str(maximum)+'.json')
    directory = attempt/'fits'/candidate_id(method)/str(cohort)
    identity = _store_identity(config, Phase.HPO, scientific_hash)
    if path.exists():
        cached = _read_fit_receipt(path)
        if cached is not None:
            if cached['store_identity'] != identity or cached['source_hash'] != bank.source_hash or cached['key'] != key.as_dict() or cached['method_config'] != method.as_dict() or cached['scheduled_maximum'] != maximum:
                raise ValueError('cached HPO fit identity differs')
            store = EvidenceStore.open(directory, identity)
            for ref in (cached['fitted_checkpoint'], cached['latest']):
                if ref is not None:
                    store.load_checkpoint(ArtifactRef(**ref))
            return cached
    store = EvidenceStore.open(directory, identity) if directory.exists() else EvidenceStore.create(directory, identity)
    if previous is not None and (previous['candidate_id'] != candidate_id(method) or previous['preparation'] != cohort):
        raise ValueError('continuation must preserve HPO candidate/preparation')
    markers = [row for row in store.iter_rows() if row['kind'] == 'training_checkpoint']
    resume = ArtifactRef(**max(markers, key=lambda row: row['update'])['checkpoint_ref']) if markers else None
    result = train_preparation(method, bank, key, maximum, store, envelope, resume)
    if result.status == 'interrupted':
        raise OperationalLimitError('HPO training paused at a completed checkpoint boundary; resume the same attempt')
    zero = _zero_validation_risk(bank)
    selected = select_predictor(method, result.selected_validation_mse, zero, asdict(result.selected), result.costs) if result.status == 'completed' else None
    payload = {'candidate_id': candidate_id(method), 'method_config': method.as_dict(), 'preparation': cohort, 'scheduled_maximum': maximum, 'updates_completed': result.updates_completed, 'incremental_updates': result.updates_completed-(previous['updates_completed'] if previous else 0), 'status': result.status, 'failure_reason': result.failure_reason, 'score': selected['score'] if selected else None, 'fitted_score': result.selected_validation_mse, 'zero_score': zero, 'predictor_mode': selected['config']['predictor_mode'] if selected else None, 'selected_update': result.selected_update, 'fitted_checkpoint': asdict(result.selected) if result.selected else None, 'active_checkpoint': selected['checkpoint'] if selected else None, 'latest': asdict(result.latest) if result.latest else None, 'validation_trajectory': [{name: value for name, value in row.items() if name != 'task_mse'} for row in result.validation_trajectory], 'source_hash': bank.source_hash, 'key': key.as_dict(), 'unique_source_labels': bank.unique_labels, 'episode_presentations': result.episode_presentations, 'costs': result.costs, 'receipt': asdict(result.receipt), 'store_path': str(directory.relative_to(attempt)), 'store_identity': identity}
    _write_fit_receipt(path, payload)
    return payload


def tune(config, output, *, calibration=None, resume=False):
    if type(config) is not StudyConfig or config.phase not in (Phase.EXPLORE, Phase.HPO):
        raise ValueError('source-only tuner rejects protected/smoke/fixture configurations')
    if calibration is None:
        raise ValueError('an actual successful calibration artifact is required before HPO; pass --calibration')
    calibration_path = Path(calibration).resolve()
    gate = read_json(calibration_path)
    if gate.get('confirmatory') is not False or gate.get('status') != 'completed' or gate.get('decision', {}).get('action') != 'launch_hpo' or gate.get('forecast', {}).get('admission') not in ('ADMITTED_WITHOUT_WALLTIME_CAP', 'ADMITTED_WITHIN_SUPPLIED_CAP'):
        raise ValueError('source-learning calibration and full-family resource admission gates must pass')
    if gate.get('scientific_hash') != _draft_scientific_hash():
        raise ValueError('calibration scientific content differs; rerun calibration after scientific changes')
    attempt = Path(output).resolve() if resume else _attempt(output, 'hpo')
    recorded = OperationalEnvelope(**read_json(attempt/'hpo-context.json')['envelope']) if resume else None
    runtime, envelope = _stage_runtime(config, storage_path=attempt, envelope=recorded)
    config = replace(config, phase=Phase.HPO, max_outer_updates=8000)
    scientific_hash = _draft_scientific_hash()
    context = {'config': config.as_dict(), 'scientific_hash': scientific_hash, 'calibration_hash': _hash_file(calibration_path), 'envelope': asdict(envelope)}
    if resume:
        if read_json(attempt/'hpo-context.json') != context:
            raise ValueError('HPO resume identity/configuration changed')
        if (attempt/'selection.json').exists():
            return SelectionManifest(attempt/'selection.json', read_json(attempt/'selection.json'))
    else:
        _atomic_json(attempt/'hpo-context.json', context)
    banks = {}
    fit_directory = attempt/'fit-ledger'
    fit_directory.mkdir(exist_ok=True)

    def bank_for(cohort):
        if cohort not in banks:
            banks[cohort] = source_bank(config, RngKey('HPO2026110301', Phase.HPO, replicate=cohort))
        return banks[cohort]

    def fit(method, cohort, maximum, previous=None):
        key = RngKey('HPO2026110301', Phase.HPO, replicate=cohort)
        bank = bank_for(cohort)
        return _fit_hpo_candidate(method, cohort, maximum, config, bank, key, attempt, envelope, scientific_hash, previous)

    def random_fit(method, cohort):
        bank = bank_for(cohort)
        key = RngKey('HPO2026110301', Phase.HPO, replicate=cohort)
        path = fit_directory/(candidate_id(method)+'-'+str(cohort)+'-random.json')
        if path.exists():
            cached = _read_fit_receipt(path)
            if cached is not None:
                if cached['source_hash'] != bank.source_hash or cached['method_config'] != method.as_dict() or cached['key'] != key.as_dict():
                    raise ValueError('cached B8 validation identity differs')
                return dict(cached, validation=None, receipt=asdict(ArtifactRef(str(path.relative_to(attempt)), _hash_file(path), path.stat().st_size, 'random-validation')))
        from .meta import validate
        meta = get_method('B8').initialize(method, key)
        try:
            observation = validate(meta, method, bank.validation)
            status, reason, score = 'completed', None, observation['mean_noisy_query_mse']
        except (FloatingPointError, RuntimeError) as exc:
            status, reason, score = 'failed', str(exc), None
            observation = None
        payload = {'candidate_id': candidate_id(method), 'method_config': method.as_dict(), 'preparation': cohort, 'scheduled_maximum': 0, 'updates_completed': 0, 'status': status, 'failure_reason': reason, 'score': score, 'selected_update': 0, 'initializer_hash': _meta_hash(meta), 'key': key.as_dict(), 'source_hash': bank.source_hash, 'unique_source_labels': bank.unique_labels, 'validation': observation}
        _write_fit_receipt(path, payload)
        return dict(payload, validation=None, receipt=asdict(ArtifactRef(str(path.relative_to(attempt)), _hash_file(path), path.stat().st_size, 'random-validation')))

    result = _tune_procedures(config, fit, random_fit, lambda row: _hpo_svd_screen(row, banks, attempt))
    payload = {'schema_version': 1, 'phase': Phase.HPO.value, 'confirmatory': False, 'config': config.as_dict(), 'scientific_hash': scientific_hash, 'calibration': {'path': str(calibration_path), 'sha256': _hash_file(calibration_path)}, 'environment': runtime, 'envelope': asdict(envelope), 'claim_scope': 'source-only model/procedure selection; no primary inference', 'tie_rules': 'ZERO first; earliest validation checkpoint then configuration ID; mean validation scores on identical complete comparison cohorts', **result}
    payload['selection_hash'] = content_hash(payload)
    path = attempt/'selection.json'
    _atomic_json(path, payload)
    return SelectionManifest(path, payload)
