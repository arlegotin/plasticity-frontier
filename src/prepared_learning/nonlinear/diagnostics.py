"""Prespecified mechanism artifacts; protected trajectories require orchestration."""
from datetime import UTC, datetime
from dataclasses import asdict, replace
import math
from pathlib import Path
import uuid

import numpy as np
import torch

from .adaptation import adapt_neural, trajectory
from .baselines import feature_map, get_method, ridge_fit
from .config import MethodConfig, Phase, RANDOM_RATES, TRAINED_IDS
from .data import QueryInputs, RngKey, SourceBank, SourceEpisode, TargetSupport, array_hash, content_hash, rng_for
from .models import Trajectory, augment, construct_task, initial_c, parameter_counts, predict_neural, predict_q
from .store import ArtifactRef, _atomic_json, _hash_file, _json_record


DIAGNOSTIC_TASK_IDS = tuple(range(32))
DIAGNOSTIC_STEPS = (0, 1, 2, 5, 10)
DIAGNOSTIC_KERNEL_INPUT_COUNT = 16
FROZEN_ORIGINAL_U_INNER_COUNT = 41
SECONDARY_ARMS = {name: {'status': 'NOT_RUN', 'selected': name in ('width8', 'width64', 'high_frequency_shift'), 'inferential': False} for name in ('width8', 'width64', 'traditional_sine', 'isotropic_shift', 'high_frequency_shift', 'real_dataset_follow_on')}


def source_diagnostic_inputs(bank: SourceBank, count=256):
    if type(bank) is not SourceBank or type(count) is not int or count < 1:
        raise ValueError('fixed observed SourceBank and positive source-input count required')
    seen, rows = set(), []
    for episode in bank.train:
        for block in (episode.support.X, episode.query_inputs.X):
            for row in block:
                identity = row.tobytes()
                if identity not in seen:
                    seen.add(identity)
                    rows.append(row)
                    if len(rows) == count:
                        return QueryInputs(np.array(rows), 'train', bank.key.child('diagnostic', 'canonical-source-inputs', count))
    raise ValueError('fewer than requested distinct source-training inputs')


def _jacobian(state, inputs, frozen_original_rows=0):
    if type(inputs) is not QueryInputs or set(state) not in ({'V', 'a'}, {'V', 'a', 'w', 'b'}):
        raise ValueError('neural state and typed query inputs required')
    order = [name for name in ('V', 'a', 'w', 'b') if name in state]
    leaves = {name: state[name].detach().clone().requires_grad_(True) for name in order}
    prediction = predict_neural(leaves, inputs)
    columns = []
    for index in range(len(prediction)):
        gradients = torch.autograd.grad(prediction[index], tuple(leaves.values()), retain_graph=index+1 < len(prediction))
        parts = [value[frozen_original_rows:].reshape(-1) if name == 'V' else value.reshape(-1) for name, value in zip(order, gradients)]
        columns.append(torch.cat(parts).detach())
    result = torch.stack(columns)
    if not bool(torch.isfinite(result).all()):
        raise FloatingPointError('nonfinite diagnostic Jacobian')
    return result


def neural_kernel(state, inputs, *, frozen_original_rows=0):
    jacobian = _jacobian(state, inputs, frozen_original_rows)
    result = jacobian@jacobian.T
    if not bool(torch.isfinite(result).all()):
        raise FloatingPointError('nonfinite diagnostic kernel')
    return result


def frozen_tangent_trajectory(state, support, inputs, steps=DIAGNOSTIC_STEPS, rate=None, *, alpha=None):
    from .data import require_support
    require_support(support)
    if not steps or any(type(step) is not int or step < 0 for step in steps) or len(set(steps)) != len(steps):
        raise ValueError('distinct nonnegative tangent trajectory steps required')
    support_inputs = QueryInputs(support.X, support.role, support.key)
    Js, Jq = _jacobian(state, support_inputs), _jacobian(state, inputs)
    if alpha is None:
        if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
            raise ValueError('positive scalar tangent rate required')
        rates = torch.full((Js.shape[1],), rate, dtype=torch.float64)
    else:
        if rate is not None or alpha.shape != (Js.shape[1],) or alpha.dtype != torch.float64 or not bool(torch.isfinite(alpha).all()):
            raise ValueError('signed coordinate rates must match the canonical inner order')
        rates = alpha.detach()
    Kss, Kqs = (Js*rates)@Js.T, (Jq*rates)@Js.T
    fS, fQ = predict_neural(state, support_inputs).detach(), predict_neural(state, inputs).detach()
    y = torch.tensor(support.y, dtype=torch.float64)
    states, predictions = {}, {}
    delta = torch.zeros(Js.shape[1], dtype=torch.float64)
    for step in range(max(steps)+1):
        if step in steps:
            predictions[step] = fQ.clone()
            states[step] = {'linearized_parameter_delta': delta.clone()}
        if step < max(steps):
            # Both recurrences use the old residual; f0 is retained for MAML.
            residual = (fS-y)/len(y)
            fS, fQ = fS-Kss@residual, fQ-Kqs@residual
            delta = delta-rates*(Js.T@residual)
    if any(not bool(torch.isfinite(value).all()) for value in predictions.values()):
        raise FloatingPointError('nonfinite frozen-tangent trajectory')
    return Trajectory(states, predictions)


def frozen_original_rows(meta, method, support, inputs, steps=DIAGNOSTIC_STEPS):
    if method.method_id != 'F' or method.inner_rate is None:
        raise ValueError('frozen-original-U diagnostic requires F and its native scalar rate')
    fixed = meta['U'].detach().clone()
    initial = construct_task(method, meta, False)
    active = {'special_row': initial['V'][-1].detach().clone().requires_grad_(True), 'heads': initial['a'].detach().clone().requires_grad_(True)}
    q = augment(torch.tensor(support.X, dtype=torch.float64))
    y = torch.tensor(support.y, dtype=torch.float64)
    states, predictions = {}, {}
    for step in range(max(steps)+1):
        state = {'V': torch.cat((fixed, active['special_row'][None, :])), 'a': active['heads']}
        if step in steps:
            states[step] = {name: value.detach().clone() for name, value in state.items()}
            predictions[step] = predict_neural(state, inputs).detach()
        if step < max(steps):
            loss = (predict_q(state, q)-y).square().mean()/2
            gradient = torch.autograd.grad(loss, tuple(active.values()))
            active = {name: (value-method.inner_rate*grad).detach().requires_grad_(True) for (name, value), grad in zip(active.items(), gradient)}
    if any(not bool(torch.isfinite(value).all()) for value in predictions.values()):
        raise FloatingPointError('nonfinite frozen-original-U trajectory')
    return Trajectory(states, predictions)


def effective_rate_match(F_state, comparator_state, source_inputs, eta_F):
    if type(source_inputs) is not QueryInputs or source_inputs.role != 'train':
        raise ValueError('effective-rate matching accepts fixed source-training inputs only')
    if type(eta_F) not in (int, float) or not math.isfinite(eta_F) or eta_F <= 0:
        raise ValueError('finite positive F scalar rate required')
    traces = [float(torch.diagonal(neural_kernel(state, source_inputs)).mean()) for state in (F_state, comparator_state)]
    if any(not math.isfinite(value) or value <= 0 for value in traces):
        return {'status': 'undefined', 'matched_rate': None, 'kappa_F': traces[0] if math.isfinite(traces[0]) else None, 'kappa_comparator': traces[1] if math.isfinite(traces[1]) else None, 'reason': 'zero/nonfinite mean kernel diagonal; no epsilon substituted'}
    matched = eta_F*traces[0]/traces[1]
    if not math.isfinite(matched) or matched <= 0:
        return {'status': 'undefined', 'matched_rate': None, 'kappa_F': traces[0], 'kappa_comparator': traces[1], 'reason': 'matched scalar rate is not representable; no epsilon or clipping substituted'}
    return {'status': 'defined', 'matched_rate': matched, 'kappa_F': traces[0], 'kappa_comparator': traces[1], 'F_native_rate': eta_F, 'source_input_hash': source_inputs.observation_hash, 'source_count': len(source_inputs.X), 'scope': 'scalar rate diagnostic only; primary independently tuned results unchanged'}


def select_same_asset_ridge(meta, episodes, penalties):
    if not episodes or any(type(episode) is not SourceEpisode or episode.role != 'validation' for episode in episodes):
        raise ValueError('same-asset ridge tuning accepts noisy source validation only')
    candidates = []
    for penalty in penalties:
        losses = []
        for episode in episodes:
            support = feature_map(meta, torch.tensor(episode.support.X, dtype=torch.float64)).detach()
            query = feature_map(meta, torch.tensor(episode.query_inputs.X, dtype=torch.float64)).detach()
            coefficient, diagnostic = ridge_fit(support, torch.tensor(episode.support.y), penalty)
            prediction = (query@coefficient).detach().numpy()
            loss = float(np.mean((prediction-episode.query_y)**2))
            if not math.isfinite(loss):
                raise FloatingPointError('nonfinite same-asset ridge validation')
            losses.append(loss)
        candidates.append({'penalty': penalty, 'mean_noisy_query_mse': math.fsum(losses)/len(losses), 'task_mse': losses})
    if not candidates:
        raise ValueError('nonempty positive source-only ridge grid required')
    selected = min(candidates, key=lambda row: (row['mean_noisy_query_mse'], content_hash({'penalty': row['penalty']})))
    return {'penalty': selected['penalty'], 'selection_role': 'noisy_source_validation', 'candidates': candidates, 'independently_optimized_primary_baseline': False}


def select_diagnostic_rates(source_cohorts, output):
    if len(source_cohorts) != 4 or {row['key'].replicate for row in source_cohorts} != {0, 1, 2, 3}:
        raise ValueError('UNPREPARED_F selection uses exactly HPO cohorts0,1,2,3')
    candidates = []
    for cohort in sorted(source_cohorts, key=lambda row: row['key'].replicate):
        bank, key, config = cohort['bank'], cohort['key'], cohort['config']
        if type(bank) is not SourceBank or key.phase != Phase.HPO or key.root != 'HPO2026110301' or key != bank.key:
            raise ValueError('diagnostic rates require observed exploratory HPO cohorts')
        initializer_key = key.child('diagnostic', 'UNPREPARED_F')
        method = MethodConfig('F', input_dimension=config.d, width=config.width, steps=5, inner_rate=.01)
        meta = get_method('F').initialize(method, initializer_key)
        identity = content_hash({name: array_hash(value.detach().numpy()) for name, value in meta.items()})
        from .meta import validate
        for rate in RANDOM_RATES:
            try:
                result = validate(meta, replace(method, inner_rate=rate), bank.validation)
                score, status, failure = result['mean_noisy_query_mse'], 'completed', None
            except (FloatingPointError, RuntimeError) as exc:
                score, status, failure = None, 'failed', str(exc)
            candidates.append({'preparation': key.replicate, 'rate': rate, 'initializer_hash': identity, 'source_hash': bank.source_hash, 'key': initializer_key.as_dict(), 'status': status, 'mean_noisy_query_mse': score, 'failure_reason': failure})
    eligible = []
    for rate in RANDOM_RATES:
        rows = [row for row in candidates if row['rate'] == rate]
        if all(row['status'] == 'completed' for row in rows):
            eligible.append((math.fsum(row['mean_noisy_query_mse'] for row in rows)/4, content_hash({'rate': rate}), rate))
    if not eligible:
        raise FloatingPointError('UNPREPARED_F has no complete four-cohort rate candidate')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    path = output/('diagnostic-rates-'+uuid.uuid4().hex+'.json')
    from .tuning import _draft_scientific_hash
    _atomic_json(path, {'status': 'completed', 'confirmatory': False, 'scientific_hash': _draft_scientific_hash(), 'meta_trained': False, 'unprepared_F_rate': min(eligible)[2], 'candidates': candidates, 'rule': 'mean noisy source-validation risk over all four HPO cohorts; finite complete candidates only; ties by rate-configuration hash', 'inner_steps': 5, 'initial_c': 1., 'source_meta_parameters': 0})
    return ArtifactRef(str(path.relative_to(output)), _hash_file(path), path.stat().st_size, 'diagnostic-rates')


def even_target_fixture():
    nodes, weights = np.polynomial.hermite.hermgauss(48)
    x, weights = np.sqrt(2)*nodes, weights/np.sqrt(np.pi)
    omega, amplitude = 1.2, .8
    g = amplitude*(np.cos(omega*x)-np.exp(-omega**2/2))
    key = RngKey('mechanism2026110302', Phase.MECHANISM).child('even-target-fixture')
    sample = rng_for(key).normal(size=(128, 8))
    y = amplitude*(np.cos(omega*sample[:, 0])-np.exp(-omega**2/2))
    z = np.column_stack((sample, np.ones(len(sample)))).T@y/len(sample)
    return {'population_intercept_absolute': abs(float(weights@g)), 'population_direction_absolute': abs(float(weights@(x*g))), 'finite_sample_z_norm': float(np.linalg.norm(z)), 'finite_sample_forced_zero': False, 'quadrature_order': 48, 'expectation': 'standard Gaussian; centered even cosine target; odd linear moment and zero intercept moment', 'key': key.as_dict()}


def diagnose_task(F_meta, method_config, support, inputs, source_inputs, *, ridge_penalty=None, Z_meta=None, Z_rate=None, floor_native_rate=None, unprepared_meta=None, unprepared_rate=None, B8_meta=None, B8_config=None):
    if method_config.method_id != 'F' or type(support) is not TargetSupport or type(inputs) is not QueryInputs:
        raise ValueError('F diagnostics take target support and query inputs, never evaluator truth')
    if source_inputs.role != 'train':
        raise ValueError('source-only diagnostic rate reference required')
    full = trajectory(method_config, F_meta, support, DIAGNOSTIC_STEPS)
    predictions = {step: predict_neural(state, inputs).detach() for step, state in full.states.items()}
    initial = full.states[0]
    tangent = frozen_tangent_trajectory(initial, support, inputs, DIAGNOSTIC_STEPS, method_config.inner_rate)
    frozen = frozen_original_rows(F_meta, method_config, support, inputs)
    diagnostic_inputs = QueryInputs(inputs.X[:DIAGNOSTIC_KERNEL_INPUT_COUNT], inputs.role, inputs.key.child('diagnostic', 'kernel-first16'))
    kernels = {step: neural_kernel(state, diagnostic_inputs) for step, state in full.states.items()}
    base_norm = float(torch.linalg.matrix_norm(kernels[0]))
    if base_norm == 0:
        raise FloatingPointError('zero F diagnostic kernel norm; drift undefined')
    qd = augment(torch.tensor(diagnostic_inputs.X, dtype=torch.float64))
    grams = {step: torch.tanh(qd@state['V'][:-1].T)@torch.tanh(qd@state['V'][:-1].T).T for step, state in full.states.items()}
    gram_norm = float(torch.linalg.matrix_norm(grams[0]).detach())
    movement, saturation = {}, {}
    qq = augment(torch.tensor(inputs.X, dtype=torch.float64))
    for step, state in full.states.items():
        argument = (qq@state['V'][-1]).detach()
        saturation[str(step)] = {'argument_quantiles': torch.quantile(argument, torch.tensor([0., .25, .5, .75, 1.], dtype=torch.float64)).tolist(), 'fraction_abs_argument_gt3': float((argument.abs()>3).to(torch.float64).mean()), 'special_head': float(state['a'][-1].detach()), 'special_contribution': (state['a'][-1]*torch.tanh(argument)).detach().tolist()}
        movement[str(step)] = {'full_parameter_l2': math.sqrt(math.fsum(float((state[name]-initial[name]).detach().square().sum()) for name in initial)), 'original_U_l2': float(torch.linalg.vector_norm((state['V'][:-1]-initial['V'][:-1]).detach())), 'feature_gram_relative_change': float(torch.linalg.matrix_norm((grams[step]-grams[0]).detach()))/gram_norm if gram_norm else None}
    qs = augment(torch.tensor(support.X, dtype=torch.float64))
    y = torch.tensor(support.y, dtype=torch.float64)
    c = float(initial_c(F_meta).detach())
    U = F_meta['U'].detach()
    z = qs.T@y/len(y)
    eta = method_config.inner_rate
    exact = eta*torch.tanh(qq@U.T)@torch.tanh(qs@U.T).T@y/len(y)+c*torch.tanh(eta*c*(qq@z))
    support_loss = (predict_q(initial, qs)-y).square().mean()/2
    gV, ga = torch.autograd.grad(support_loss, (initial['V'], initial['a']))
    floor_method = replace(method_config, method_id='B3')
    floor_initial = construct_task(floor_method, F_meta, False)
    floor = {step: predict_neural(adapt_neural(floor_method, F_meta, support, step, False), inputs).detach().tolist() for step in DIAGNOSTIC_STEPS}
    rates = {'same_asset_linear_floor': dict(effective_rate_match(initial, floor_initial, source_inputs, eta), native_rate=floor_native_rate, causal_swap_rate=eta)}
    controls = {'same_asset_linear_floor': {'predictions': {str(step): values for step, values in floor.items()}, 'independently_trained': False}, 'frozen_original_U': {'predictions': {str(step): value.tolist() for step, value in frozen.predictions.items()}, 'inner_scalar_count': method_config.width+method_config.input_dimension+1, 'independently_trained': False}}
    if floor_native_rate is not None:
        active_floor = replace(floor_method, inner_rate=floor_native_rate)
        controls['same_asset_linear_floor_native_tuned_rate'] = {'prediction': predict_neural(adapt_neural(active_floor, F_meta, support, 5, False), inputs).detach().tolist(), 'rate': floor_native_rate, 'independently_trained': False}
    if ridge_penalty is not None:
        features = feature_map(F_meta, torch.tensor(support.X, dtype=torch.float64)).detach()
        coefficient, solve = ridge_fit(features, y, ridge_penalty)
        ridge = feature_map(F_meta, torch.tensor(inputs.X, dtype=torch.float64)).detach()@coefficient
        controls['same_asset_ridge'] = {'prediction': ridge.detach().tolist(), 'source_selected_penalty': ridge_penalty, 'solve': solve, 'feature_count': features.shape[1], 'independently_trained': False}
    else:
        controls['same_asset_ridge'] = {'status': 'NOT_RUN', 'reason': 'requires source-only selected penalty; none inferred from target'}
    for label, meta, method, native in (('Z', Z_meta, replace(method_config, method_id='B1', inner_rate=Z_rate) if Z_rate is not None else replace(method_config, method_id='B1'), Z_rate), ('UNPREPARED_F', unprepared_meta, replace(method_config, inner_rate=unprepared_rate) if unprepared_rate is not None else method_config, unprepared_rate)):
        if meta is None:
            rates[label] = {'status': 'NOT_RUN', 'reason': 'explicit fixed initializer required'}
            continue
        state = construct_task(method, meta, False)
        matched = effective_rate_match(initial, state, source_inputs, eta)
        rates[label] = dict(matched, native_rate=native)
        if matched['status'] == 'defined':
            active = replace(method, inner_rate=matched['matched_rate'])
            controls[label+'_matched_rate'] = {'prediction': predict_neural(adapt_neural(active, meta, support, 5, False), inputs).detach().tolist(), 'independently_trained': False}
        if native is not None:
            controls[label+'_native_rate'] = {'prediction': predict_neural(adapt_neural(method, meta, support, 5, False), inputs).detach().tolist(), 'independently_trained': False}
    if B8_meta is not None and B8_config is not None:
        zero_head = {'V': B8_meta['V'].detach().clone(), 'a': torch.zeros_like(B8_meta['a'])}
        controls['random_zero_head'] = {'prediction': get_method('B8').predict(get_method('B8').fit_task(zero_head, support, B8_config, False), inputs).detach().tolist(), 'optimizer_config': B8_config.as_dict(), 'incoming_matrix_hash': array_hash(B8_meta['V'].detach().numpy()), 'independently_trained': False}
    return {'schema_version': 1, 'diagnostic_only': True, 'counts': asdict(parameter_counts(method_config, F_meta, initial)), 'c': c, 'eta': eta, 'initial_weight_norm_squared_E0': math.fsum(float(value.detach().square().sum()) for value in initial.values()), 'gradient_block_norms': {'original_V': float(gV[:-1].norm()), 'special_V': float(gV[-1].norm()), 'original_heads': float(ga[:-1].norm()), 'special_head': float(ga[-1].abs())}, 'first_step_max_absolute_error': float(torch.max(torch.abs(predictions[1]-exact))), 'kernel_inputs_hash': diagnostic_inputs.observation_hash, 'kernel_input_count': len(diagnostic_inputs.X), 'full': {'predictions': {str(step): value.tolist() for step, value in predictions.items()}, 'kernels': {str(step): value.tolist() for step, value in kernels.items()}, 'kernel_spectrum': {str(step): torch.linalg.eigvalsh(value).tolist() for step, value in kernels.items()}, 'kernel_trace': {str(step): float(torch.trace(value)) for step, value in kernels.items()}, 'kernel_relative_drift': {str(step): float(torch.linalg.matrix_norm(value-kernels[0]))/base_norm for step, value in kernels.items()}, 'original_feature_grams': {str(step): value.detach().tolist() for step, value in grams.items()}, 'movement': movement, 'saturation': saturation}, 'frozen_tangent': {'predictions': {str(step): value.tolist() for step, value in tangent.predictions.items()}}, 'controls': controls, 'effective_rates': rates, 'causal_claim_original_U_necessary': False, 'independently_prepared_comparisons_required': ['B3', 'B6', 'B7'], 'interpretation': 'drift alone is not useful feature learning; same-state controls are not independently trained primary competitors'}


def mechanism_report(output):
    from checks.nonlinear_reference import adversarial_reference_report, reference_report
    output = Path(output).resolve()
    attempt = output/(datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8])
    attempt.mkdir(parents=True, exist_ok=False)
    reference = reference_report()
    outer = _outer_reference_report()
    adversarial = adversarial_reference_report()
    even = even_target_fixture()
    passed = all(value['status'] == 'pass' for value in (reference, outer, adversarial)) and even['population_intercept_absolute'] < 1e-12 and even['population_direction_absolute'] < 1e-12
    path = attempt/'mechanism.json'
    from .tuning import _draft_scientific_hash
    _atomic_json(path, {'schema_version': 1, 'status': 'completed' if passed else 'failed', 'confirmatory': False, 'scientific_hash': _draft_scientific_hash(), 'reference': reference, 'outer_gradient_checks': outer, 'adversarial': adversarial, 'even_target': even, 'claim_scope': 'independent mechanism/outer-gradient fixtures; no primary statistical evidence', 'artifact_path': str(path)})
    return ArtifactRef(str(path.relative_to(output)), _hash_file(path), path.stat().st_size, 'mechanism')


def _outer_reference_report():
    from checks.nonlinear_reference import central_difference, numpy_outer_objective
    from .config import StudyConfig
    from .data import source_bank
    from .meta import outer_objective
    config = StudyConfig(phase=Phase.FIXTURE, d=3, width=6, support_size=4, train_tasks=3, validation_tasks=2, train_queries=7, validation_queries=9, target_queries=7, logical_meta_batch=3)
    key = RngKey('mechanism2026110302', Phase.MECHANISM)
    bank = source_bank(config, key)
    episodes = [(row.support.X, row.support.y, row.query_inputs.X, row.query_y) for row in bank.train]
    methods, passed = {}, True
    for method_id in TRAINED_IDS:
        method = MethodConfig(method_id, input_dimension=3, width=6, steps=2, outer_rate=.0003, **({'penalty': .03} if method_id in ('B7', 'B9') else {'inner_rate': .03}))
        meta = get_method(method_id).initialize(method, key)
        if method_id == 'B5':
            meta['alpha'] = torch.linspace(-.02, .03, 30, dtype=torch.float64, requires_grad=True)
        objective = outer_objective(get_method(method_id), meta, bank.train, method)
        gradients = dict(zip(meta, torch.autograd.grad(objective, tuple(meta.values()))))
        arrays = {name: value.detach().numpy().copy() for name, value in meta.items()}
        independent = numpy_outer_objective(method_id, arrays, episodes, 2, method.inner_rate, method.penalty)
        blocks = {}
        for name, point in arrays.items():
            actual = gradients[name].detach().numpy()
            norm = float(np.linalg.norm(actual))
            checks = []
            for step in (1e-4, 3e-5, 1e-5):
                numerical = central_difference(lambda value: numpy_outer_objective(method_id, dict(arrays, **{name: value}), episodes, 2, method.inner_rate, method.penalty), point, step)
                error = float(np.linalg.norm(numerical-actual))
                relative = error/norm if norm else None
                checks.append({'step': step, 'absolute_error': error, 'relative_error': relative})
                passed = passed and norm > 1e-8 and relative is not None and relative < 1e-5
            blocks[name] = {'analytic_norm': norm, 'central_differences': checks}
        objective_error = abs(float(objective.detach())-independent)
        passed = passed and objective_error < 1e-10
        methods[method_id] = {'blocks': blocks, 'objective_error': objective_error, 'inner_steps': 2, 'MetaSGD_signed_alpha': method_id == 'B5'}
    return {'status': 'pass' if passed else 'failed', 'methods': methods, 'reference': 'independent NumPy unroll and manual support derivatives; three central-difference sizes per initializer block', 'fixture': config.as_dict(), 'key': key.as_dict()}
