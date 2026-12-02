"""Frozen family execution and explicitly nonconfirmatory scheduler fixtures."""
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import time
import sys
import uuid
from collections.abc import Mapping

import numpy as np

from .config import METHOD_IDS, TRAINED_IDS, MethodConfig, OperationalEnvelope, Phase, StudyConfig, validate_config
from .data import RngKey, content_hash, exploratory_case, protected_case, score_prediction, source_bank
from .protocol import FrozenManifest, issue_capability
from .runtime import OperationalLimitError, configure_runtime, discover_runtime, peak_rss_bytes, resolve_envelope, resource_monitor, timed_call
from .store import ArtifactRef, DiagnosticRow, EvidenceStore, LossRow, TerminalRecord, _atomic_json, _hash_file, _json_record, read_json, safe_member


@dataclass(frozen=True)
class PreparationResult:
    preparation: int
    status: str
    method_terminals: tuple
    source_hash: str
    costs: Mapping


@dataclass(frozen=True)
class _ExecutionSpec:
    config: StudyConfig
    methods: Mapping
    preparation_methods: Mapping
    root_seed: str
    data_phase: Phase
    scientific_hash: str
    protocol_hash: str | None
    envelope: OperationalEnvelope
    capability: object = None
    manifest: FrozenManifest | None = None
    diagnostics: bool = True
    unprepared_rate: float = .01
    progress: object = None
    deadline_ns: int | None = None

    @property
    def identity(self):
        return {'study_id': self.config.study_id, 'phase': self.config.phase.value, 'config_hash': content_hash({'study_config': self.config.as_dict(), 'methods': _json_record(self.methods), 'preparation_methods': _json_record(self.preparation_methods), 'diagnostics': self.diagnostics, 'unprepared_rate': self.unprepared_rate}), 'study_config': self.config.as_dict(), 'methods': _json_record(self.methods), 'preparation_methods': _json_record(self.preparation_methods), 'scientific_hash': self.scientific_hash, 'protocol_hash': self.protocol_hash, 'data_root': self.root_seed, 'data_phase': self.data_phase.value, 'confirmatory': self.config.phase == Phase.CONFIRM, 'envelope': asdict(self.envelope), 'diagnostics': self.diagnostics}


def read_campaign_identity(path):
    return read_json(Path(path)/'identity.json')


def scheduled_units(manifest):
    if type(manifest) is not FrozenManifest or manifest.payload['campaign_role'] != 'confirmation':
        raise ValueError('actual frozen confirmation manifest required')
    config = validate_config(dict(manifest.payload['study_config']), Phase.CONFIRM)
    for preparation in range(config.preparations):
        for task in range(config.target_tasks):
            for method in METHOD_IDS:
                yield {'preparation': preparation, 'task': task, 'method': method, 'step': 5}


def _spec_from_frozen(manifest):
    if type(manifest) is not FrozenManifest or manifest.payload['campaign_role'] != 'confirmation':
        raise ValueError('confirmation refuses unchecked/fixture manifests')
    capability = issue_capability(manifest)
    return _ExecutionSpec(validate_config(dict(manifest.payload['study_config']), Phase.CONFIRM), manifest.payload['methods'], manifest.payload['preparation_methods'], manifest.payload['protected_root'], Phase.CONFIRM, manifest.payload['scientific_manifest']['content_hash'], manifest.payload['protocol_hash'], OperationalEnvelope(**dict(manifest.payload['envelope'])), capability, manifest, True, manifest.payload['diagnostics']['UNPREPARED_F_rate'])


def _prepare(spec, preparation, root):
    from .baselines import get_method
    from .meta import train_preparation
    from .tuning import _meta_from_checkpoint, _meta_hash, _read_fit_receipt, _write_fit_receipt, select_predictor
    start = time.perf_counter_ns()
    key = RngKey(spec.root_seed, spec.data_phase, replicate=preparation)
    bank = source_bank(spec.config, key, spec.capability)
    directory = root/'preparations'/str(preparation)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/'prepared.json'
    context = {'identity': spec.identity, 'key': key.as_dict(), 'source_hash': bank.source_hash}
    prepared = _read_fit_receipt(path) if path.exists() else None
    if prepared is not None:
        if prepared['context'] != context:
            raise ValueError('prepared source/configuration changed during resume')
    else:
        assets = {}
        offset = preparation % len(TRAINED_IDS)
        order = TRAINED_IDS[offset:]+TRAINED_IDS[:offset]
        for method_id in order:
            method = MethodConfig(**dict(spec.preparation_methods[method_id]))
            asset_path = directory/'assets'/(method_id+'.json')
            asset_path.parent.mkdir(exist_ok=True)
            cached = _read_fit_receipt(asset_path) if asset_path.exists() else None
            if cached is not None:
                if cached['context'] != context or cached['asset']['training_config'] != method.as_dict():
                    raise ValueError('cached method asset differs from source/scientific identity')
                assets[method_id] = cached['asset']
                continue
            identity = dict(spec.identity, source_hash=bank.source_hash, method_id=method_id)
            store_path = directory/'training'/method_id
            store = EvidenceStore.open(store_path, identity) if store_path.exists() else EvidenceStore.create(store_path, identity)
            markers = [row for row in store.iter_rows() if row['kind'] == 'training_checkpoint']
            latest = max(markers, key=lambda row: row['update']) if markers else None
            resume = ArtifactRef(**latest['checkpoint_ref']) if latest else None
            envelope = spec.envelope
            if spec.deadline_ns is not None:
                remaining = (spec.deadline_ns-time.perf_counter_ns())/1e9
                if remaining <= 0:
                    raise OperationalLimitError('supplied campaign invocation walltime reached before source fit')
                envelope = replace(envelope, walltime_seconds=remaining)
            result = train_preparation(method, bank, key, spec.config.max_outer_updates, store, envelope, resume, progress=spec.progress)
            if result.status == 'interrupted':
                raise OperationalLimitError('source preparation interrupted at a committed update; resume same campaign')
            zero = math.fsum(float(np.mean(episode.query_y**2)) for episode in bank.validation)/len(bank.validation)
            selected = select_predictor(method, result.selected_validation_mse, zero, asdict(result.selected), result.costs) if result.status == 'completed' else None
            if selected is not None and spec.methods[method_id]['predictor_mode'] == 'zero':
                selected = dict(selected, config=dict(spec.methods[method_id]), checkpoint=None, score=zero)
            assets[method_id] = {'status': result.status, 'failure_reason': result.failure_reason, 'training_config': method.as_dict(), 'predictor_config': selected['config'] if selected else method.as_dict(), 'active_checkpoint': selected['checkpoint'] if selected else None, 'fitted_checkpoint': asdict(result.selected) if result.selected else None, 'store_path': str(store_path.relative_to(root)), 'store_identity': identity, 'source_hash': bank.source_hash, 'unique_source_labels': bank.unique_labels, 'episode_presentations': result.episode_presentations, 'selected_update': result.selected_update, 'costs': result.costs}
            _write_fit_receipt(asset_path, {'context': context, 'asset': assets[method_id]})
        for method_id in ('B0', 'B8'):
            assets[method_id] = {'status': 'completed', 'failure_reason': None, 'predictor_config': dict(spec.methods[method_id]), 'active_checkpoint': None, 'source_hash': bank.source_hash, 'unique_source_labels': bank.unique_labels, 'episode_presentations': 0, 'costs': {'source_training': False}}
        prepared = {'context': context, 'assets': assets, 'unique_source_labels': bank.unique_labels, 'source_hash': bank.source_hash, 'training_order': list(order), 'preparation_wall_ns': time.perf_counter_ns()-start, 'peak_rss_bytes': peak_rss_bytes()}
        _write_fit_receipt(path, prepared)
    metas, configs, hashes = {}, {}, {}
    for method_id in METHOD_IDS:
        asset = prepared['assets'][method_id]
        configs[method_id] = MethodConfig(**dict(asset['predictor_config']))
        if asset['status'] != 'completed' or configs[method_id].predictor_mode == 'zero':
            meta = {}
        elif asset['active_checkpoint'] is not None:
            checkpoint_store = EvidenceStore.open(safe_member(root, asset['store_path']), asset['store_identity'])
            meta = _meta_from_checkpoint(checkpoint_store, ArtifactRef(**asset['active_checkpoint']))
        else:
            meta = get_method(method_id).initialize(configs[method_id], key)
        metas[method_id] = meta
        hashes[method_id] = _meta_hash(meta) if asset['status'] == 'completed' else content_hash({'unavailable': method_id, 'cause': asset['failure_reason'], 'source_hash': bank.source_hash})
    return prepared, metas, configs, hashes, bank, key


def _score(values, case):
    if not np.all(np.isfinite(values)):
        raise FloatingPointError('nonfinite query prediction')
    try:
        return score_prediction(values, case)
    except ValueError as exc:
        if 'nonfinite scorer loss' not in str(exc):
            raise
        raise FloatingPointError(str(exc)) from exc


def _diagnostic(spec, preparation, task, metas, configs, bank, key, case, primary_prediction, root, ridge):
    from .baselines import get_method
    from .diagnostics import diagnose_task, source_diagnostic_inputs
    total = sum(len(episode.support.X)+len(episode.query_inputs.X) for episode in bank.train)
    source = source_diagnostic_inputs(bank, 256 if spec.config.phase == Phase.CONFIRM else min(256, total))
    unprepared = get_method('F').initialize(configs['F'], key.child('diagnostic', 'UNPREPARED_F'))
    result = diagnose_task(metas['F'], configs['F'], case.support, case.query_inputs, source, ridge_penalty=ridge['penalty'], Z_meta=metas['B1'] or None, Z_rate=configs['B1'].inner_rate, floor_native_rate=configs['B3'].inner_rate, unprepared_meta=unprepared, unprepared_rate=spec.unprepared_rate, B8_meta=metas['B8'], B8_config=configs['B8'])
    actual = np.asarray(result['full']['predictions']['5'])
    if not np.allclose(actual, primary_prediction, rtol=1e-9, atol=1e-11):
        raise ValueError('diagnostic5-step prediction differs from primary F')
    result['same_asset_ridge_selection'] = ridge
    result['scorer_losses'] = {'full': {step: _score(np.asarray(values, dtype=np.float64), case) for step, values in result['full']['predictions'].items()}, 'frozen_tangent': {step: _score(np.asarray(values, dtype=np.float64), case) for step, values in result['frozen_tangent']['predictions'].items()}, 'controls': {}}
    for name, control in result['controls'].items():
        if 'prediction' in control:
            result['scorer_losses']['controls'][name] = _score(np.asarray(control['prediction'], dtype=np.float64), case)
        elif 'predictions' in control:
            result['scorer_losses']['controls'][name] = {step: _score(np.asarray(values, dtype=np.float64), case) for step, values in control['predictions'].items()}
    result.update(study_id=spec.config.study_id, phase=spec.config.phase.value, preparation=preparation, task=task, support_hash=case.support.observation_hash, query_hash=case.query_inputs.observation_hash, scientific_hash=spec.scientific_hash, protocol_hash=spec.protocol_hash)
    digest = content_hash(result)
    directory = root/'diagnostics'
    directory.mkdir(exist_ok=True)
    path = directory/(digest+'.json')
    if not path.exists():
        _atomic_json(path, result)
    elif read_json(path) != result:
        raise ValueError('diagnostic content-addressed artifact collision')
    return DiagnosticRow(spec.config.study_id, spec.config.phase.value, preparation, task, 'F', 'completed', asdict(ArtifactRef(str(path.relative_to(root)), _hash_file(path), path.stat().st_size, 'diagnostic')))


def _evaluate(spec, preparation, store):
    from .baselines import get_method
    prepared, metas, configs, hashes, bank, key = _prepare(spec, preparation, store.path)
    existing = list(store.iter_rows(preparation=preparation))
    terminals = [row for row in existing if row['kind'] == 'terminal']
    if terminals:
        if len(terminals) != len(METHOD_IDS):
            raise ValueError('partial preparation terminal block')
        return PreparationResult(preparation, 'completed' if all(row['status'] == 'completed' for row in terminals) else 'failed', tuple(terminals), bank.source_hash, prepared)
    completed = {row['task'] for row in existing if row['kind'] == 'loss'}
    ridge = None
    if spec.diagnostics and prepared['assets']['F']['status'] == 'completed':
        from .diagnostics import select_same_asset_ridge
        ridge = select_same_asset_ridge(metas['F'], bank.validation, (.001, .01, .1))
    with store.append_session():
        for task in range(spec.config.target_tasks):
            if task in completed:
                if sum(row['kind'] == 'loss' and row['task'] == task for row in existing) != len(METHOD_IDS):
                    raise ValueError('incomplete committed paired task')
                continue
            task_key = RngKey(key.root, key.phase, key.replicate, task)
            case = protected_case(spec.config, task_key, spec.capability) if spec.config.phase == Phase.CONFIRM else exploratory_case(spec.config, task_key, spec.data_phase)
            offset = (preparation+task) % len(METHOD_IDS)
            order = METHOD_IDS[offset:]+METHOD_IDS[:offset]
            block = []
            F_prediction = None
            for method_id in order:
                asset = prepared['assets'][method_id]
                status, loss, reason = 'completed', None, None
                timing = {'method_order_position': order.index(method_id)}
                if asset['status'] != 'completed':
                    status, reason = 'failed', 'source preparation failed: '+str(asset['failure_reason'])
                else:
                    try:
                        procedure = get_method(method_id)
                        state, adaptation = timed_call('support_adaptation', lambda: procedure.fit_task(metas[method_id], case.support, configs[method_id], False))
                        prediction, measurement = timed_call('query_prediction', lambda: procedure.predict(state, case.query_inputs).detach().numpy())
                        loss = _score(prediction, case)
                        timing.update(adaptation=adaptation, prediction=measurement)
                        if method_id == 'F':
                            F_prediction = prediction.copy()
                        del state, prediction
                    except (FloatingPointError, RuntimeError) as exc:
                        status, reason = 'failed', str(exc)
                checkpoint = asset['active_checkpoint']
                block.append(LossRow(spec.config.study_id, spec.config.phase.value, preparation, task, method_id, 5, status, loss, spec.config.target_queries, case.support.observation_hash, case.query_inputs.observation_hash, hashes[method_id], checkpoint['sha256'] if checkpoint else None, store.identity['config_hash'], spec.protocol_hash, spec.scientific_hash, failure_reason=reason, timing=timing))
            if spec.diagnostics and task < 32:
                try:
                    if F_prediction is None:
                        raise FloatingPointError('primary F unavailable for trajectory diagnostic')
                    block.append(_diagnostic(spec, preparation, task, metas, configs, bank, key, case, F_prediction, store.path, ridge))
                except (FloatingPointError, RuntimeError) as exc:
                    block.append(DiagnosticRow(spec.config.study_id, spec.config.phase.value, preparation, task, 'F', 'failed', None, str(exc)))
            store.commit_block(f'preparation:{preparation}:task:{task}', block, {})
            existing.extend(_json_record(row) for row in block)
            _campaign_guard(spec, store)
            if spec.progress is not None:
                spec.progress({'stage': 'target_evaluation', 'preparation': preparation, 'tasks_completed_in_preparation': task+1, 'scheduled_tasks': spec.config.target_tasks, 'peak_rss_bytes': peak_rss_bytes(), 'numerical_health': 'failed_units_recorded' if any(row.status != 'completed' for row in block) else 'finite_committed_block'})
        terminals = []
        for method_id in METHOD_IDS:
            losses = [row for row in existing if row['kind'] == 'loss' and row['method'] == method_id]
            if len(losses) != spec.config.target_tasks:
                raise ValueError('scheduled method/task inventory incomplete')
            failures = [row['failure_reason'] for row in losses if row['status'] != 'completed']
            terminals.append(TerminalRecord(spec.config.study_id, spec.config.phase.value, preparation, method_id, 'failed' if failures else 'completed', failures[0] if failures else None, {'source_hash': bank.source_hash, 'unique_source_labels': bank.unique_labels, 'task_count': spec.config.target_tasks, 'prepared_artifact': f'preparations/{preparation}/prepared.json'}))
        store.commit_block(f'preparation:{preparation}:terminal', terminals, {})
    return PreparationResult(preparation, 'completed' if all(row.status == 'completed' for row in terminals) else 'failed', tuple(_json_record(row) for row in terminals), bank.source_hash, prepared)


def progress_health(store):
    completed = failed = terminal = diagnostics_failed = 0
    for row in store.iter_rows():
        if row['kind'] == 'loss':
            completed += row['status'] == 'completed'
            failed += row['status'] != 'completed'
        elif row['kind'] == 'terminal':
            terminal += 1
        elif row['kind'] == 'diagnostic' and row['status'] != 'completed':
            diagnostics_failed += 1
    config = validate_config(dict(store.identity['study_config']))
    receipts = [read_json(path) for path in (store.path/'receipts').glob('execution-*.json')]
    resource = resource_monitor(store.path, OperationalEnvelope(**dict(store.identity['envelope'])))
    return {'completed_loss_units': completed, 'failed_loss_units': failed, 'method_preparations_terminal': terminal, 'preparations_terminal': terminal//len(METHOD_IDS), 'scheduled_loss_units': config.preparations*config.target_tasks*len(METHOD_IDS), 'diagnostic_failures': diagnostics_failed, 'peak_rss_bytes': peak_rss_bytes(), 'elapsed_wall_ns': sum(row['elapsed_wall_ns'] for row in receipts), 'elapsed_scope': 'completed invocation receipts; live invocation time emitted by confirm progress', 'storage_bytes': resource._disk_bytes(), 'numerical_health': 'failures_recorded' if failed or diagnostics_failed else 'finite_completed_records'}


def _campaign_guard(spec, store):
    if spec.deadline_ns is not None and time.perf_counter_ns() >= spec.deadline_ns:
        raise OperationalLimitError('supplied campaign invocation walltime reached; resume same committed units')
    return resource_monitor(store.path, spec.envelope).check()


def _run_body(spec, output, resume, stop_after_preparations=None):
    configure_runtime(spec.envelope)
    output = Path(output).resolve()
    store = EvidenceStore.open(output, spec.identity) if resume else EvidenceStore.create(output, spec.identity)
    _campaign_guard(spec, store)
    with store.append_session():
        if (output/'terminal.json').exists():
            result = {'schema_version': 1, 'status': read_json(output/'terminal.json')['status'], 'confirmatory': spec.config.phase == Phase.CONFIRM, 'run_path': str(output), 'protocol_hash': spec.protocol_hash, 'scientific_hash': spec.scientific_hash, 'health': progress_health(store)}
            return result
        for preparation in range(spec.config.preparations):
            _evaluate(spec, preparation, store)
            if stop_after_preparations is not None and preparation+1 >= stop_after_preparations and preparation+1 < spec.config.preparations:
                return {'status': 'interrupted', 'confirmatory': False, 'run_path': str(output), 'health': progress_health(store)}
        health = progress_health(store)
        if health['completed_loss_units']+health['failed_loss_units'] != health['scheduled_loss_units'] or health['method_preparations_terminal'] != spec.config.preparations*len(METHOD_IDS):
            raise ValueError('incomplete frozen unit family; no scientific completion')
        status = 'failed' if health['failed_loss_units'] else 'completed'
        store.finalize(status)
        result = {'schema_version': 1, 'status': status, 'confirmatory': spec.config.phase == Phase.CONFIRM, 'run_path': str(output), 'protocol_hash': spec.protocol_hash, 'scientific_hash': spec.scientific_hash, 'health': health}
        return result


def _run(spec, output, resume, stop_after_preparations=None):
    started = time.perf_counter_ns()
    if spec.envelope.walltime_seconds is not None:
        spec = replace(spec, deadline_ns=started+int(spec.envelope.walltime_seconds*1e9))
    output = Path(output).resolve()
    status, failure, result = 'invalid', None, None
    try:
        result = _run_body(spec, output, resume, stop_after_preparations)
        status = result['status']
    except Exception as exc:
        from .runtime import is_resource_interruption
        status = 'interrupted' if is_resource_interruption(exc) else 'invalid'
        failure = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        if (output/'identity.json').is_file():
            monitor = resource_monitor(output, spec.envelope)
            receipt = {'schema_version': 1, 'status': status, 'failure_reason': failure, 'elapsed_wall_ns': time.perf_counter_ns()-started, 'peak_rss_bytes': peak_rss_bytes(), 'storage_bytes': monitor._disk_bytes(), 'resource_scope_roots': [str(path) for path in monitor.roots], 'scope': 'this invocation; sum retained execution receipts for campaign paid wall time', 'scientific_hash': spec.scientific_hash, 'protocol_hash': spec.protocol_hash}
            receipt['sha256'] = content_hash(receipt)
            _atomic_json(output/'receipts'/('execution-'+uuid.uuid4().hex+'.json'), receipt)
    costs = []
    for path in sorted((output/'receipts').glob('execution-*.json')):
        receipt = read_json(path)
        if receipt['sha256'] != content_hash({name: value for name, value in receipt.items() if name != 'sha256'}):
            raise ValueError('execution cost receipt corruption')
        costs.append(receipt)
    result['costs'] = {'paid_execution_wall_ns': sum(row['elapsed_wall_ns'] for row in costs), 'invocation_count': len(costs), 'peak_rss_bytes': max(row['peak_rss_bytes'] for row in costs), 'storage_bytes': costs[-1]['storage_bytes'], 'scope': 'execution invocations including interruptions; HPO, pilot and replay costs recorded separately'}
    if result['status'] != 'interrupted' and not (output/'campaign.json').exists():
        _atomic_json(output/'campaign.json', result)
    return result


def run_fixture(config, methods, output, *, diagnostics=True, resume=False, stop_after_preparations=None):
    if type(config) is not StudyConfig or config.phase != Phase.FIXTURE or config.preparations is None or config.target_tasks is None or set(methods) != set(METHOD_IDS):
        raise ValueError('explicit small nonconfirmatory fixture required')
    from .tuning import _draft_scientific_hash
    spec = _ExecutionSpec(config, methods, {name: methods[name] for name in TRAINED_IDS}, 'mechanism2026110302', Phase.MECHANISM, _draft_scientific_hash(), None, OperationalEnvelope(4*1024**3, None, 1), diagnostics=diagnostics)
    return _run(spec, output, resume, stop_after_preparations)


def evaluate_preparation(manifest, preparation_id, store):
    spec = _spec_from_frozen(manifest)
    if store.identity != spec.identity:
        if _json_record(store.identity) != spec.identity:
            raise ValueError('campaign store differs from frozen manifest')
    return _evaluate(spec, preparation_id, store)


def _confirmation_storage_admission(manifest, output, resume=False, *, identity=None):
    """Check the actual output before work, deducting validated resumed bytes."""
    from .runtime import available_disk_bytes
    envelope = OperationalEnvelope(**dict(manifest.payload['envelope']))
    projection = manifest.payload.get('storage_projection')
    if projection is None and envelope.disk_bytes is not None:
        return None  # Preserved historical finite-limit fixture protocols.
    if projection is None:
        raise ValueError('confirmation destination storage projection is missing')
    required = projection.get('required_additional_storage_bytes')
    if type(required) not in (int, float) or not math.isfinite(required) or required < 0:
        raise ValueError('invalid confirmation storage projection')
    root = Path(output).resolve()
    written = 0
    terminal = False
    if resume and root.exists():
        if identity is None:
            raise ValueError('validated frozen identity required for capacity-aware resume')
        EvidenceStore.open(root, identity)
        written = sum(path.stat().st_size for path in root.rglob('*') if path.is_file() and not path.is_symlink())
        terminal = (root/'terminal.json').is_file()
    remaining = 0 if terminal else max(0, required-written)
    free = available_disk_bytes(root)
    if free <= 0 or remaining > free:
        raise OperationalLimitError(f'actual confirmation destination space insufficient: required remaining {remaining} bytes, available {free} bytes; restore capacity or relocate and resume unchanged frozen units')
    return {'event': 'storage_admission', 'destination': str(root), 'required_remaining_bytes': remaining, 'actual_free_disk_bytes': free, 'already_written_bytes': written, 'terminal_run': terminal}


def confirm(manifest, output, resume=False):
    spec = _spec_from_frozen(manifest)  # integrity/capability before any source/target generation
    admission = _confirmation_storage_admission(manifest, output, resume, identity=spec.identity)
    if admission is not None:
        print(json.dumps(admission, sort_keys=True, allow_nan=False), file=sys.stderr, flush=True)
    from dataclasses import replace
    last = [None]
    started = time.perf_counter_ns()
    def progress(event):
        now = time.monotonic()
        if last[0] is None or now-last[0] >= 60:
            print(json.dumps({'event': 'progress', 'invocation_elapsed_wall_ns': time.perf_counter_ns()-started, **event}, sort_keys=True, allow_nan=False), file=sys.stderr, flush=True)
            last[0] = now
    spec = replace(spec, progress=progress)
    result = _run(spec, output, resume)
    path = Path(output).resolve()/'campaign.json'
    return ArtifactRef('campaign.json', _hash_file(path), path.stat().st_size, 'confirmation')
