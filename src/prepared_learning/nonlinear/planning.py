"""Fresh-pilot moments and preparation-level precision/resource planning.

Allocation uses centered paired variability and baseline scales only. Advantage
means/signs are retained as exploratory evidence and do not enter the planner.
Training is imported lazily by the pilot orchestration, never by this arithmetic.
"""
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from contextlib import contextmanager
import math
from pathlib import Path
import time
import uuid
import json
import zlib

import numpy as np
from scipy.stats import chi2, t

from .config import COMPARATOR_IDS, METHOD_IDS, OperationalEnvelope, Phase
from .data import RngKey, content_hash, exploratory_case, score_prediction, source_bank
from .store import ArtifactRef, EvidenceStore, LossRow, TerminalRecord, _atomic_json, _freeze_json, _hash_file, _json_record, read_json


TASK_COUNTS = (128, 256, 512, 1024, 2048)


@contextmanager
def _source_invocation(directory,context,receipt_directory='source-invocations'):
    path=directory/receipt_directory
    path.mkdir(exist_ok=True)
    started=time.perf_counter_ns()
    event={'context':context,'status':'interrupted','failure_reason':None}
    try:
        yield event
    except BaseException as exc:
        event['failure_reason']=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        event['wall_ns']=time.perf_counter_ns()-started
        _atomic_json(path/(uuid.uuid4().hex+'.json'),event)


def pilot_root(selection_hash, study_id):
    if not isinstance(selection_hash, str) or len(selection_hash) != 64 or not isinstance(study_id, str) or not study_id:
        raise ValueError('locked selection content hash and study identity required')
    return content_hash(['nonlinear-pilot-root-scope-v1', 'variance-pilot2026110303', study_id, selection_hash])


@dataclass(frozen=True)
class PilotManifest:
    path: Path
    payload: Mapping

    def __post_init__(self):
        payload = _json_record(self.payload)
        digest = payload.pop('pilot_hash', None)
        if digest != content_hash(payload) or payload.get('phase') != 'pilot' or payload.get('confirmatory') is not False:
            raise ValueError('invalid exploratory pilot manifest identity')
        payload['pilot_hash'] = digest
        object.__setattr__(self, 'path', Path(self.path).resolve())
        object.__setattr__(self, 'payload', _freeze_json(payload))

    def as_dict(self):
        return _json_record(self.payload)


@dataclass(frozen=True)
class Design:
    payload: Mapping
    path: Path | None = None

    def __post_init__(self):
        payload = _json_record(self.payload)
        digest = payload.pop('design_hash', None)
        calculated = content_hash(payload)
        if digest is not None and digest != calculated:
            raise ValueError('design content hash differs')
        payload['design_hash'] = calculated
        object.__setattr__(self, 'payload', _freeze_json(payload))
        if self.path is not None:
            object.__setattr__(self, 'path', Path(self.path).resolve())

    def as_dict(self):
        return _json_record(self.payload)


def pilot_preparation_blocks():
    return (tuple(range(8)), tuple(range(8, 16)))


def pilot_unit_schedule(*, preparation_ids, existing_T, T):
    if T not in TASK_COUNTS or type(existing_T) is not int or not 0 <= existing_T <= T or not preparation_ids or len(set(preparation_ids)) != len(preparation_ids):
        raise ValueError('valid distinct pilot preparations and task extension required')
    return tuple({'phase': 'pilot', 'preparation': preparation, 'task': task, 'method': method, 'step': 5} for preparation in preparation_ids for task in range(existing_T, T) for method in METHOD_IDS)


def variance_block(rows, T):
    if type(T) is not int or T < 2:
        raise ValueError('at least two paired tasks per preparation required')
    grouped, seen = {}, set()
    for record in rows:
        row = _json_record(record)
        if row['phase'] != 'pilot' or row['method'] not in METHOD_IDS or row['step'] != 5 or row['status'] != 'completed':
            raise ValueError('complete five-step exploratory pilot rows required')
        loss = row['loss_mse']
        if type(loss) not in (int, float) or not math.isfinite(loss) or loss < 0 or row['query_count'] != 256:
            raise ValueError('finite noiseless256-query pilot losses required')
        key = (row['preparation'], row['task'], row['method'])
        if key in seen:
            raise ValueError('duplicate pilot scientific unit')
        seen.add(key)
        grouped.setdefault(row['preparation'], {}).setdefault(row['task'], {})[row['method']] = row
    if len(grouped) < 2:
        raise ValueError('preparation variance needs independent preparations')
    means = {method: [] for method in METHOD_IDS}
    paired = {method: [] for method in COMPARATOR_IDS}
    within = {method: [] for method in COMPARATOR_IDS}
    for preparation, tasks in sorted(grouped.items()):
        if set(tasks) != set(range(T)):
            raise ValueError('missing/extra pilot task IDs')
        losses = {method: [] for method in METHOD_IDS}
        for task, methods in sorted(tasks.items()):
            if set(methods) != set(METHOD_IDS):
                raise ValueError('missing pilot method outcome')
            if len({row['support_hash'] for row in methods.values()}) != 1 or len({row['query_hash'] for row in methods.values()}) != 1:
                raise ValueError('pilot methods do not share paired observations')
            for method in METHOD_IDS:
                losses[method].append(methods[method]['loss_mse'])
        for method in METHOD_IDS:
            means[method].append(math.fsum(losses[method])/T)
        for method in COMPARATOR_IDS:
            delta = .98*np.asarray(losses[method])-np.asarray(losses['F'])
            paired[method].append(float(np.mean(delta)))
            within[method].append(float(np.var(delta, ddof=1)))
    comparators = {}
    for method in COMPARATOR_IDS:
        S2 = float(np.var(paired[method], ddof=1))
        W = math.fsum(within[method])/len(within[method])
        raw_B = S2-W/T
        comparators[method] = {'S2': S2, 'W': W, 'raw_B': raw_B, 'B': max(0., raw_B), 'baseline_risk_mean': math.fsum(means[method])/len(means[method]), 'preparation_D': paired[method], 'within_task_D_variances': within[method], 'exploratory_D_mean': math.fsum(paired[method])/len(paired[method])}
    return {'preparations': len(grouped), 'preparation_ids': sorted(grouped), 'tasks_per_preparation': T, 'comparators': comparators, 'preparation_risks': means, 'risk_units': 'noiseless_query_mse', 'variance_units': 'squared_noiseless_query_mse', 'inference_unit': 'independent_preparation'}


def variance_stability(blocks):
    if len(blocks) not in (2, 3):
        raise ValueError('exactly two initial pilot blocks and at most one third block')
    comparators, unstable, degenerate = {}, False, False
    for method in COMPARATOR_IDS:
        values = [block['comparators'][method]['S2'] for block in blocks]
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError('undefined/nonfinite pilot block variance')
        low, high = min(values), max(values)
        if high == 0:
            ratio, status, needs = None, 'two_or_more_exact_zeros', False
            degenerate = True
        elif low == 0:
            ratio, status, needs = None, 'positive_zero_infinite_ratio', True
        else:
            ratio = high/low
            status, needs = 'finite', ratio > 4
        comparators[method] = {'block_S2': values, 'ratio': ratio, 'ratio_status': status, 'unstable': needs}
        unstable = unstable or needs
    return {'code': 'DEGENERATE_VARIANCE_REQUIRES_VERIFICATION' if degenerate else 'VARIANCE_STABILITY_CHECKED', 'add_block': unstable and len(blocks) == 2 and not degenerate, 'remaining_instability': unstable, 'degenerate': degenerate, 'comparators': comparators, 'rule': 'S2 maximum/minimum; signs and comparative means excluded; at most one third8-preparation block'}


def initial_halfwidths(blocks):
    if len(blocks) not in (2, 3) or any(block['preparations'] != 8 or block['tasks_per_preparation'] != 128 for block in blocks):
        raise ValueError('half-width scales fixed from complete initial128-task eight-preparation blocks')
    result = {}
    for method in COMPARATOR_IDS:
        values = [block['comparators'][method]['baseline_risk_mean'] for block in blocks]
        if any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError('zero/nonfinite baseline risk scale requires diagnosis')
        result[method] = .01*math.fsum(values)/len(values)
    return result


def choose_design(options):
    if not options:
        raise ValueError('no feasible candidate designs')
    return min(options, key=lambda row: (row['forecast_seconds'], -row['J'], row['T']))


def _bounded_json_bytes(value):
    if type(value) in (int,float):
        return 32  # Includes signs/exponents for finite float64 and unit IDs.
    if isinstance(value,Mapping):
        return 2+sum(len(json.dumps(str(key)).encode())+1+_bounded_json_bytes(item)+1 for key,item in value.items())
    if isinstance(value,(tuple,list)):
        return 2+sum(_bounded_json_bytes(item)+1 for item in value)
    return len(json.dumps(value,ensure_ascii=True,allow_nan=False).encode())


def publication_resource_profile(root,selection,config,envelope,costs):
    """Resource-only source probe; no comparative pilot means enter admission."""
    from .baselines import get_method
    from .config import MethodConfig
    from .diagnostics import diagnose_task,select_same_asset_ridge,source_diagnostic_inputs
    from .data import TargetSupport
    from .runtime import resource_monitor
    from .tuning import _meta_from_checkpoint
    root=Path(root).resolve()
    if config.phase not in (Phase.PILOT,Phase.FIXTURE):
        raise ValueError('publication cost profiling is exploratory and precedes protection')
    path=root/'publication-resource-profile.json'
    if path.exists():
        profile=read_json(path)
        if profile['selection_hash']!=selection['selection_hash'] or profile['source_config']!=config.as_dict():
            raise ValueError('publication resource profile identity changed')
    else:
        prepared=read_json(root/'preparations/0/prepared.json')
        source_key=prepared['context']['key']
        key=RngKey(source_key['root'][1],Phase(source_key['phase']),replicate=0)
        bank=source_bank(config,key)
        if bank.source_hash!=prepared['source_hash']:
            raise ValueError('resource source regeneration changed observed data')
        metas,methods={},{}
        for name in ('F','B1','B3','B8'):
            asset=prepared['assets'][name]
            methods[name]=MethodConfig(**asset['predictor_config'])
            if asset['status']!='completed':
                raise ValueError('complete source assets required for diagnostic resource profile')
            if asset['active_checkpoint']:
                store=EvidenceStore.open(root/asset['store_path'],asset['store_identity'])
                metas[name]=_meta_from_checkpoint(store,ArtifactRef(**asset['active_checkpoint']))
            else:
                metas[name]=get_method(name).initialize(methods[name],key)
        total=sum(len(episode.support.X)+len(episode.query_inputs.X) for episode in bank.train)
        inputs=source_diagnostic_inputs(bank,min(256,total))
        before=time.perf_counter_ns()
        ridge=select_same_asset_ridge(metas['F'],bank.validation,(.001,.01,.1))
        ridge_ns=time.perf_counter_ns()-before
        unprepared=get_method('F').initialize(methods['F'],key.child('publication-resource-profile','UNPREPARED_F'))
        observed=bank.train[0].support
        support=TargetSupport(observed.X,observed.y,'exploratory_target',observed.key.child('source-only-cost-profile'))
        before=time.perf_counter_ns()
        probe=diagnose_task(metas['F'],methods['F'],support,inputs,inputs,ridge_penalty=ridge['penalty'],Z_meta=metas['B1'],Z_rate=methods['B1'].inner_rate,floor_native_rate=methods['B3'].inner_rate,unprepared_meta=unprepared,unprepared_rate=.01,B8_meta=metas['B8'],B8_config=methods['B8'])
        diagnostic_ns=time.perf_counter_ns()-before
        ratios=[]
        prep_files=task_files=0
        for directory in (root/'preparations').iterdir():
            raw=compressed=count=evaluation_count=0
            for member in directory.rglob('*'):
                if not member.is_file() or member.name=='.lock' or member.name.startswith('.index-'):
                    continue
                in_evaluation=any(part.startswith('evaluation-') for part in member.parts)
                count+=not in_evaluation
                evaluation_count+=in_evaluation
                compressor=zlib.compressobj(6)
                with member.open('rb') as stream:
                    for block in iter(lambda:stream.read(1024*1024),b''):
                        raw+=len(block)
                        compressed+=len(compressor.compress(block))
                compressed+=len(compressor.flush())
            if raw:
                ratios.append(compressed/raw)
            prep_files=max(prep_files,count)
            task_files=max(task_files,math.ceil(evaluation_count/max(1,config.target_tasks)))
        profile={'schema_version':1,'selection_hash':selection['selection_hash'],'source_config':config.as_dict(),'source_hash':bank.source_hash,'source_inputs_hash':inputs.observation_hash,'diagnostic_seconds':diagnostic_ns/1e9,'source_ridge_selection_seconds':ridge_ns/1e9,'diagnostic_json_upper_bytes':_bounded_json_bytes(probe)+16*1024,'largest_observed_preparation_deflate_ratio':max(ratios),'preparation_member_count':prep_files,'task_member_count':task_files,'information_use':'source inputs and measured sizes/times only; no comparative pilot means/signs','qualification':'recorded F/Z/B8 assets; one authorized source support wrapped as exploratory solely for the diagnostic API, not a new independent task or new labels; up to256 canonical source inputs; fixed unprepared profiling rate.01 changes no evaluated procedure; finite-float JSON bound includes16KiB scorer/protocol overhead'}
        _atomic_json(path,profile)
    monitor=resource_monitor(root,envelope)
    usage=monitor.check(force=True)
    publishable=sum(member.stat().st_size for directory in monitor.roots if directory.name!='.venv-nonlinear' for member in directory.rglob('*') if member.is_file() and not member.is_symlink())
    return {'measured_retained_bytes':usage['storage_bytes'],'retained_bytes':usage['storage_bytes']+1024**2,'replay_bytes':math.ceil(2*1.1*(costs['preparation_storage_bytes']+16*costs['family_task_storage_bytes'])),'publication_fixed_bytes':publishable+100*1024**2,'publication_future_ratio':min(1.,max(.65,profile['largest_observed_preparation_deflate_ratio']+.1)),'inventory_bytes_per_preparation':512*(profile['preparation_member_count']+32),'inventory_bytes_per_task':512*profile['task_member_count'],'diagnostic_bytes_per_preparation':32*profile['diagnostic_json_upper_bytes'],'diagnostic_seconds_per_task':profile['diagnostic_seconds'],'diagnostic_preparation_seconds':profile['source_ridge_selection_seconds'],'policy':'same runtime storage roots;1MiB pending-manifest headroom;10% raw confirmation/replay allowance; retained publishable bytes plus100MiB source/Git/report reserve; measured largest per-preparation deflate ratio+.1 with.65 floor;512bytes/member inventory reserve; source-probed finite-float diagnostic JSON bound. Forecast, not guaranteed compression.'}


def check_storage_admission(design,root,envelope,*,destination=None):
    from .runtime import resource_monitor, available_disk_bytes
    usage=resource_monitor(root,envelope).check(force=True)
    reserved=design.payload['storage_reservation']
    growth=max(0,usage['storage_bytes']-reserved['retained_bytes'])
    projected=design.payload['forecast_total_study_storage_bytes']+growth*(1+reserved['publication_future_ratio'])
    remaining=max(0,projected-usage['storage_bytes'])
    if envelope.disk_bytes is not None:
        if projected>envelope.disk_bytes:
            raise ValueError('retained study storage grew beyond explicitly supplied external disk limit; replan before protection')
    free=usage['free_disk_bytes'] if destination is None else available_disk_bytes(destination)
    if envelope.disk_bytes is None and remaining>free:
        raise ValueError(f"actual remaining filesystem space is insufficient: required additional {remaining} bytes, available {free} bytes; resolve capacity and resume equivalent work")
    return {'status':'admitted','current_retained_bytes':usage['storage_bytes'],'forecast_total_study_storage_bytes':projected,'required_additional_storage_bytes':remaining,'actual_free_disk_bytes':free,'destination':str(Path(root if destination is None else destination).resolve())}


def _halfwidth(J, variance):
    return float(t.ppf(1-.05/(2*10), J-1))*math.sqrt(variance/J)


def _minimum_preparations(variances, h, upper):
    def meets(J):
        return all(_halfwidth(J, variances[method]) <= h[method] for method in COMPARATOR_IDS)
    if upper < 24 or not meets(upper):
        return None
    if meets(24):
        return 24
    low, high = 24, 48
    while high < upper and not meets(high):
        low, high = high, min(upper, high*2)
    high = min(high, upper)
    while low+1 < high:
        midpoint = (low+high)//2
        if meets(midpoint):
            high = midpoint
        else:
            low = midpoint
    return high


def plan_design(pilot, envelope: OperationalEnvelope, *, free_disk_bytes=None, storage_path=None):
    actual_manifest = type(pilot) is PilotManifest
    payload = pilot.as_dict() if actual_manifest else _json_record(pilot)
    if payload.get('phase') != 'pilot' or payload.get('confirmatory') is not False or payload.get('status') != 'valid':
        raise ValueError('valid fresh exploratory pilot required for planning')
    blocks, h, costs = payload['blocks'], payload['h'], payload['costs']
    if set(h) != set(COMPARATOR_IDS) or len(blocks) not in (2, 3) or any(block['preparations'] != 8 for block in blocks):
        raise ValueError('all ten scales and complete independent eight-preparation blocks required')
    base = {'schema_version': 1, 'J': None, 'T': None, 'C': 10, 'margin': .02, 'alpha': .05, 'query_count': 256, 'K': 5, 'h': h, 'selection_hash': payload['selection_hash'], 'pilot_hash': payload.get('pilot_hash'), 'evidence_origin': 'validated_pilot_manifest' if actual_manifest else 'arithmetic_fixture_mapping', 'envelope': _json_record(envelope)}
    resolution = payload['numerical_risk_resolution']
    if not math.isfinite(resolution) or resolution <= 0 or any(not math.isfinite(value) or value <= 10*resolution for value in h.values()):
        return Design(dict(base, status='NUMERICAL_UNRESOLVED', reason='desired half-width is not safely above the recorded numerical risk resolution; no epsilon denominator'))
    allowance = 'selected_T' in payload
    stability = variance_stability(blocks)
    if stability['degenerate'] or (stability['add_block'] and not allowance):
        raise ValueError('pilot variance verification/additional block required before planning')
    for field in ('preparation_seconds', 'family_task_seconds', 'preparation_storage_bytes', 'family_task_storage_bytes', 'peak_rss_bytes'):
        if type(costs[field]) not in (int, float) or not math.isfinite(costs[field]) or costs[field] <= 0:
            raise ValueError('positive complete-family measured time/storage/memory costs required')
    reservation=payload.get('storage_reservation',{})
    storage_fields=('retained_bytes','replay_bytes','publication_fixed_bytes','publication_future_ratio','inventory_bytes_per_preparation','inventory_bytes_per_task','diagnostic_bytes_per_preparation')
    if actual_manifest and not set(storage_fields)<=set(reservation):
        raise ValueError('actual pilot requires measured retained/replay/publication/diagnostic storage projection')
    if any(type(reservation.get(name,0)) not in (int,float) or not math.isfinite(reservation.get(name,0)) or reservation.get(name,0)<0 for name in storage_fields) or reservation.get('publication_future_ratio',0)>1:
        raise ValueError('finite nonnegative storage reservations and bounded publication ratio required')
    if any(type(reservation.get(name,0)) not in (int,float) or not math.isfinite(reservation.get(name,0)) or reservation.get(name,0)<0 for name in ('diagnostic_seconds_per_task','diagnostic_preparation_seconds')):
        raise ValueError('finite nonnegative measured diagnostic times required')
    fixed_storage=sum(reservation.get(name,0) for name in ('retained_bytes','replay_bytes','publication_fixed_bytes'))+reservation.get('publication_future_ratio',0)*reservation.get('replay_bytes',0)
    destination=Path(storage_path) if storage_path is not None else pilot.path.parent if actual_manifest else Path.cwd()
    base['storage_destination']=str(destination.resolve())
    if envelope.disk_bytes is None:
        from .runtime import available_disk_bytes
        if free_disk_bytes is None:
            free_disk_bytes=available_disk_bytes(destination)
        if type(free_disk_bytes) is not int or free_disk_bytes<0:
            raise ValueError('actual free disk snapshot must be nonnegative integer bytes')
        if actual_manifest and 'measured_retained_bytes' not in reservation:
            raise ValueError('actual-capacity planning requires measured already-retained bytes')
        retained=reservation.get('measured_retained_bytes',reservation.get('retained_bytes',0))
        if type(retained) not in (int,float) or not math.isfinite(retained) or retained<0 or retained>reservation.get('retained_bytes',0):
            raise ValueError('invalid measured retained storage')
        total_capacity=free_disk_bytes+retained
        capacity={'mode':'actual_filesystem','free_disk_bytes':free_disk_bytes,'retained_bytes_already_on_disk':retained,'total_capacity_bytes':total_capacity}
    else:
        total_capacity=envelope.disk_bytes
        capacity={'mode':'explicit_external_limit','limit_bytes':envelope.disk_bytes}
    available_storage=max(0,total_capacity-fixed_storage)
    base.update(storage_reservation=reservation,storage_capacity=capacity,available_confirmation_storage_bytes=available_storage)
    if costs['peak_rss_bytes'] > envelope.ram_bytes:
        return Design(dict(base, status='RESOURCE_INFEASIBLE_FOR_DECLARED_PRECISION', reason='measured complete-family peak RSS exceeds operational RAM envelope'))
    grid = (payload['selected_T'],) if allowance else TASK_COUNTS
    options, rejected = [], []
    for T in grid:
        if T not in TASK_COUNTS or (allowance and any(block['tasks_per_preparation'] != T for block in blocks)):
            raise ValueError('selected pilot T requires actual same-preparation extended blocks')
        if allowance:
            variances = {method: max((block['preparations']-1)*block['comparators'][method]['S2']/float(chi2.ppf(.10, block['preparations']-1)) for block in blocks) for method in COMPARATOR_IDS}
        else:
            variances = {method: max(block['comparators'][method]['B'] for block in blocks)+max(block['comparators'][method]['W'] for block in blocks)/T for method in COMPARATOR_IDS}
        if any(not math.isfinite(value) or value < 0 for value in variances.values()):
            raise ValueError('undefined planning variance')
        per_preparation = costs['preparation_seconds']+T*costs['family_task_seconds']+32*reservation.get('diagnostic_seconds_per_task',0)+reservation.get('diagnostic_preparation_seconds',0)
        bytes_per_preparation = 1.1*(costs['preparation_storage_bytes']+T*costs['family_task_storage_bytes'])+reservation.get('diagnostic_bytes_per_preparation',0)
        study_bytes_per_preparation=bytes_per_preparation*(1+reservation.get('publication_future_ratio',0))+reservation.get('inventory_bytes_per_preparation',0)+T*reservation.get('inventory_bytes_per_task',0)
        upper = math.floor(available_storage/study_bytes_per_preparation)
        if envelope.walltime_seconds is not None:
            upper = min(upper, math.floor(envelope.walltime_seconds/per_preparation))
        J = _minimum_preparations(variances, h, upper)
        if J is None:
            rejected.append({'T': T, 'resource_bound_J': upper, 'reason': 'no J>=24 within measured resource envelope satisfies all frozen half-width goals'})
            continue
        options.append({'J': J, 'T': T, 'forecast_seconds': J*per_preparation, 'forecast_storage_bytes': J*bytes_per_preparation,'forecast_total_study_storage_bytes':fixed_storage+J*study_bytes_per_preparation, 'planning_variance': variances, 'resource_bound_J': upper, 'planning_constraints': {method: {'halfwidth': _halfwidth(J, variance), 'goal': h[method]} for method, variance in variances.items()}})
    if not options:
        return Design(dict(base, status='RESOURCE_INFEASIBLE_FOR_DECLARED_PRECISION', rejected_designs=rejected, reason='declared precision does not fit measured resource envelope; J/margin/family are not silently capped'))
    chosen = choose_design(options)
    status = 'PLANNED' if allowance else 'PILOT_EXTENSION_REQUIRED' if chosen['T'] > payload['task_count'] else 'PILOT_VARIANCE_ALLOWANCE_REQUIRED'
    return Design(dict(base, **chosen, status=status, variance_allowance='normal_theory_90_percent; not distribution_free' if allowance else 'largest_block_B_and_W', candidate_designs=options, rejected_designs=rejected, remaining_variance_instability=stability['remaining_instability'], precision_claim='precision goal, not a power guarantee at the null boundary', next_action='freeze_after_all_gates' if allowance else 'extend_same_pilot_preparations_then_apply_variance_allowance'))


def _collect_initial_pilot(run_preparation):
    records, blocks = [], []
    for block_ids in pilot_preparation_blocks():
        current = [run_preparation(preparation, 128) for preparation in block_ids]
        records.extend(current)
        if any(row['status'] != 'completed' for row in current):
            return {'status': 'blocked', 'code': 'NUMERICAL_UNRESOLVED', 'preparation_records': records, 'blocks': blocks, 'h': None}
        blocks.append(variance_block([row for record in current for row in record['rows']], 128))
    stability = variance_stability(blocks)
    if stability['add_block']:
        current = [run_preparation(preparation, 128) for preparation in range(16, 24)]
        records.extend(current)
        if any(row['status'] != 'completed' for row in current):
            return {'status': 'blocked', 'code': 'NUMERICAL_UNRESOLVED', 'preparation_records': records, 'blocks': blocks, 'h': None}
        blocks.append(variance_block([row for record in current for row in record['rows']], 128))
        stability = variance_stability(blocks)
    return {'status': 'blocked' if stability['degenerate'] else 'valid', 'code': stability['code'], 'preparation_records': records, 'blocks': blocks, 'stability': stability, 'h': None if stability['degenerate'] else initial_halfwidths(blocks)}


def _run_pilot_preparation(selection, config, preparation, existing_T, T, output, envelope):
    """Actual exploratory prepare/evaluate unit; extension reuses immutable fits.

    The public pilot validates primary shape. Explicit small configs are also
    accepted by this private worker for numerical integration fixtures; their
    embedded StudyConfig remains fixture-role and cannot pass freeze.
    """
    import torch
    from .baselines import get_method
    from .config import MethodConfig, TRAINED_IDS
    from .meta import train_preparation
    from .runtime import OperationalLimitError, configure_runtime, peak_rss_bytes, timed_call
    from .tuning import _meta_from_checkpoint, _meta_hash, _read_fit_receipt, _store_identity, _write_fit_receipt, select_predictor

    configure_runtime(envelope)
    root = Path(output).resolve()
    directory = root/'preparations'/str(preparation)
    directory.mkdir(parents=True, exist_ok=True)
    data_phase = Phase.MECHANISM if config.phase == Phase.FIXTURE else Phase.PILOT
    root_seed = 'mechanism2026110302' if config.phase == Phase.FIXTURE else pilot_root(selection['selection_hash'], config.study_id)
    key = RngKey(root_seed, data_phase, replicate=preparation)
    base_config = config
    context = {'selection_hash': selection['selection_hash'], 'scientific_hash': selection['scientific_hash'], 'source_config': base_config.as_dict(), 'key': key.as_dict()}
    prepared_path = directory/'prepared.json'
    prepared = _read_fit_receipt(prepared_path) if prepared_path.exists() else None
    start_preparation = time.perf_counter_ns()
    training_presentations = 0
    if prepared is not None:
        if prepared['context'] != context:
            raise ValueError('pilot prepared asset identity changed')
    else:
        if existing_T:
            raise ValueError('pilot extension requires previously completed prepared assets')
        with _source_invocation(directory,context) as event:
            bank = source_bank(base_config, key)
            assets = {}
            offset = preparation % len(TRAINED_IDS)
            order = TRAINED_IDS[offset:]+TRAINED_IDS[:offset]
            for method_id in order:
                entry = selection['methods'][method_id]
                method = MethodConfig(**dict(entry['training_config']))
                asset_path=directory/'assets'/(method_id+'.json')
                asset_path.parent.mkdir(exist_ok=True)
                cached=_read_fit_receipt(asset_path) if asset_path.exists() else None
                if cached is not None:
                    if cached['context']!=context or cached['asset']['source_hash']!=bank.source_hash or cached['asset']['training_config']!=method.as_dict():
                        raise ValueError('cached pilot source asset changed')
                    assets[method_id]=cached['asset']
                    continue
                path = directory/'training'/method_id
                identity = dict(_store_identity(base_config, Phase.PILOT, selection['scientific_hash']), selection_hash=selection['selection_hash'])
                store = EvidenceStore.open(path, identity) if path.exists() else EvidenceStore.create(path, identity)
                markers = [row for row in store.iter_rows() if row['kind'] == 'training_checkpoint']
                previous = max(markers, key=lambda row: row['update']) if markers else None
                ref = ArtifactRef(**previous['checkpoint_ref']) if previous else None
                before = previous['update'] if previous else 0
                result = train_preparation(method, bank, key, selection['maximum_updates'], store, envelope, ref)
                if result.status == 'interrupted':
                    raise OperationalLimitError('pilot preparation checkpointed; resume the same preparation, not a fresh seed')
                zero_score = math.fsum(float(np.mean(episode.query_y**2)) for episode in bank.validation)/len(bank.validation)
                outcome = select_predictor(method, result.selected_validation_mse, zero_score, asdict(result.selected), result.costs) if result.status == 'completed' else None
                if outcome and entry['predictor_config']['predictor_mode'] == 'zero':
                    outcome = dict(outcome, config=dict(entry['predictor_config']), checkpoint=None, score=zero_score)
                assets[method_id] = {'status': result.status, 'failure_reason': result.failure_reason, 'training_config': method.as_dict(), 'predictor_config': outcome['config'] if outcome else method.as_dict(), 'active_checkpoint': outcome['checkpoint'] if outcome else None, 'fitted_checkpoint': asdict(result.selected) if result.selected else None, 'store_path': str(path.relative_to(root)), 'store_identity': identity, 'source_hash': bank.source_hash, 'costs': result.costs, 'selected_update': result.selected_update, 'selected_noisy_query_mse': outcome['score'] if outcome else None, 'training_episode_presentations': result.episode_presentations}
                _write_fit_receipt(asset_path,{'context':context,'asset':assets[method_id]})
            for method_id in ('B0', 'B8'):
                entry = selection['methods'][method_id]
                assets[method_id] = {'status': 'completed', 'failure_reason': None, 'predictor_config': dict(entry['predictor_config']), 'source_hash': bank.source_hash, 'active_checkpoint': None, 'costs': {'source_meta_training': False}}
            event['status']='completed'
        source_events=[read_json(path) for path in (directory/'source-invocations').glob('*.json')]
        if any(event['context']!=context for event in source_events):
            raise ValueError('pilot source timing identity changed')
        preparation_ns=sum(event['wall_ns'] for event in source_events)
        training_presentations=sum(asset.get('training_episode_presentations',0) for asset in assets.values())
        prepared = {'context': context, 'assets': assets, 'source_hash': bank.source_hash, 'unique_source_labels': bank.unique_labels, 'preparation_wall_ns': preparation_ns, 'training_episode_presentations': training_presentations, 'training_method_order': list(order), 'peak_rss_bytes': peak_rss_bytes()}
        _write_fit_receipt(prepared_path, prepared)
    training_presentations=prepared['training_episode_presentations'] if existing_T==0 else 0
    metas, configs, initializer_hashes = {}, {}, {}
    for method_id in METHOD_IDS:
        asset = prepared['assets'][method_id]
        method = MethodConfig(**dict(asset['predictor_config']))
        configs[method_id] = method
        if asset['status'] != 'completed' or method.predictor_mode == 'zero':
            meta = {}
        elif asset['active_checkpoint'] is not None:
            store = EvidenceStore.open(root/asset['store_path'], asset['store_identity'])
            meta = _meta_from_checkpoint(store, ArtifactRef(**asset['active_checkpoint']))
        else:
            meta = get_method(method_id).initialize(method, key)
        metas[method_id] = meta
        initializer_hashes[method_id] = _meta_hash(meta)
    config = replace(config, target_tasks=T)
    identity = dict(_store_identity(config, Phase.PILOT, selection['scientific_hash']), selection_hash=selection['selection_hash'])
    eval_path = directory/f'evaluation-{existing_T}-{T}'
    store = EvidenceStore.open(eval_path, identity) if eval_path.exists() else EvidenceStore.create(eval_path, identity)
    cost_path = eval_path/'evaluation-cost.json'
    rows = list(store.iter_rows())
    existing_tasks = {row['task'] for row in rows if row['kind'] == 'loss'}
    evaluation_ns = 0
    start_evaluation = time.perf_counter_ns()
    if not (eval_path/'terminal.json').exists():
        task_costs=eval_path/'task-costs'
        task_costs.mkdir(exist_ok=True)
        with _source_invocation(eval_path,{'evaluation_identity':identity},'evaluation-invocations') as event,store.append_session():
            for task in range(existing_T, T):
                if task in existing_tasks:
                    if sum(row['kind'] == 'loss' and row['task'] == task for row in rows) != len(METHOD_IDS):
                        raise ValueError('pilot task block is incomplete')
                    continue
                before = time.perf_counter_ns()
                case = exploratory_case(config, replace(key, task=task), data_phase)
                offset = (preparation+task) % len(METHOD_IDS)
                order = METHOD_IDS[offset:]+METHOD_IDS[:offset]
                block = []
                for method_id in order:
                    asset = prepared['assets'][method_id]
                    status, reason, loss = 'completed', None, None
                    timing = {'method_order_position': order.index(method_id)}
                    if asset['status'] != 'completed':
                        status, reason = 'failed', 'source preparation failed: '+str(asset['failure_reason'])
                    else:
                        try:
                            procedure = get_method(method_id)
                            state, adaptation = timed_call('support_adaptation', lambda: procedure.fit_task(metas[method_id], case.support, configs[method_id], False))
                            prediction, prediction_time = timed_call('query_prediction256', lambda: procedure.predict(state, case.query_inputs).detach().numpy())
                            if not np.all(np.isfinite(prediction)):
                                raise FloatingPointError('nonfinite target-like prediction')
                            try:
                                loss = score_prediction(prediction, case)
                            except ValueError as exc:
                                if 'nonfinite scorer loss' not in str(exc):
                                    raise
                                raise FloatingPointError(str(exc)) from exc
                            timing.update(adaptation=adaptation, prediction=prediction_time)
                            del state, prediction
                        except (FloatingPointError, RuntimeError) as exc:
                            status, reason = 'failed', str(exc)
                    block.append(LossRow(config.study_id, 'pilot', preparation, task, method_id, 5, status, loss, config.target_queries, case.support.observation_hash, case.query_inputs.observation_hash, initializer_hashes[method_id], asset['active_checkpoint']['sha256'] if asset['active_checkpoint'] else None, identity['config_hash'], None, selection['scientific_hash'], failure_reason=reason, timing=timing))
                before_publish=time.perf_counter_ns()-before
                block[0]=replace(block[0],timing=dict(block[0].timing,pilot_task_wall_ns_before_publish=before_publish))
                store.commit_block('target-task:'+str(task), block, {})
                rows.extend(_json_record(row) for row in block)
                elapsed=time.perf_counter_ns()-before
                _write_fit_receipt(task_costs/(str(task)+'.json'),{'task':task,'identity_hash':content_hash(identity),'wall_ns':elapsed,'before_publish_ns':before_publish})
            failures = {method: [row['failure_reason'] for row in rows if row['kind'] == 'loss' and row['method'] == method and row['status'] != 'completed'] for method in METHOD_IDS}
            terminals = [TerminalRecord(config.study_id, 'pilot', preparation, method, 'failed' if failures[method] else 'completed', failures[method][0] if failures[method] else None, {'task_range': [existing_T, T], 'source_hash': prepared['source_hash']}) for method in METHOD_IDS]
            previous=[row for row in rows if row['kind']=='terminal']
            if previous:
                if sorted(previous,key=lambda row:row['method'])!=sorted((_json_record(row) for row in terminals),key=lambda row:row['method']):
                    raise ValueError('committed pilot terminals disagree with complete task outcomes')
            else:
                store.commit_block('preparation-terminal', terminals, {})
            event['status']='completed'
        if not cost_path.exists():
            durations=[]
            unmeasured_io=[]
            for task in range(existing_T,T):
                path=task_costs/(str(task)+'.json')
                receipt=_read_fit_receipt(path) if path.exists() else None
                if receipt is not None:
                    if receipt['task']!=task or receipt['identity_hash']!=content_hash(identity):
                        raise ValueError('pilot task timing identity changed')
                    durations.append(receipt['wall_ns'])
                else:
                    current=[row for row in rows if row['kind']=='loss' and row['task']==task]
                    durations.append(max(sum(row['timing'].get(label,{}).get('wall_ns',0) for row in current for label in ('adaptation','prediction')),max((row['timing'].get('pilot_task_wall_ns_before_publish',0) for row in current),default=0)))
                    unmeasured_io.append(task)
            evaluation_ns=sum(durations)
            invocations=[read_json(path) for path in (eval_path/'evaluation-invocations').glob('*.json')]
            _write_fit_receipt(cost_path, {'evaluation_wall_ns': evaluation_ns, 'paid_evaluation_wall_ns':sum(row['wall_ns'] for row in invocations),'task_range': [existing_T, T], 'unmeasured_publication_io_tasks':unmeasured_io,'scope': 'all committed task durations across invocations; interrupted paid wall time separate; any unmeasured crash-boundary publication I/O explicitly listed'})
        store.finalize('failed' if any(failures.values()) else 'completed')
    cost_receipt = _read_fit_receipt(cost_path)
    if cost_receipt is None:
        raise ValueError('pilot evaluation costs are not committed')
    evaluation_ns = cost_receipt['evaluation_wall_ns']
    rows = [row for row in store.iter_rows() if row['kind'] == 'loss']
    expected = {(task, method) for task in range(existing_T, T) for method in METHOD_IDS}
    if {(row['task'], row['method']) for row in rows} != expected:
        raise ValueError('pilot evaluation unit inventory incomplete')
    status = 'completed' if all(row['status'] == 'completed' for row in rows) else 'failed'
    return {'preparation': preparation, 'status': status, 'rows': rows, 'source_hash': prepared['source_hash'], 'source_key': key.as_dict(), 'unique_source_labels': prepared['unique_source_labels'], 'initializer_hashes': initializer_hashes, 'prepared_path': str(prepared_path.relative_to(root)), 'prepared_sha256': _hash_file(prepared_path), 'evaluation_store': str(eval_path.relative_to(root)), 'evaluation_identity_sha256': _hash_file(eval_path/'identity.json'), 'evaluation_terminal_sha256': _hash_file(eval_path/'terminal.json'), 'task_range': [existing_T, T], 'training_episode_presentations': training_presentations, 'costs': {'preparation_seconds': prepared['preparation_wall_ns']/1e9, 'family_task_seconds': evaluation_ns/max(1, T-existing_T)/1e9, 'evaluation_invocation_seconds': (time.perf_counter_ns()-start_evaluation)/1e9, 'peak_rss_bytes': peak_rss_bytes(), 'preparation_storage_bytes': sum(path.stat().st_size for path in directory.rglob('*') if path.is_file() and not any(part.startswith('evaluation-') for part in path.parts)), 'family_task_storage_bytes': sum(path.stat().st_size for path in eval_path.rglob('*') if path.is_file())/max(1, T-existing_T)}}


def _cost_summary(records):
    if not records:
        raise ValueError('pilot has no measured complete-family costs')
    return {name: max(record['costs'][name] for record in records) if name in ('peak_rss_bytes', 'preparation_storage_bytes', 'family_task_storage_bytes') else math.fsum(record['costs'][name] for record in records)/len(records) for name in ('preparation_seconds', 'family_task_seconds', 'peak_rss_bytes', 'preparation_storage_bytes', 'family_task_storage_bytes')}


def _publish_pilot(path, payload):
    payload = dict(payload)
    payload.pop('pilot_hash', None)
    payload['pilot_hash'] = content_hash(payload)
    _atomic_json(path, payload)
    return PilotManifest(path, payload)


def load_pilot(path):
    pilot = PilotManifest(path, read_json(path))
    if pilot.payload['status'] != 'valid':
        raise ValueError('incomplete/invalid pilot cannot enter precision planning')
    expected_h = initial_halfwidths(pilot.payload['initial_blocks'])
    if dict(pilot.payload['h']) != expected_h:
        raise ValueError('initial128-task precision scales changed')
    return pilot


def run_pilot(selection, output, *, resume=False):
    from .config import MethodConfig, TRAINED_IDS, validate_config
    from .tuning import SelectionManifest, _attempt, _draft_scientific_hash, _stage_runtime
    if type(selection) is not SelectionManifest or not selection.path.is_file() or selection.payload['status'] != 'resolved':
        raise ValueError('pilot requires an actual resolved source-only SelectionManifest')
    selected = selection.as_dict()
    if read_json(selection.path) != selected or selected['scientific_hash'] != _draft_scientific_hash():
        raise ValueError('HPO selection/scientific content changed before fresh pilot')
    source_config = validate_config(selected['config'], Phase.HPO)
    if set(selected['methods']) != set(METHOD_IDS) or selected['maximum_updates'] not in (2000, 4000, 8000):
        raise ValueError('resolved complete family and common adequately trained budget required')
    for method_id in METHOD_IDS:
        entry = selected['methods'][method_id]
        for name in ('training_config', 'predictor_config') if method_id in TRAINED_IDS else ('predictor_config',):
            config = MethodConfig(**entry[name])
            if config.method_id != method_id or (config.input_dimension, config.width, config.steps) != (8, 32, 5):
                raise ValueError('resolved method shape/identity differs from primary contract')
    config = replace(source_config, phase=Phase.PILOT, max_outer_updates=selected['maximum_updates'], target_tasks=128, preparations=None)
    root = Path(output).resolve() if resume else _attempt(output, 'pilot')
    recorded = OperationalEnvelope(**read_json(root/'pilot-context.json')['envelope']) if resume else None
    runtime, envelope = _stage_runtime(config, storage_path=root, envelope=recorded)
    context = {'selection_hash': selected['selection_hash'], 'scientific_hash': selected['scientific_hash'], 'source_config': config.as_dict(), 'envelope': asdict(envelope), 'base_root': 'variance-pilot2026110303', 'root': pilot_root(selected['selection_hash'], config.study_id), 'phase': 'pilot'}
    if resume:
        if read_json(root/'pilot-context.json') != context:
            raise ValueError('pilot resume configuration/identity changed')
        if (root/'pilot.json').exists():
            return PilotManifest(root/'pilot.json', read_json(root/'pilot.json'))
    else:
        _atomic_json(root/'pilot-context.json', context)
        _atomic_json(root/'selection.json', selected)
    result = _collect_initial_pilot(lambda preparation, tasks: _run_pilot_preparation(selected, config, preparation, 0, tasks, root, envelope))
    records = result.pop('preparation_records')
    costs = _cost_summary(records)
    compact = [{name: value for name, value in record.items() if name != 'rows'} for record in records]
    payload = {'schema_version': 1, 'phase': 'pilot', 'confirmatory': False, 'selection_hash': selected['selection_hash'], 'scientific_hash': selected['scientific_hash'], 'selection_artifact': {'path': 'selection.json', 'sha256': _hash_file(root/'selection.json')}, 'source_config': config.as_dict(), 'initial_tasks': 128, 'task_count': 128, 'preparation_records': compact, 'initial_blocks': result['blocks'], 'costs': costs, 'numerical_risk_resolution': 1e-9, 'numerical_resolution_basis': 'prefitting CPU float64 discrepancy allowance, requiring half-width>10x this value; not a universal certified bound', 'environment': runtime, 'envelope': asdict(envelope), 'inference_unit': 'independent_preparation', 'planning_mean_use': 'baseline risk scales only; paired advantage signs/means cannot change method or design', **result}
    if payload['status']=='valid':
        payload['storage_reservation']=publication_resource_profile(root,selected,config,envelope,costs)
    return _publish_pilot(root/'pilot.json', payload)


def _load_pilot_rows(pilot):
    from .store import safe_member
    root = pilot.path.parent
    rows = []
    for record in pilot.payload['preparation_records']:
        path = safe_member(root, record['evaluation_store'])
        if _hash_file(path/'identity.json') != record['evaluation_identity_sha256'] or _hash_file(path/'terminal.json') != record['evaluation_terminal_sha256']:
            raise ValueError('pilot store identity/terminal hash changed')
        store = EvidenceStore.open(path, read_json(path/'identity.json'))
        current = [row for row in store.iter_rows() if row['kind'] == 'loss']
        lo, hi = record['task_range']
        if {(row['preparation'], row['task'], row['method']) for row in current} != {(record['preparation'], task, method) for task in range(lo, hi) for method in METHOD_IDS}:
            raise ValueError('pilot store scientific unit inventory differs')
        rows.extend(current)
    return rows


def extend_pilot(pilot, T):
    from .config import validate_config
    from .store import safe_member
    from .tuning import _draft_scientific_hash, _stage_runtime, load_selection
    if type(pilot) is not PilotManifest or pilot.payload['status'] != 'valid':
        raise ValueError('extension requires a valid actual PilotManifest')
    if T not in TASK_COUNTS or T < pilot.payload['task_count']:
        raise ValueError('pilot extension keeps preparations and only adds an admissible task prefix')
    payload = pilot.as_dict()
    root = pilot.path.parent
    path = root/f'pilot-T{T}.json'
    if path.exists():
        result = load_pilot(path)
        if result.payload['selection_hash'] != payload['selection_hash'] or result.payload['previous_pilot_hash'] != payload['pilot_hash']:
            raise ValueError('existing pilot extension belongs to a different parent')
        return result
    selection_path = safe_member(root, payload['selection_artifact']['path'])
    if _hash_file(selection_path) != payload['selection_artifact']['sha256'] or payload['scientific_hash'] != _draft_scientific_hash():
        raise ValueError('pilot selection/scientific content changed before extension')
    selection = load_selection(selection_path).as_dict()
    config = validate_config(payload['source_config'], Phase.PILOT)
    recorded = OperationalEnvelope(**payload['envelope'])
    _, envelope = _stage_runtime(config, storage_path=root, envelope=recorded)
    if asdict(envelope) != payload['envelope']:
        raise ValueError('pilot operational envelope changed without a recorded event')
    current_T = payload['task_count']
    ids = sorted({record['preparation'] for record in payload['preparation_records']})
    additions = [_run_pilot_preparation(selection, config, preparation, current_T, T, root, envelope) for preparation in ids] if T > current_T else []
    if any(record['status'] != 'completed' for record in additions):
        raise ValueError('pilot extension has failed required outcomes; diagnose before planning')
    rows = _load_pilot_rows(pilot)+[row for record in additions for row in record['rows']]
    blocks = [variance_block([row for row in rows if row['preparation'] in block['preparation_ids']], T) for block in payload['initial_blocks']]
    records = payload['preparation_records']+[{name: value for name, value in record.items() if name != 'rows'} for record in additions]
    payload.update(previous_pilot_hash=payload['pilot_hash'], task_count=T, selected_T=T, blocks=blocks, preparation_records=records, costs=_cost_summary(additions) if additions else payload['costs'], stability=variance_stability(blocks))
    payload['storage_reservation']=publication_resource_profile(root,selection,config,envelope,payload['costs'])
    # h and initial_blocks are copied unchanged; extension adds no independent j.
    return _publish_pilot(path, payload)


def write_planned_design(pilot, output, *, confirmation_output=None):
    envelope = OperationalEnvelope(**dict(pilot.payload['envelope']))
    destination=Path(output).resolve().parent if confirmation_output is None else Path(confirmation_output).resolve()
    preliminary = plan_design(pilot, envelope, storage_path=destination)
    if preliminary.payload['status'] in ('PILOT_EXTENSION_REQUIRED', 'PILOT_VARIANCE_ALLOWANCE_REQUIRED'):
        pilot = extend_pilot(pilot, preliminary.payload['T'])
        final = plan_design(pilot, envelope, storage_path=destination)
        data = final.as_dict()
        data.pop('design_hash')
        data.update(allocation_design=preliminary.as_dict(), final_pilot_path=str(pilot.path), cost_recalculated_after_extension=True)
        final = Design(data, output)
    else:
        final = Design(preliminary.as_dict(), output)
    _atomic_json(Path(output), final.as_dict())
    return final
