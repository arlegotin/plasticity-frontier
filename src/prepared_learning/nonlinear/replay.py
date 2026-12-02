"""Predetermined arithmetic, checkpoint and fresh-training replay scopes."""
from dataclasses import asdict,dataclass,replace
from datetime import UTC,datetime
from pathlib import Path
from collections.abc import Mapping
import math
import time
import uuid

import numpy as np

from .config import METHOD_IDS,OperationalEnvelope,Phase,validate_config
from .data import RngKey,content_hash,exploratory_case,protected_case,score_prediction
from .store import ArtifactRef,EvidenceStore,LossRow,TerminalRecord,_atomic_json,_freeze_json,_hash_file,_json_record,read_json


@dataclass(frozen=True)
class ReplayResult:
    payload: Mapping

    def __post_init__(self):
        object.__setattr__(self,'payload',_freeze_json(_json_record(self.payload)))

    def as_dict(self):
        return _json_record(self.payload)


def _scope(config,scope):
    if scope not in ('subset','full'):
        raise ValueError('replay scope must be predetermined subset or full')
    return list(range(min(2,config.preparations) if scope=='subset' else config.preparations)),list(range(min(16,config.target_tasks) if scope=='subset' else config.target_tasks))


def _expected(store,config,preparations,tasks):
    pi,ti = {j:i for i,j in enumerate(preparations)},{task:i for i,task in enumerate(tasks)}
    shape = len(preparations),len(tasks),len(METHOD_IDS)
    values,seen,failed = np.zeros(shape),np.zeros(shape,dtype=bool),np.zeros(shape,dtype=bool)
    pairing = np.empty((len(preparations),len(tasks),2),dtype='V32')
    initialized = np.empty((len(preparations),len(METHOD_IDS)),dtype='V32')
    pair_seen,initial_seen = set(),set()
    terminals,count = set(),0
    for row in store.iter_rows():
        if row['kind']=='terminal':
            terminals.add((row['preparation'],row['method']))
        if row['kind']!='loss':
            continue
        j,task,method = row['preparation'],row['task'],row['method']
        if j not in range(config.preparations) or task not in range(config.target_tasks) or method not in METHOD_IDS or row['step']!=5 or row['query_count']!=config.target_queries:
            raise ValueError('original replay campaign has unscheduled outcomes')
        count+=1
        if j not in pi or task not in ti:
            continue
        index,a,b = METHOD_IDS.index(method),pi[j],ti[task]
        if seen[a,b,index]:
            raise ValueError('duplicate replay source unit')
        seen[a,b,index]=True
        failed[a,b,index]=row['status']!='completed'
        values[a,b,index]=row['loss_mse'] if row['status']=='completed' else 0.
        pair = tuple(bytes.fromhex(row[name]) for name in ('support_hash','query_hash'))
        if (a,b) in pair_seen and tuple(value.tobytes() for value in pairing[a,b])!=pair:
            raise ValueError('original methods have unpaired observations')
        pairing[a,b]=pair
        pair_seen.add((a,b))
        initializer = bytes.fromhex(row['initializer_hash'])
        if (a,index) in initial_seen and initialized[a,index].tobytes()!=initializer:
            raise ValueError('original task initializer changed')
        initialized[a,index]=initializer
        initial_seen.add((a,index))
    if count!=config.preparations*config.target_tasks*len(METHOD_IDS) or terminals!={(j,method) for j in range(config.preparations) for method in METHOD_IDS} or not seen.all():
        raise ValueError('incomplete original campaign; replay cannot certify an unfinished family')
    return values,failed,pairing,initialized


def _fixture_spec(identity):
    from .execution import _ExecutionSpec
    config = validate_config(identity['study_config'],Phase.FIXTURE)
    spec = _ExecutionSpec(config,identity['methods'],identity['preparation_methods'],identity['data_root'],Phase(identity['data_phase']),identity['scientific_hash'],None,OperationalEnvelope(**identity['envelope']),diagnostics=identity['diagnostics'])
    if spec.identity!=_json_record(identity):
        raise ValueError('fixture replay identity differs from recorded procedure')
    return spec


def _replay_impl(run:Path,mode,scope,output:Path,*,resume=False)->ReplayResult:
    if mode not in ('arithmetic','checkpoint','retrain'):
        raise ValueError('replay mode must be arithmetic, checkpoint or retrain')
    started = time.perf_counter_ns()
    run,output = Path(run).resolve(),Path(output).resolve()
    identity = read_json(run/'identity.json')
    original = EvidenceStore.open(run,identity)
    if not (run/'terminal.json').exists():
        raise ValueError('incomplete original campaign; superiority/replay certification refused')
    config = validate_config(identity['study_config'])
    preparations,tasks = _scope(config,scope)
    expected,failed,pairing,initialized = _expected(original,config,preparations,tasks)
    confirmatory = config.phase==Phase.CONFIRM
    if config.phase not in (Phase.FIXTURE,Phase.CONFIRM):
        raise ValueError('replay requires a completed frozen campaign or explicit execution fixture')
    directory = output
    if resume and (directory/'replay.json').exists():
        return ReplayResult(read_json(directory/'replay.json'))
    payload = {'schema_version':1,'mode':mode,'scope':scope,'confirmatory':False,'original_campaign_confirmatory':confirmatory,'preparation_ids':preparations,'task_ids':tasks,'methods':list(METHOD_IDS),'compared_loss_units':0,'training_rerun':mode=='retrain','predictions_recomputed':mode!='arithmetic','fresh_method_preparations':0,'timings_remeasured':mode!='arithmetic','bitwise_timing_comparison':False,'adaptation_wall_ns':0,'prediction_wall_ns':0,'status':'matched','protocol_hash':identity['protocol_hash'],'scientific_hash':identity['scientific_hash'],'loss_comparison_tolerances':{'rtol':1e-9,'atol':1e-11,'scope':'same pinned CPU float64 numerical build only; no cross-backend bitwise promise'},'primary_inference_from_replay':False,'claim_scope':{'arithmetic':'raw checksums and selected-unit descriptive arithmetic; no predictions or training rerun','checkpoint':'saved-checkpoint prediction re-evaluation; no fresh meta-training','retrain':'fresh full-budget meta-training followed by selected-unit prediction re-evaluation'}[mode]}
    if mode=='arithmetic':
        if confirmatory:
            from .reporting import independent_verifier
            verification = independent_verifier().verify_bundle(run)
            payload['full_primary_arithmetic_verification']=verification['status']
        if failed.any():
            payload.update(status='blocked',code='ORIGINAL_REQUIRED_OUTCOMES_UNAVAILABLE',descriptive_risks=None)
        else:
            payload['descriptive_risks']={method:float(expected[:,:,index].mean(axis=1).mean()) for index,method in enumerate(METHOD_IDS)}
            payload['compared_loss_units']=expected.size
    else:
        from .baselines import get_method
        from .execution import _campaign_guard,_prepare,_spec_from_frozen
        from .protocol import load_frozen,replay_tolerances
        from .runtime import configure_runtime,timed_call
        spec = _spec_from_frozen(load_frozen(run/'protocol.json')) if confirmatory else _fixture_spec(identity)
        if _json_record(spec.identity)!=_json_record(identity):
            raise ValueError('original resolved procedure differs from frozen replay')
        if confirmatory:
            subset = spec.manifest.payload['replay_subset']
            if _json_record(subset)!={'preparations':[0,1],'tasks':list(range(16)),'methods':list(METHOD_IDS)}:
                raise ValueError('frozen replay subset differs from prespecified first2/all11/first16')
        tolerance = _json_record(spec.manifest.payload['replay_tolerances']) if confirmatory else replay_tolerances()
        payload['loss_comparison_tolerances']={'rtol':tolerance['loss_rtol'],'atol':tolerance['loss_atol'],'scope':'same pinned CPU float64 numerical build only; no cross-backend bitwise promise'}
        configure_runtime(spec.envelope)
        if spec.envelope.walltime_seconds is not None:
            spec = replace(spec,deadline_ns=started+int(spec.envelope.walltime_seconds*1e9))
        store_identity = dict(spec.identity,phase=Phase.DIAGNOSTICS.value,confirmatory=False,config_hash=content_hash({'original_config_hash':identity['config_hash'],'mode':mode,'scope':scope}),replay_mode=mode,replay_scope=scope)
        store = EvidenceStore.open(directory/'evaluation',store_identity) if resume and (directory/'evaluation').exists() else EvidenceStore.create(directory/'evaluation',store_identity)
        mismatches,max_error = [],0.
        committed,terminal_methods = {},set()
        for row in store.iter_rows():
            if row['kind']=='terminal':
                terminal_methods.add((row['preparation'],row['method']))
            elif row['kind']=='loss':
                pair = row['preparation'],row['task']
                committed.setdefault(pair,[]).append(row)
                a,b,index = preparations.index(pair[0]),tasks.index(pair[1]),METHOD_IDS.index(row['method'])
                delta = abs(row['loss_mse']-expected[a,b,index])
                max_error=max(max_error,delta)
                if not math.isclose(row['loss_mse'],expected[a,b,index],rel_tol=tolerance['loss_rtol'],abs_tol=tolerance['loss_atol']):
                    mismatches.append({'preparation':pair[0],'task':pair[1],'method':row['method'],'cause':'noiseless query MSE mismatch','absolute_error':delta})
                payload['adaptation_wall_ns']+=row['timing']['adaptation']['wall_ns']
                payload['prediction_wall_ns']+=row['timing']['prediction']['wall_ns']
                payload['compared_loss_units']+=1
        if any(len(rows)!=len(METHOD_IDS) for rows in committed.values()):
            raise ValueError('partial committed replay task block')
        for a,j in enumerate(preparations):
            root = directory/'fresh-training' if mode=='retrain' else run
            root.mkdir(parents=True,exist_ok=True)
            prepared,metas,configs,hashes,bank,key = _prepare(spec,j,root)
            if mode=='retrain':
                payload['fresh_method_preparations']+=sum(asset['status']=='completed' for name,asset in prepared['assets'].items() if name not in ('B0','B8'))
            if any(asset['status']!='completed' for asset in prepared['assets'].values()) or failed[a].any():
                payload.update(status='blocked',code='ORIGINAL_OR_REPLAY_SOURCE_OUTCOMES_UNAVAILABLE')
                break
            recorded = read_json(run/'preparations'/str(j)/'prepared.json')
            if prepared['source_hash']!=recorded['source_hash'] or any(hashes[method]!=initialized[a,index].tobytes().hex() or prepared['assets'][method].get('selected_update')!=recorded['assets'][method].get('selected_update') for index,method in enumerate(METHOD_IDS)):
                mismatches.append({'preparation':j,'cause':'source/initializer/selected-update mismatch'})
            for b,task in enumerate(tasks):
                if (j,task) in committed:
                    continue
                task_key = RngKey(key.root,key.phase,key.replicate,task)
                case = protected_case(config,task_key,spec.capability) if confirmatory else exploratory_case(config,task_key,spec.data_phase)
                if (case.support.observation_hash,case.query_inputs.observation_hash)!=tuple(value.tobytes().hex() for value in pairing[a,b]):
                    raise ValueError('replay observation regeneration differs from recorded hashes')
                offset = (j+task)%len(METHOD_IDS)
                order = METHOD_IDS[offset:]+METHOD_IDS[:offset]
                block = []
                for method in order:
                    index = METHOD_IDS.index(method)
                    procedure = get_method(method)
                    state,adaptation = timed_call('replay_support_adaptation',lambda:procedure.fit_task(metas[method],case.support,configs[method],False))
                    prediction,measurement = timed_call('replay_query_prediction',lambda:procedure.predict(state,case.query_inputs).detach().numpy())
                    loss = score_prediction(prediction,case)
                    delta = abs(loss-expected[a,b,index])
                    max_error=max(max_error,delta)
                    if not math.isclose(loss,expected[a,b,index],rel_tol=tolerance['loss_rtol'],abs_tol=tolerance['loss_atol']):
                        mismatches.append({'preparation':j,'task':task,'method':method,'cause':'noiseless query MSE mismatch','absolute_error':delta})
                    payload['adaptation_wall_ns']+=adaptation['wall_ns']
                    payload['prediction_wall_ns']+=measurement['wall_ns']
                    checkpoint = prepared['assets'][method]['active_checkpoint']
                    block.append(LossRow(config.study_id,Phase.DIAGNOSTICS.value,j,task,method,5,'completed',loss,config.target_queries,case.support.observation_hash,case.query_inputs.observation_hash,hashes[method],checkpoint['sha256'] if checkpoint else None,store_identity['config_hash'],spec.protocol_hash,spec.scientific_hash,timing={'adaptation':adaptation,'prediction':measurement}))
                    del state,prediction
                store.commit_block(f'replay:{j}:{task}',block,{})
                payload['compared_loss_units']+=len(block)
                _campaign_guard(spec,store)
            if not all((j,method) in terminal_methods for method in METHOD_IDS):
                store.commit_block(f'replay:{j}:terminal',[TerminalRecord(config.study_id,Phase.DIAGNOSTICS.value,j,method,'completed') for method in METHOD_IDS],{})
            del metas,bank
        payload.update(mismatches=mismatches,maximum_absolute_loss_error=max_error)
        if mismatches:
            payload.update(status='mismatch',code='REPLAY_NUMERICAL_MISMATCH')
        if payload['status']!='blocked':
            store.finalize('completed' if not mismatches else 'failed')
    from .runtime import peak_rss_bytes
    payload.update(elapsed_wall_ns=time.perf_counter_ns()-started,peak_rss_bytes=peak_rss_bytes(),scope_limit='subset does not certify unreplayed preparations/tasks; arithmetic never certifies fresh training',artifact_path=str(directory/'replay.json'))
    return ReplayResult(payload)


def replay(run:Path,mode,scope,output:Path,*,resume=False)->ReplayResult:
    if mode not in ('arithmetic','checkpoint','retrain') or scope not in ('subset','full'):
        raise ValueError('valid replay mode and predetermined subset/full scope required')
    run,output = Path(run).resolve(),Path(output).resolve()
    context = {'original_identity_sha256':_hash_file(run/'identity.json'),'mode':mode,'scope':scope}
    directory = output if resume else output/(datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8])
    if resume:
        if read_json(directory/'replay-context.json')!=context:
            raise ValueError('replay resume cannot change source/mode/scope')
    else:
        directory.mkdir(parents=True,exist_ok=False)
        (directory/'receipts').mkdir()
        _atomic_json(directory/'replay-context.json',context)
    started = time.perf_counter_ns()
    status,failure,result = 'interrupted',None,None
    try:
        result = _replay_impl(run,mode,scope,directory,resume=resume)
        status = result.payload['status']
    except Exception as exc:
        failure=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        from .runtime import peak_rss_bytes
        receipt = {'status':status,'failure_reason':failure,'elapsed_wall_ns':time.perf_counter_ns()-started,'peak_rss_bytes':peak_rss_bytes(),'scope':'this replay invocation; interrupted paid time retained','context':context}
        _atomic_json(directory/'receipts'/('invocation-'+uuid.uuid4().hex+'.json'),receipt)
    payload = result.as_dict()
    receipts = [read_json(path) for path in (directory/'receipts').glob('invocation-*.json')]
    payload['paid_invocation_wall_ns']=sum(row['elapsed_wall_ns'] for row in receipts)
    payload['invocation_count']=len(receipts)
    if not (directory/'replay.json').exists():
        _atomic_json(directory/'replay.json',payload)
    from .reporting import _source_root
    source = _source_root(run)
    artifact = directory/'replay.json'
    base = 'source' if run.is_relative_to(source) and artifact.is_relative_to(source) else 'run_parent' if artifact.is_relative_to(run.parent) else 'external'
    relative = str(artifact.relative_to(source if base=='source' else run.parent)) if base!='external' else str(artifact)
    _atomic_json(run/'receipts'/('replay-summary-'+uuid.uuid4().hex+'.json'),{'result':read_json(artifact),'result_ref':{'base':base,'path':relative,'sha256':_hash_file(artifact),'bytes':artifact.stat().st_size},'claim_scope':'completed replay summary; all invocation costs and interruption records remain at the declared replay output'})
    return ReplayResult(payload)
