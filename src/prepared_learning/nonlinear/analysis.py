"""Frozen preparation-level inference. No training or Torch imports."""
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Mapping
import hashlib
import math

import numpy as np
from scipy.stats import t

from .config import COMPARATOR_IDS, METHOD_IDS, Phase, validate_config
from .data import RngKey, content_hash, rng_for
from .protocol import FrozenManifest
from .store import EvidenceStore, LossRow, TerminalRecord, _atomic_json, _freeze_json, _hash_file, _json_record, read_json, safe_member


@dataclass(frozen=True)
class AnalysisResult:
    payload: Mapping

    def __post_init__(self):
        object.__setattr__(self,'payload',_freeze_json(_json_record(self.payload)))

    def as_dict(self):
        return _json_record(self.payload)


def scientific_verdict(statistical, integrity, baseline_adequate, confirmatory):
    if not confirmatory:
        return 'EXPLORATORY_ONLY'
    if not integrity:
        return 'DESIGN_INVALID'
    if not baseline_adequate:
        return 'BASELINE_INADEQUATE'
    return {'ALL_MARGIN_LOWER_BOUNDS_POSITIVE':'SUPPORTED_IN_SCOPE', 'REFUSED_INCOMPLETE':'NUMERICAL_UNRESOLVED'}.get(statistical,statistical)


def _record(row, cls):
    value = _json_record(row)
    if value.pop('schema_version',None) != 1 or value.pop('kind',None) != ('loss' if cls is LossRow else 'terminal'):
        raise ValueError('unexpected scientific record kind/schema')
    return _json_record(cls(**value))


def analyze(manifest: FrozenManifest, rows, terminal, *, diagnostics=None) -> AnalysisResult:
    if type(manifest) is not FrozenManifest:
        raise ValueError('checked frozen manifest required for analysis')
    config = validate_config(dict(manifest.payload['study_config']),Phase.CONFIRM)
    confirmatory = manifest.payload['campaign_role']=='confirmation'
    if confirmatory:
        from .protocol import _validate_frozen_admission
        _validate_frozen_admission(manifest,Path(__file__).resolve().parents[3])
    J,T = config.preparations,config.target_tasks
    values = np.empty((J,len(METHOD_IDS),T),dtype=np.float64)
    present = np.zeros((J,T,len(METHOD_IDS)),dtype=bool)
    successful = np.zeros_like(present)
    row_hashes = np.empty(present.shape,dtype='V32')
    pairing, initialization = {}, {}
    failures = {method:0 for method in METHOD_IDS}
    count = 0
    config_hash = None
    for source in rows:
        row = _record(source,LossRow)
        unit = row['preparation'],row['task'],row['method']
        j,task,method = unit
        index = METHOD_IDS.index(method)
        if not 0<=j<J or not 0<=task<T or present[j,task,index]:
            raise ValueError('duplicate or unscheduled method/task outcome')
        if (row['study_id'],row['phase'],row['step'],row['query_count'],row['protocol_hash'],row['scientific_hash']) != (config.study_id,Phase.CONFIRM.value,5,config.target_queries,manifest.payload['protocol_hash'],manifest.payload['scientific_manifest']['content_hash']):
            raise ValueError('loss identity differs from frozen protocol')
        config_hash = config_hash or row['config_hash']
        if row['config_hash'] != config_hash:
            raise ValueError('mixed resolved configurations')
        pair = row['preparation'],row['task']
        hashes = row['support_hash'],row['query_hash']
        if pairing.setdefault(pair,hashes) != hashes:
            raise ValueError('methods are not paired on identical support/query inputs')
        asset = row['initializer_hash'],row['checkpoint_hash']
        if initialization.setdefault((row['preparation'],row['method']),asset) != asset:
            raise ValueError('initializer/checkpoint changed between target tasks')
        present[j,task,index] = True
        successful[j,task,index] = row['status']=='completed'
        values[j,index,task] = row['loss_mse'] if row['status']=='completed' else 0.
        failures[method] += row['status']!='completed'
        row_hashes[j,task,index] = bytes.fromhex(content_hash(row))
        count += 1
    if not present.all():
        raise ValueError('incomplete frozen family; analysis refuses missing outcomes')
    terminals = [_record(row,TerminalRecord) for row in terminal]
    expected_terminals = {(j,m) for j in range(config.preparations) for m in METHOD_IDS}
    terminal_seen = set()
    for row in terminals:
        unit = row['preparation'],row['method']
        if unit in terminal_seen or unit not in expected_terminals or (row['study_id'],row['phase']) != (config.study_id,Phase.CONFIRM.value):
            raise ValueError('duplicate/unscheduled/mismatched preparation terminal')
        terminal_seen.add(unit)
        failed = not successful[unit[0],:,METHOD_IDS.index(unit[1])].all()
        if (row['status']=='completed') == failed:
            raise ValueError('terminal status contradicts required task outcomes')
    if terminal_seen != expected_terminals:
        raise ValueError('all frozen method/preparations must be terminal before analysis')
    integrity = True
    if confirmatory:
        if diagnostics is None:
            raise ValueError('mandatory first32 diagnostic inventory required')
        diagnostic_units = set()
        for row in diagnostics:
            row = _json_record(row)
            unit = row['preparation'],row['task']
            if unit in diagnostic_units or row['method']!='F' or unit[0] not in range(config.preparations) or unit[1] not in range(32):
                raise ValueError('duplicate/unscheduled trajectory diagnostic')
            diagnostic_units.add(unit)
            integrity &= row['status']=='completed'
        if diagnostic_units != {(j,task) for j in range(config.preparations) for task in range(32)}:
            raise ValueError('incomplete trajectory diagnostic inventory')
    digest = hashlib.sha256(b'[')
    first = True
    for j in range(J):
        for task in range(T):
            for method in sorted(METHOD_IDS):
                if not first:
                    digest.update(b',')
                digest.update(b'"'+row_hashes[j,task,METHOD_IDS.index(method)].tobytes().hex().encode()+b'"')
                first = False
    digest.update(b']')
    payload = {'schema_version':1,'confirmatory':confirmatory,'protocol_hash':manifest.payload['protocol_hash'],'scientific_hash':manifest.payload['scientific_manifest']['content_hash'],'config_hash':config_hash,'J':J,'T':T,'query_count':config.target_queries,'df':J-1,'C':10,'alpha':.05,'margin_fraction':.02,'inference_unit':'independent_preparation','loss_units':'noiseless_query_mse','integrity_gate':bool(integrity),'baseline_adequacy_gate':confirmatory,'failure_counts':failures,'record_count':count,'raw_loss_rows_hash':digest.hexdigest(),'raw_loss_rows_hash_scheme':'SHA256(canonical JSON list of row SHA256 hashes ordered by preparation/task/lexical method)','terminal_rows_hash':content_hash(sorted(terminals,key=lambda row:(row['preparation'],row['method'])))}
    if any(failures.values()):
        payload.update(status='incomplete',statistical_verdict='REFUSED_INCOMPLETE',precision_status='UNAVAILABLE',critical_value=None,risks={name:{'mean':None,'reason':'required family contains failed outcomes; no complete-case mean'} for name in METHOD_IDS},contrasts={name:{'lower':None,'upper':None,'status':'UNAVAILABLE'} for name in COMPARATOR_IDS},preparation_risks=None,scaling_gate=False,scaling_reasons=['required outcomes unavailable'])
    else:
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            preparation = values.mean(axis=2)
            risks = {}
            for index,method in enumerate(METHOD_IDS):
                within = float(values[:,index,:].var(axis=1,ddof=1).mean())
                between = float(preparation[:,index].var(ddof=1))
                risks[method] = {'mean':float(preparation[:,index].mean()),'between_preparation_variance':between,'mean_within_preparation_task_variance':within,'between_component_before_truncation':between-within/T,'between_component':max(0.,between-within/T)}
            critical = float(t.ppf(1-.05/(2*10),J-1))
            contrasts = {}
            h = dict(manifest.payload['h'])
            if set(h)!=set(COMPARATOR_IDS) or any(type(value) not in (int,float) or not math.isfinite(value) or value<=0 for value in h.values()):
                raise ValueError('frozen precision goals must cover all ten comparators')
            for index,method in enumerate(METHOD_IDS):
                if method=='F':
                    continue
                D = .98*preparation[:,index]-preparation[:,0]
                variance = float(D.var(ddof=1))
                se = math.sqrt(variance/J)
                mean = float(D.mean())
                half = critical*se
                baseline = risks[method]['mean']
                contrasts[method] = {'mean_margin':mean,'lower':mean-half,'upper':mean+half,'halfwidth':half,'standard_error':se,'paired_preparation_variance':variance,'mean_within_preparation_margin_variance':float((.98*values[:,index,:]-values[:,0,:]).var(axis=1,ddof=1).mean()),'raw_risk_difference':baseline-risks['F']['mean'],'descriptive_relative_reduction':None if baseline==0 else 1-risks['F']['mean']/baseline,'relative_reduction_status':'UNDEFINED_ZERO_BASELINE' if baseline==0 else 'descriptive_ratio_of_population_risk_estimates','interval_units':'noiseless_query_mse','planned_halfwidth':h[method],'precision_met':half<=h[method]}
        statistical = 'ALL_MARGIN_LOWER_BOUNDS_POSITIVE' if all(row['lower']>0 for row in contrasts.values()) else 'PRIMARY_MINIMUM_ADVANTAGE_RULED_OUT' if any(row['upper']<0 for row in contrasts.values()) else 'INCONCLUSIVE'
        payload.update(status='complete',statistical_verdict=statistical,precision_status='PRECISION_TARGET_MET' if all(row['precision_met'] for row in contrasts.values()) else 'PRECISION_TARGET_UNMET',critical_value=critical,quantile_source='scipy.stats.t.ppf(1-.05/(2*10),J-1)',risks=risks,contrasts=contrasts,preparation_risks={method:preparation[:,index].tolist() for index,method in enumerate(METHOD_IDS)},scaling_gate=False,scaling_reasons=['additional task family/shift evidence and complete cost/replay review required'])
    payload['verdict'] = scientific_verdict(payload['statistical_verdict'],bool(integrity),confirmatory,confirmatory)
    payload['primary_precision_gate'] = payload['verdict']=='SUPPORTED_IN_SCOPE' and payload['precision_status']=='PRECISION_TARGET_MET'
    return AnalysisResult(payload)


def outer_bootstrap(manifest, result, draws=2000):
    if type(draws) is not int or draws<=0:
        raise ValueError('positive outer bootstrap draw count required')
    value = result.as_dict() if type(result) is AnalysisResult else _json_record(result)
    if value['status']!='complete' or value['protocol_hash']!=manifest.payload['protocol_hash']:
        raise ValueError('complete matching primary arithmetic required before sensitivity')
    key = RngKey(manifest.payload['protected_root'],Phase.DIAGNOSTICS).child('analysis','paired-outer-bootstrap-v1',manifest.payload['protocol_hash'])
    generator = rng_for(key)
    indices = generator.integers(0,value['J'],size=(draws,value['J']))
    intervals = {}
    for method in COMPARATOR_IDS:
        D = .98*np.array(value['preparation_risks'][method])-np.array(value['preparation_risks']['F'])
        samples = D[indices].mean(axis=1)
        intervals[method] = {'lower':float(np.quantile(samples,.05/(2*10))),'upper':float(np.quantile(samples,1-.05/(2*10)))}
    return {'role':'sensitivity_only','resampling_unit':'independent_preparation','paired_methods':True,'draws':draws,'key':key.as_dict(),'procedure':'paired percentile bootstrap with Bonferroni tail probabilities; never replaces primary Student intervals','interval_units':'noiseless_query_mse','intervals':intervals}


def analyze_run(manifest,run):
    run = Path(run).resolve()
    identity = read_json(run/'identity.json')
    if identity['protocol_hash']!=manifest.payload['protocol_hash'] or identity['scientific_hash']!=manifest.payload['scientific_manifest']['content_hash']:
        raise ValueError('run does not match frozen manifest')
    store = EvidenceStore.open(run,identity)
    if not (run/'terminal.json').exists():
        raise ValueError('incomplete campaign: superiority analysis refused before all frozen units are terminal')
    terminals,diagnostics = [],[]
    def losses():
        for row in store.iter_rows():
            if row['kind']=='loss':
                yield row
            elif row['kind']=='terminal':
                terminals.append(row)
            elif row['kind']=='diagnostic':
                if row['status']=='completed':
                    reference = row['artifact']
                    path = safe_member(run,reference['path'])
                    if _hash_file(path)!=reference['sha256'] or path.stat().st_size!=reference['bytes']:
                        raise ValueError('trajectory artifact checksum mismatch')
                    value = read_json(path)
                    if (value['preparation'],value['task'],value['protocol_hash'],value['scientific_hash'])!=(row['preparation'],row['task'],manifest.payload['protocol_hash'],manifest.payload['scientific_manifest']['content_hash']):
                        raise ValueError('trajectory artifact belongs to another scientific unit')
                diagnostics.append(row)
    result = analyze(manifest,losses(),terminals,diagnostics=diagnostics)
    payload = result.as_dict()
    if payload['status']=='complete':
        payload['outer_bootstrap_sensitivity'] = outer_bootstrap(manifest,result)
    for name,value in (('protocol.json',manifest.as_dict()),('analysis.json',payload)):
        path = run/name
        if path.exists():
            if read_json(path)!=value:
                raise ValueError('immutable analysis/protocol artifact differs')
        else:
            _atomic_json(path,value)
    return AnalysisResult(payload)
