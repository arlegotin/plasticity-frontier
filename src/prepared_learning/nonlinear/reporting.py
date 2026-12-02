"""All-method reports and portable, checksummed research archives."""
from dataclasses import asdict
from datetime import UTC, datetime
import csv
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sysconfig
import tempfile
import time
import uuid
import zipfile

from .config import METHOD_IDS
from .store import ArtifactRef, EvidenceStore, _atomic_json, _hash_file, read_json, safe_member


def independent_verifier():
    candidates = (Path(__file__).resolve().parents[3]/'scripts/verify_nonlinear_results.py',Path(sysconfig.get_path('data'))/'share/plasticity-frontier/scripts/verify_nonlinear_results.py')
    script = next((path for path in candidates if path.is_file()),None)
    if script is None:
        raise ValueError('independent verifier is not installed')
    spec = importlib.util.spec_from_file_location('_nonlinear_report_verifier',script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _verify_run(run):
    parent = run.parent/'bundle.json'
    return independent_verifier().verify_bundle(run.parent if parent.is_file() else run)


def amortization(baseline_preparation,baseline_task,F_preparation,F_task):
    inputs = (baseline_preparation,baseline_task,F_preparation,F_task)
    if any(type(value) not in (int,float) or not math.isfinite(value) or value<0 for value in inputs):
        raise ValueError('finite nonnegative measured seconds required')
    extra,savings = F_preparation-baseline_preparation,baseline_task-F_task
    return {'extra_preparation_seconds':extra,'per_task_savings_seconds':savings,'break_even_tasks':max(0.,extra/savings) if savings>0 else None,'status':'ACCURACY_COST_TRADEOFF' if savings>0 else 'NO_TARGET_TIME_SAVINGS','scope':'time only; accuracy must be assessed separately'}


def _files(root):
    if root.is_symlink():
        raise ValueError('export refuses symlink roots')
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError('export refuses symlink or external member')
        if path.is_file() and path.name!='.lock' and not path.name.startswith('.index-'):
            yield path


def _source_root(run):
    return next((parent for parent in run.parents if (parent/'src/prepared_learning/nonlinear/data.py').is_file()),Path(__file__).resolve().parents[3])


def export_bundle(run:Path,output:Path,*,report_path=None)->ArtifactRef:
    run,output = Path(run).resolve(),Path(output).resolve()
    verification = _verify_run(run)
    protocol = read_json(run/'protocol.json')
    output.mkdir(parents=True,exist_ok=True)
    if output.is_relative_to(run):
        raise ValueError('export output must be outside its input run')
    mapping = {'run/'+str(path.relative_to(run)):path for path in _files(run)}
    if report_path is not None:
        report_path = Path(report_path).resolve()
        for path in _files(report_path):
            if not path.is_relative_to(output):
                mapping['report/'+str(path.relative_to(report_path))] = path
    with tempfile.TemporaryDirectory(prefix='.export-',dir=output) as temporary:
        if protocol['campaign_role']=='confirmation':
            source = _source_root(run)
            for name,expected in protocol['scientific_manifest']['files'].items():
                path = safe_member(source,name)
                if _hash_file(path)!=expected or path.is_symlink():
                    raise ValueError('export scientific source differs from frozen bytes')
                mapping['source/'+name] = path
            for name in ('README.md','REPRODUCE.md','LICENSE','LICENSING.md','NOTICE','THIRD_PARTY_NOTICES.md'):
                path = source/name
                if path.is_file():
                    mapping['source/'+name]=path
            for name in ('runs/nonlinear_v1','locks/nonlinear_v1','protocol/nonlinear_v1','docs/nonlinear_v1','docs/superpowers','licenses'):
                for path in _files(source/name):
                    if not path.is_relative_to(output) and not path.is_relative_to(run):
                        mapping['source/'+str(path.relative_to(source))]=path
            bundle = Path(temporary)/'source.git.bundle'
            result = subprocess.run(['git','bundle','create',str(bundle),'HEAD'],cwd=source,capture_output=True,text=True)
            if result.returncode:
                raise ValueError('cannot retain frozen source commit/history: '+result.stderr)
            mapping['source.git.bundle']=bundle
        for receipt_path in (run/'receipts').glob('replay-summary-*.json'):
            receipt = read_json(receipt_path)
            reference = receipt['result_ref']
            if reference['base']=='external':
                raise ValueError('external replay artifact cannot enter a portable publication; retain replay under the study source/run parent')
            base = _source_root(run) if reference['base']=='source' else run.parent if reference['base']=='run_parent' else None
            if base is None:
                raise ValueError('unknown portable replay base')
            replay_path = safe_member(base,reference['path'])
            if _hash_file(replay_path)!=reference['sha256'] or replay_path.stat().st_size!=reference['bytes']:
                raise ValueError('portable replay artifact missing or changed')
            context = read_json(replay_path.parent/'replay-context.json')
            if context['original_identity_sha256']!=_hash_file(run/'identity.json'):
                raise ValueError('portable replay belongs to another campaign')
            prefix = ('source/' if reference['base']=='source' else '')+str(Path(reference['path']).parent)
            for path in _files(replay_path.parent):
                if not path.is_relative_to(output):
                    mapping[prefix+'/'+str(path.relative_to(replay_path.parent))]=path
        inventory = {'schema_version':1,'role':'confirmation_evidence' if verification['confirmatory'] else 'arithmetic_fixture','run_path':'run','protocol_path':'run/protocol.json','analysis_path':'run/analysis.json','scientific_root':'source','source_commit':protocol['source_commit'],'files':{name:{'sha256':_hash_file(path),'bytes':path.stat().st_size} for name,path in sorted(mapping.items())},'claim_scope':'complete recorded inputs/checkpoints/losses and provenance; replay levels reported separately'}
        archive_path = output/('evidence-'+datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]+'.zip')
        with zipfile.ZipFile(archive_path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as archive:
            for name,path in sorted(mapping.items()):
                archive.write(path,name)
            import json
            archive.writestr('bundle.json',json.dumps(inventory,sort_keys=True,separators=(',',':'),allow_nan=False))
        checked = independent_verifier().verify_bundle(archive_path)
        if checked['analysis']['raw_loss_rows_hash']!=verification['analysis']['raw_loss_rows_hash']:
            raise ValueError('relocated export changed primary raw records')
    return ArtifactRef(str(archive_path.relative_to(output)),_hash_file(archive_path),archive_path.stat().st_size,'research-export')


def _csv(path,columns,rows):
    with path.open('x',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=columns,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def _costs(run):
    result = []
    for directory in sorted((run/'preparations').glob('*')):
        path = directory/'prepared.json'
        if not path.exists():
            continue
        prepared = read_json(path)
        for method,asset in prepared['assets'].items():
            rows = []
            if 'store_path' in asset:
                training = safe_member(run,asset['store_path'])
                rows = [read_json(path) for path in (training/'receipts').glob('training-stage-*.json')]
            result.append({'preparation':int(directory.name),'method':method,'status':asset['status'],'failure_reason':asset.get('failure_reason'),'source_hash':asset['source_hash'],'unique_source_labels':asset['unique_source_labels'],'episode_presentations':asset['episode_presentations'],'selected_update':asset.get('selected_update'),'preparation_seconds':sum(row['costs']['end_to_end_wall_ns'] for row in rows)/1e9,'training_seconds':sum(row['costs']['training_wall_ns'] for row in rows)/1e9,'validation_seconds':sum(row['costs']['validation_wall_ns'] for row in rows)/1e9,'checkpoint_io_seconds':sum(row['costs']['checkpoint_io_wall_ns'] for row in rows)/1e9,'model_meta_bytes':max((row['costs']['model_meta_bytes'] for row in rows),default=0),'optimizer_bytes':max((row['costs']['optimizer_bytes'] for row in rows),default=0),'active_predictor_mode':asset['predictor_config']['predictor_mode'],'checkpoint_sha256':asset['active_checkpoint']['sha256'] if asset.get('active_checkpoint') else None})
    return result


def replay_evidence(run):
    run = Path(run).resolve()
    attempts = []
    for path in sorted((run/'receipts').glob('replay-summary-*.json')):
        row = read_json(path)
        reference = row['result_ref']
        if reference['base']=='source':
            source = safe_member(run.parent,read_json(run.parent/'bundle.json')['scientific_root']) if (run.parent/'bundle.json').exists() else _source_root(run)
            artifact = safe_member(source,reference['path'])
        elif reference['base']=='run_parent':
            artifact = safe_member(run.parent,reference['path'])
        elif reference['base']=='external':
            artifact = Path(reference['path'])
        else:
            raise ValueError('unknown replay reference base')
        if not artifact.is_file() or _hash_file(artifact)!=reference['sha256'] or artifact.stat().st_size!=reference['bytes']:
            raise ValueError('completed replay artifact missing or changed')
        value = read_json(artifact)
        if value!=row['result']:
            raise ValueError('replay summary differs from actual completed artifact')
        attempts.append(value)
    result = {'attempts':attempts}
    for mode,field in (('retrain','training_replay_status'),('checkpoint','checkpoint_replay_status')):
        selected = [row for row in attempts if row['mode']==mode]
        if not selected:
            result[field]='NOT_RUN'
        elif any(row['status']!='matched' for row in selected):
            result[field]='FAILED_OR_BLOCKED_ATTEMPTS_RETAINED'
        else:
            result[field]='FULL_MATCHED' if any(row['scope']=='full' for row in selected) else 'SUBSET_MATCHED'
    return result


def report(run:Path,output:Path)->ArtifactRef:
    started = time.perf_counter_ns()
    run,output = Path(run).resolve(),Path(output).resolve()
    verification = _verify_run(run)
    analysis = read_json(run/'analysis.json')
    protocol = read_json(run/'protocol.json')
    directory = output/(datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8])
    directory.mkdir(parents=True,exist_ok=False)
    risk_rows = [dict(method=name,**analysis['risks'][name],failure_count=analysis['failure_counts'][name],loss_units=analysis['loss_units'],confirmatory=analysis['confirmatory']) for name in METHOD_IDS]
    contrast_rows = [dict(comparator=name,**row) for name,row in analysis['contrasts'].items()]
    _csv(directory/'risks.csv',('method','mean','between_preparation_variance','mean_within_preparation_task_variance','failure_count','loss_units','confirmatory'),risk_rows)
    _csv(directory/'contrasts.csv',('comparator','mean_margin','lower','upper','halfwidth','planned_halfwidth','precision_met','raw_risk_difference','descriptive_relative_reduction','interval_units','status'),contrast_rows)
    costs = _costs(run)
    _csv(directory/'costs.csv',('preparation','method','status','failure_reason','source_hash','unique_source_labels','episode_presentations','selected_update','preparation_seconds','training_seconds','validation_seconds','checkpoint_io_seconds','model_meta_bytes','optimizer_bytes','active_predictor_mode','checkpoint_sha256'),costs)
    prep_rows = []
    if analysis['preparation_risks'] is not None:
        for j in range(analysis['J']):
            for name in METHOD_IDS[1:]:
                baseline,F = analysis['preparation_risks'][name][j],analysis['preparation_risks']['F'][j]
                prep_rows.append({'preparation':j,'comparator':name,'margin':.98*baseline-F,'raw_risk_difference':baseline-F})
    _csv(directory/'preparation_contrasts.csv',('preparation','comparator','margin','raw_risk_difference'),prep_rows)
    diagnostic_count = 0
    k_rows,drift_rows,saturation_rows,control_rows = [],[],[],[]
    store = EvidenceStore.open(run,read_json(run/'identity.json'))
    target_costs = {name:{'seconds':0.,'count':0} for name in METHOD_IDS}
    for row in store.iter_rows():
        if row['kind']=='loss' and 'adaptation' in row['timing'] and 'prediction' in row['timing']:
            target_costs[row['method']]['seconds']+=(row['timing']['adaptation']['wall_ns']+row['timing']['prediction']['wall_ns'])/1e9
            target_costs[row['method']]['count']+=1
        if row['kind']!='diagnostic' or row['status']!='completed':
            continue
        value = read_json(safe_member(run,row['artifact']['path']))
        diagnostic_count+=1
        for step,loss in value['scorer_losses']['full'].items():
            common = {'preparation':row['preparation'],'task':row['task'],'step':int(step)}
            k_rows.append(dict(common,nonlinear_mse=loss,tangent_mse=value['scorer_losses']['frozen_tangent'][step]))
            spectrum = value['full']['kernel_spectrum'][step]
            movement = value['full']['movement'][step]
            drift_rows.append(dict(common,kernel_relative_drift=value['full']['kernel_relative_drift'][step],nonlinear_mse=loss,original_U_movement=movement['original_U_l2'],c=value['c'],eta=value['eta'],initial_weight_norm_squared_E0=value['initial_weight_norm_squared_E0'],kernel_trace=value['full']['kernel_trace'][step],kernel_min_eigenvalue=min(spectrum),kernel_max_eigenvalue=max(spectrum),full_parameter_l2=movement['full_parameter_l2'],feature_gram_relative_change=movement['feature_gram_relative_change']))
            saturation_rows.append(dict(common,fraction_abs_argument_gt3=value['full']['saturation'][step]['fraction_abs_argument_gt3'],argument_median=value['full']['saturation'][step]['argument_quantiles'][2],c=value['c'],eta=value['eta']))
        for name,losses in value['scorer_losses']['controls'].items():
            for step,loss in (losses.items() if isinstance(losses,dict) else (('5',losses),)):
                control_rows.append({'preparation':row['preparation'],'task':row['task'],'control':name,'step':int(step),'noiseless_query_mse':loss,'scope':'same-state/unprepared diagnostic; not a separately trained primary competitor'})
    risk_cost = []
    for row in risk_rows:
        measured = target_costs[row['method']]
        preparation = [value['preparation_seconds'] for value in costs if value['method']==row['method']]
        risk_cost.append({'method':row['method'],'risk':row['mean'],'target_seconds':measured['seconds']/measured['count'] if measured['count'] else None,'preparation_seconds':math.fsum(preparation)/len(preparation) if preparation else None})
    _csv(directory/'risk_cost.csv',('method','risk','target_seconds','preparation_seconds'),risk_cost)
    _csv(directory/'k_risk.csv',('preparation','task','step','nonlinear_mse','tangent_mse'),k_rows)
    _csv(directory/'drift_risk.csv',('preparation','task','step','kernel_relative_drift','nonlinear_mse','original_U_movement','c','eta','initial_weight_norm_squared_E0','kernel_trace','kernel_min_eigenvalue','kernel_max_eigenvalue','full_parameter_l2','feature_gram_relative_change'),drift_rows)
    _csv(directory/'saturation.csv',('preparation','task','step','fraction_abs_argument_gt3','argument_median','c','eta'),saturation_rows)
    _csv(directory/'controls.csv',('preparation','task','control','step','noiseless_query_mse','scope'),control_rows)
    _figures(directory,analysis,prep_rows,risk_cost,k_rows,drift_rows,saturation_rows)
    arms = {name:{'status':'NOT_RUN','inferential':False} for name in ('width8','width64','high_frequency_shift')}
    arms.update({name:{'status':'NOT_SELECTED','inferential':False} for name in ('traditional_sine','isotropic_shift','support8_32','source256_2048','noise05_5','K1_10')})
    arms['real_tasks']={'status':'FOLLOW_ON_GATE','inferential':False}
    payload = {'schema_version':1,'status':analysis['status'],'verdict':analysis['verdict'],'statistical_verdict':analysis['statistical_verdict'],'precision_status':analysis['precision_status'],'confirmatory':analysis['confirmatory'],'protocol_hash':protocol['protocol_hash'],'scientific_source_commit':protocol['source_commit'],'scientific_hash':protocol['scientific_manifest']['content_hash'],'risks':analysis['risks'],'contrasts':analysis['contrasts'],'failures':analysis['failure_counts'],**replay_evidence(run),'arithmetic_verification':verification['status'],'secondary_arms':arms,'diagnostic_status':'RECORDED' if diagnostic_count else 'NOT_RECORDED','diagnostic_count':diagnostic_count,'cost_status':'RECORDED' if costs else 'NOT_RECORDED','claim_scope':'controlled synthetic five-step MLP iteration only; no universal learned-preconditioning/state-of-the-art/LLM claim','authorship':'Artem Legotin / Plasticity Frontier; existing historical authorship retained','writing_license':'CC-BY-4.0','software_license':'AGPL-3.0-only','elapsed_report_wall_ns':time.perf_counter_ns()-started}
    lines = ['# Nonlinear V1 results','', '**'+('Protected controlled synthetic experiment' if analysis['confirmatory'] else 'ARITHMETIC FIXTURE — NO EXPERIMENTAL EVIDENCE')+'**','',f"Verdict: {analysis['verdict']}. Statistical status: {analysis['statistical_verdict']}. Precision: {analysis['precision_status']}.",'','| Method | Noiseless query MSE | Failed task outcomes |','|---|---:|---:|']
    for row in risk_rows:
        lines.append(f"| {row['method']} | {row['mean'] if row['mean'] is not None else 'UNAVAILABLE'} | {row['failure_count']} |")
    lines.extend(['','All ten margin intervals and raw/descriptive risk differences are in contrasts.csv. Intervals have MSE units; they are not percentage intervals. Preparations are the independent units. Failed required outcomes prohibit complete-case inference.','',f"Diagnostics: {payload['diagnostic_status']}. Costs/source acquisition: {payload['cost_status']}. Training replay: {payload['training_replay_status']}. Checkpoint replay: {payload['checkpoint_replay_status']}.",'','Secondary arms remain explicit in report.json; none replaces primary K5. A positive primary result alone does not authorize transformer/LLM claims. Kernel drift alone is not useful feature learning. The old deep-linear norm theorem does not establish a nonlinear optimum.','',f"Scientific source: {protocol['source_commit']}. Protocol: {protocol['protocol_hash']}.",'','Original writing: Artem Legotin / Plasticity Frontier, CC BY4.0. Original software/configurations/tests: AGPL-3.0-only.'])
    (directory/'results.md').write_text('\n'.join(lines)+'\n')
    _atomic_json(directory/'report.json',payload)
    artifact = directory/'report.json'
    return ArtifactRef(str(artifact.relative_to(output)),_hash_file(artifact),artifact.stat().st_size,'research-report')


def _figures(directory,analysis,contrasts,costs,k_rows,drift_rows,saturation_rows):
    os.environ.setdefault('MPLCONFIGDIR',str(directory/'.matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures = {
        'k_risk':(k_rows,'step','nonlinear_mse','Support updates','Noiseless query MSE'),
        'preparation_contrasts':(contrasts,'preparation','margin','Independent preparation','0.98 R_b − R_F (MSE)'),
        'risk_cost':([row for row in costs if row['target_seconds'] is not None and row['risk'] is not None],'target_seconds','risk','Measured adaptation + prediction (seconds/task)','Noiseless query MSE'),
        'drift_risk':(drift_rows,'kernel_relative_drift','nonlinear_mse','Relative initial-kernel drift','Noiseless query MSE'),
        'saturation':(saturation_rows,'step','fraction_abs_argument_gt3','Support updates','Special-row saturation fraction'),
    }
    for name,(rows,x,y,xlabel,ylabel) in figures.items():
        figure,axis = plt.subplots(figsize=(7,4.5))
        if name=='k_risk' and rows:
            steps = sorted({row['step'] for row in rows})
            for key,label in (('nonlinear_mse','F nonlinear'),('tangent_mse','F frozen Jacobian')):
                means = [math.fsum(row[key] for row in rows if row['step']==step)/sum(row['step']==step for row in rows) for step in steps]
                axis.plot(steps,means,marker='o',label=label)
            axis.legend()
        elif name=='preparation_contrasts' and rows:
            for index,method in enumerate(METHOD_IDS[1:]):
                current = [row['margin'] for row in rows if row['comparator']==method]
                axis.scatter([index]*len(current),current,s=9,alpha=.35)
                interval = analysis['contrasts'][method]
                axis.errorbar(index,interval['mean_margin'],yerr=interval['halfwidth'],fmt='k_',capsize=3)
            axis.set_xticks(range(10),METHOD_IDS[1:])
            axis.axhline(0.,color='black',linewidth=.7)
            xlabel='Comparator (points: preparations; bars: primary simultaneous intervals)'
        elif rows:
            axis.scatter([row[x] for row in rows],[row[y] for row in rows],s=9,alpha=.4)
        else:
            axis.text(.5,.5,'NOT_RECORDED',ha='center',va='center',transform=axis.transAxes)
        axis.set(xlabel=xlabel,ylabel=ylabel,title=name.replace('_',' '))
        if not analysis['confirmatory']:
            figure.suptitle('ARITHMETIC FIXTURE — NO EXPERIMENTAL EVIDENCE',fontsize=9)
        figure.tight_layout()
        figure.savefig(directory/(name+'.png'),dpi=180)
        plt.close(figure)
