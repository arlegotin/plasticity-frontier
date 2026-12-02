#!/usr/bin/env python3
"""Independent raw-record arithmetic/hash checker; never imports training code.

Pinned SciPy supplies the Student quantile; primary aggregation uses Python
math/statistics independently of production. NumPy is loaded only to reproduce
the specified PCG64 stream for reported bootstrap sensitivity.
This verifies arithmetic and recorded provenance, not that training was rerun.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import fnmatch
from pathlib import PurePosixPath
import stat
from types import SimpleNamespace
import zipfile
import csv
import io

from scipy.stats import t as student_t


METHODS = ('F','B0','B1','B2','B3','B4','B5','B6','B7','B8','B9')
COMPARATORS = METHODS[1:]


class _ZipMember:
    """Read-only path facade: verify archives without extracting their data."""
    def __init__(self,archive,name=''):
        self.archive = archive
        self.path = PurePosixPath(name)

    @property
    def key(self):
        return '' if str(self.path)=='.' else str(self.path)

    @property
    def name(self):
        return self.path.name

    @property
    def parents(self):
        return tuple(_ZipMember(self.archive,str(parent)) for parent in self.path.parents)

    def __truediv__(self,name):
        return _ZipMember(self.archive,str(self.path/str(name)))

    def resolve(self):
        return self

    def is_relative_to(self,other):
        return self.archive is other.archive and self.path.is_relative_to(other.path)

    def exists(self):
        try:
            self.archive.getinfo(self.key)
            return True
        except KeyError:
            return False

    def is_file(self):
        return self.exists() and not self.archive.getinfo(self.key).is_dir()

    def is_symlink(self):
        return self.exists() and stat.S_ISLNK(self.archive.getinfo(self.key).external_attr>>16)

    def stat(self):
        return SimpleNamespace(st_size=self.archive.getinfo(self.key).file_size)

    def open(self,mode):
        if mode!='rb':
            raise ValueError('archive verification only reads bytes')
        return self.archive.open(self.key,'r')

    def read_text(self):
        return self.archive.read(self.key).decode('utf-8')

    def glob(self,pattern):
        prefix = self.key+'/' if self.key else ''
        for name in sorted(self.archive.namelist()):
            tail = name[len(prefix):] if name.startswith(prefix) else ''
            if tail and '/' not in tail and fnmatch.fnmatchcase(tail,pattern):
                yield _ZipMember(self.archive,name)

    def __str__(self):
        return self.key


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            result.update(block)
    return result.hexdigest()


def _pairs(pairs):
    result = {}
    for key,value in pairs:
        if key in result:
            raise ValueError('duplicate JSON key')
        result[key] = value
    return result


def load(path,*,max_bytes=16*1024**2):
    try:
        if path.stat().st_size>max_bytes:
            raise ValueError('JSON member exceeds bounded record size')
        return json.loads(path.read_text(),object_pairs_hook=_pairs,parse_constant=lambda value:(_ for _ in ()).throw(ValueError('nonfinite JSON: '+value)))
    except OSError as exc:
        raise ValueError('missing/unreadable package member: '+str(path)) from exc


def member(root,name):
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts or not relative.parts:
        raise ValueError('package reference escapes root')
    path = root/relative
    if not path.resolve().is_relative_to(root.resolve()) or any(parent.is_symlink() for parent in (path,*path.parents) if parent.is_relative_to(root)):
        raise ValueError('package symlink escapes or aliases members')
    return path


def checked_file(root,name,expected):
    path = member(root,name)
    if not path.is_file() or file_hash(path)!=(expected if isinstance(expected,str) else expected['sha256']):
        raise ValueError('package member checksum mismatch: '+name)
    if not isinstance(expected,str) and path.stat().st_size!=expected['bytes']:
        raise ValueError('package member byte count mismatch: '+name)
    return path


def _self_hash(value,field):
    if value.get(field)!=digest({name:item for name,item in value.items() if name!=field}):
        raise ValueError('canonical '+field+' mismatch')


def read_store(root):
    identity = load(root/'identity.json')
    if (root/'identity.sha256').read_text()!=file_hash(root/'identity.json'):
        raise ValueError('store identity corruption')
    terminal = load(root/'terminal.json')
    _self_hash(terminal,'sha256')
    journals = {path.name:file_hash(path) for path in (root/'journal').glob('*.json')}
    if terminal['journal']!=journals or terminal['identity_hash']!=file_hash(root/'identity.json'):
        raise ValueError('incomplete/changed terminal journal inventory')
    def records():
        for name in sorted(journals):
            receipt = load(root/'journal'/name)
            if receipt['block']!=digest(receipt['unit_id']) or name!=receipt['block']+'.json':
                raise ValueError('journal unit identity corruption')
            block = member(root,'blocks/'+receipt['block'])
            checked_file(block,'manifest.json',receipt['manifest_sha256'])
            manifest = load(block/'manifest.json')
            for path,expected in manifest['files'].items():
                checked_file(block,path,expected)
            rows = load(block/'records.json')
            if type(rows) is not list or len(rows)!=manifest['count']:
                raise ValueError('raw block count mismatch')
            yield from rows
    return identity,terminal,records()


def reconstruct(protocol,rows,terminals):
    _self_hash(protocol,'protocol_hash')
    config = protocol['study_config']
    J,T = config['preparations'],config['target_tasks']
    if type(J) is not int or J<24 or T not in (128,256,512,1024,2048) or (config['d'],config['width'],config['support_size'],config['steps'],config['target_queries'],config['contrasts'],config['margin'],config['alpha'])!=(8,32,16,5,256,10,.02,.05) or set(protocol['methods'])!=set(METHODS):
        raise ValueError('frozen primary shape/method/inference contract mismatch')
    expected_count = J*T*11
    seen = bytearray(expected_count)
    bad = bytearray(expected_count)
    hashes = [None]*expected_count
    pairs,assets = {},{}
    indices = {method:index for index,method in enumerate(sorted(METHODS))}
    grouped = {method:[[0.]*T for j in range(J)] for method in METHODS}
    count = 0
    config_hash = None
    failures = {method:0 for method in METHODS}
    for row in rows:
        j,task,method = row['preparation'],row['task'],row['method']
        unit = j,task,method
        if type(j) is not int or type(task) is not int or not 0<=j<J or not 0<=task<T or method not in METHODS:
            raise ValueError('duplicate/unscheduled raw unit')
        position = (j*T+task)*11+indices[method]
        if seen[position]:
            raise ValueError('duplicate raw method/task unit')
        seen[position] = 1
        if (row['kind'],row['schema_version'],row['study_id'],row['phase'],row['step'],row['query_count'],row['loss_units'],row['protocol_hash'],row['scientific_hash'])!=('loss',1,config['study_id'],'confirmation',5,256,'noiseless_query_mse',protocol['protocol_hash'],protocol['scientific_manifest']['content_hash']):
            raise ValueError('raw row frozen identity mismatch')
        config_hash = config_hash or row['config_hash']
        if row['config_hash']!=config_hash:
            raise ValueError('mixed raw configuration identities')
        for name in ('support_hash','query_hash','initializer_hash','config_hash','scientific_hash','protocol_hash'):
            value = row[name]
            if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):
                raise ValueError('invalid raw checksum field')
        pair = row['support_hash'],row['query_hash']
        if pairs.setdefault((j,task),pair)!=pair:
            raise ValueError('unpaired query/support hashes, including ZERO')
        asset = row['initializer_hash'],row['checkpoint_hash']
        if assets.setdefault((j,method),asset)!=asset:
            raise ValueError('task initializer/checkpoint carryover or change')
        value = row['loss_mse']
        if row['status']=='completed':
            if type(value) not in (float,int) or not math.isfinite(value) or value<0 or row.get('failure_reason') is not None:
                raise ValueError('nonfinite/invalid successful raw loss')
        elif row['status'] in ('failed','invalid') and value is None and row.get('failure_reason'):
            failures[method]+=1
            bad[position]=1
        else:
            raise ValueError('invalid failure record; fallback/NaN forbidden')
        grouped[method][j][task] = value if row['status']=='completed' else 0.
        hashes[position] = bytes.fromhex(digest(row))
        count += 1
    if count!=expected_count or len(terminals)!=J*11:
        raise ValueError('incomplete family: no complete-case primary analysis')
    terminal_units = set()
    for row in terminals:
        unit = row['preparation'],row['method']
        if unit in terminal_units or unit[0] not in range(J) or unit[1] not in METHODS or (row['kind'],row['study_id'],row['phase'])!=('terminal',config['study_id'],'confirmation'):
            raise ValueError('invalid preparation terminal inventory')
        terminal_units.add(unit)
        failed = any(bad[(unit[0]*T+task)*11+indices[unit[1]]] for task in range(T))
        if (row['status']=='completed')==failed or (row['status']!='completed' and not row.get('failure_reason')):
            raise ValueError('terminal disagrees with failed scientific outcomes')
    raw_hash = hashlib.sha256(b'[')
    for position,value in enumerate(hashes):
        if position:
            raw_hash.update(b',')
        raw_hash.update(b'"'+value.hex().encode()+b'"')
    raw_hash.update(b']')
    base = {'J':J,'T':T,'df':J-1,'C':10,'alpha':.05,'margin_fraction':.02,'config_hash':config_hash,'inference_unit':'independent_preparation','loss_units':'noiseless_query_mse','failure_counts':failures,'record_count':count,'raw_loss_rows_hash':raw_hash.hexdigest(),'raw_loss_rows_hash_scheme':'SHA256(canonical JSON list of row SHA256 hashes ordered by preparation/task/lexical method)','terminal_rows_hash':digest(sorted(terminals,key=lambda row:(row['preparation'],row['method'])))}
    if any(failures.values()):
        return dict(base,status='incomplete',statistical_verdict='REFUSED_INCOMPLETE',precision_status='UNAVAILABLE',risks={name:{'mean':None} for name in METHODS},contrasts={name:{'lower':None,'upper':None} for name in COMPARATORS},preparation_risks=None)
    preparation = {method:[statistics.fmean(values) for values in grouped[method]] for method in METHODS}
    risks = {}
    for method in METHODS:
        between = statistics.variance(preparation[method])
        within = statistics.fmean(statistics.variance(values) for values in grouped[method])
        risks[method] = {'mean':statistics.fmean(preparation[method]),'between_preparation_variance':between,'mean_within_preparation_task_variance':within,'between_component_before_truncation':between-within/T,'between_component':max(0.,between-within/T)}
    critical = float(student_t.ppf(1-.05/(2*10),J-1))
    h = protocol['h']
    if set(h)!=set(COMPARATORS) or any(type(goal) not in (int,float) or not math.isfinite(goal) or goal<=0 for goal in h.values()):
        raise ValueError('invalid frozen precision goal family')
    contrasts = {}
    for method in COMPARATORS:
        D = [.98*b-f for b,f in zip(preparation[method],preparation['F'])]
        variance = statistics.variance(D)
        se = math.sqrt(variance/J)
        center = statistics.fmean(D)
        half = critical*se
        baseline = risks[method]['mean']
        contrasts[method] = {'mean_margin':center,'lower':center-half,'upper':center+half,'halfwidth':half,'standard_error':se,'paired_preparation_variance':variance,'mean_within_preparation_margin_variance':statistics.fmean(statistics.variance(.98*b-f for b,f in zip(grouped[method][j],grouped['F'][j])) for j in range(J)),'raw_risk_difference':baseline-risks['F']['mean'],'descriptive_relative_reduction':None if baseline==0 else 1-risks['F']['mean']/baseline,'interval_units':'noiseless_query_mse','planned_halfwidth':h[method],'precision_met':half<=h[method]}
    statistical = 'ALL_MARGIN_LOWER_BOUNDS_POSITIVE' if all(row['lower']>0 for row in contrasts.values()) else 'PRIMARY_MINIMUM_ADVANTAGE_RULED_OUT' if any(row['upper']<0 for row in contrasts.values()) else 'INCONCLUSIVE'
    return dict(base,status='complete',critical_value=critical,risks=risks,contrasts=contrasts,preparation_risks=preparation,statistical_verdict=statistical,precision_status='PRECISION_TARGET_MET' if all(row['precision_met'] for row in contrasts.values()) else 'PRECISION_TARGET_UNMET')


def _compare(expected,reported,scale,path='analysis'):
    if isinstance(expected,dict):
        if not isinstance(reported,dict) or not set(expected)<=set(reported):
            raise ValueError('reported arithmetic fields missing: '+path)
        for name,value in expected.items():
            _compare(value,reported[name],scale,path+'.'+name)
    elif isinstance(expected,list):
        if not isinstance(reported,list) or len(expected)!=len(reported):
            raise ValueError('reported arithmetic length differs: '+path)
        for index,value in enumerate(expected):
            _compare(value,reported[index],scale,path+'.'+str(index))
    elif type(expected) is float:
        # Explicit roundoff scale, not a broad absolute tolerance: cancellation
        # in differences is allowed at a few ulps of the underlying risk scale.
        bound = max(32*math.ulp(scale),5e-12*abs(expected))
        if type(reported) not in (int,float) or not math.isfinite(reported) or abs(expected-reported)>bound:
            raise ValueError('reported arithmetic differs: '+path)
    elif expected!=reported:
        raise ValueError('reported arithmetic differs: '+path)


def diagnostic_integrity(protocol,diagnostics,run,F_rows):
    if protocol['campaign_role']!='confirmation':
        return True
    seen = set()
    integrity = True
    for row in diagnostics:
        unit = row['preparation'],row['task']
        if unit in seen or unit[0] not in range(protocol['study_config']['preparations']) or unit[1] not in range(32) or (row['method'],row['study_id'],row['phase'])!=('F',protocol['study_id'],'confirmation'):
            raise ValueError('mandatory diagnostic inventory invalid')
        seen.add(unit)
        if row['status']=='failed' and row.get('failure_reason') and row.get('artifact') is None:
            integrity=False
            continue
        if row['status']!='completed':
            raise ValueError('diagnostic status invalid')
        reference = row['artifact']
        path = checked_file(run,reference['path'],reference)
        value = load(path)
        F = F_rows[unit]
        if (value['preparation'],value['task'],value['protocol_hash'],value['scientific_hash'],value['support_hash'],value['query_hash'])!=(unit[0],unit[1],protocol['protocol_hash'],protocol['scientific_manifest']['content_hash'],F['support_hash'],F['query_hash']) or set(value['full']['predictions'])!={'0','1','2','5','10'}:
            raise ValueError('trajectory artifact differs from frozen primary unit')
        if F['status']!='completed' or not math.isclose(value['scorer_losses']['full']['5'],F['loss_mse'],rel_tol=1e-9,abs_tol=1e-11):
            raise ValueError('trajectory changed primary5-step score')
    if seen!={(j,task) for j in range(protocol['study_config']['preparations']) for task in range(32)}:
        raise ValueError('mandatory first32 diagnostics incomplete')
    return integrity


def bootstrap_sensitivity(protocol,analysis,reported):
    import numpy as np
    draws = reported['draws']
    if type(draws) is not int or not 1<=draws<=2000 or (protocol['campaign_role']=='confirmation' and draws!=2000):
        raise ValueError('reported bootstrap draw count differs from fixed procedure')
    key = {'mapping_version':1,'generator':protocol['study_config']['generator_version'],'root':['text',protocol['protected_root']],'phase':'diagnostics','replicate':0,'task':0,'stream':[['text','analysis'],['text','paired-outer-bootstrap-v1'],['text',protocol['protocol_hash']]]}
    if key!=reported['key']:
        raise ValueError('reported bootstrap RNG domain changed')
    entropy = np.frombuffer(bytes.fromhex(digest(key)),dtype='<u4').tolist()
    generator = np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))
    indices = generator.integers(0,analysis['J'],size=(draws,analysis['J']))
    intervals = {}
    def quantile(values,p):
        position = (len(values)-1)*p
        lower = math.floor(position)
        upper = math.ceil(position)
        return values[lower]+(values[upper]-values[lower])*(position-lower)
    for method in COMPARATORS:
        D = [.98*b-f for b,f in zip(analysis['preparation_risks'][method],analysis['preparation_risks']['F'])]
        samples = sorted(statistics.fmean(D[int(index)] for index in selected) for selected in indices)
        intervals[method]={'lower':quantile(samples,.05/(2*10)),'upper':quantile(samples,1-.05/(2*10))}
    return {'role':'sensitivity_only','resampling_unit':'independent_preparation','paired_methods':True,'draws':draws,'key':key,'interval_units':'noiseless_query_mse','intervals':intervals}


def audit_primary_csvs(root,analysis,scale):
    def table(name,key,expected,required):
        path = root/'report'/name
        if not path.is_file():
            return
        with path.open('rb') as binary:
            reader = csv.DictReader(io.TextIOWrapper(binary,encoding='utf-8',newline=''))
            columns = reader.fieldnames or []
            if len(columns)!=len(set(columns)) or not set(required)<=set(columns):
                raise ValueError('reported CSV columns missing/duplicated: '+name)
            seen = set()
            for row in reader:
                unit = row[key]
                if unit not in expected or unit in seen:
                    raise ValueError('reported CSV units missing/duplicated: '+name)
                seen.add(unit)
                for field,value in expected[unit].items():
                    if field not in columns:
                        continue
                    text = row[field]
                    if value is None:
                        actual = None if text=='' else text
                    elif type(value) is bool:
                        actual = {'True':True,'False':False}.get(text,text)
                    elif type(value) in (int,float):
                        actual = float(text)
                    else:
                        actual = text
                    _compare(value,actual,scale,'reported CSV '+name+'.'+unit+'.'+field)
            if seen!=set(expected):
                raise ValueError('reported CSV omitted required units: '+name)
    risks = {method:dict(value,failure_count=analysis['failure_counts'][method],loss_units='noiseless_query_mse',confirmatory=analysis['confirmatory']) for method,value in analysis['risks'].items()}
    table('risks.csv','method',risks,('method','mean','failure_count','loss_units'))
    table('contrasts.csv','comparator',analysis['contrasts'],('comparator','mean_margin','lower','upper','halfwidth','interval_units'))
    table('risk_cost.csv','method',{method:{'risk':value['mean']} for method,value in analysis['risks'].items()},('method','risk'))


def _verify_root(root,source_root=None):
    inventory_path = root/'bundle.json'
    checked = 0
    if inventory_path.exists():
        # The all-member inventory is structurally larger than individual
        # records: J24/T2048 alone contributes196608 target-block members.
        # Keep a distinct finite bound; ordinary scientific blocks stay16MiB.
        inventory = load(inventory_path,max_bytes=256*1024**2)
        if inventory.get('schema_version')!=1:
            raise ValueError('unsupported export schema')
        for name,expected in inventory['files'].items():
            checked_file(root,name,expected)
            checked+=1
        run = member(root,inventory['run_path'])
        protocol = load(member(root,inventory['protocol_path']))
        reported = load(member(root,inventory['analysis_path']))
    else:
        inventory = None
        run = root
        protocol = load(run/'protocol.json')
        reported = load(run/'analysis.json')
    _self_hash(protocol,'protocol_hash')
    scientific = protocol['scientific_manifest']
    _self_hash(scientific,'content_hash')
    if protocol['campaign_role']=='confirmation':
        if inventory is None and source_root is None:
            raise ValueError('confirmation verification requires complete portable export with scientific files/gates')
        source = member(root,inventory['scientific_root']) if inventory is not None else source_root
        required = {'scripts/verify_nonlinear_results.py','pyproject.toml','requirements.lock.txt'}|{'src/prepared_learning/nonlinear/'+name+'.py' for name in ('config','data','models','adaptation','meta','baselines','diagnostics','store','protocol','analysis','reporting','cli','runtime','tuning','planning','execution','replay')}
        if not required<=set(scientific['files']) or not any(name.startswith('locks/nonlinear_v1/') for name in scientific['files']):
            raise ValueError('scientific manifest omits required executable/lock files')
        for name,expected in scientific['files'].items():
            checked_file(source,name,expected)
        for reference in protocol['gate_evidence'].values():
            checked_file(source,reference['path'],reference)
        if set(protocol['gate_evidence'])!={'cpu_tests','historical_checks','mechanism','calibration','selection','pilot','environment','diagnostics'}:
            raise ValueError('missing frozen evidence gates')
    elif protocol['campaign_role']!='fixture':
        raise ValueError('unrecognized scientific role')
    identity,terminal,records = read_store(run)
    if identity['protocol_hash']!=protocol['protocol_hash'] or identity['scientific_hash']!=scientific['content_hash'] or identity['study_config']!=protocol['study_config']:
        raise ValueError('raw campaign/protocol identity mismatch')
    terminals,diagnostics,F_rows = [],[],{}
    def losses():
        for row in records:
            if row['kind']=='loss':
                if row['method']=='F' and row['task']<32:
                    F_rows[(row['preparation'],row['task'])] = row
                yield row
            elif row['kind']=='terminal':
                terminals.append(row)
            elif row['kind']=='diagnostic':
                diagnostics.append(row)
    result = reconstruct(protocol,losses(),terminals)
    confirmatory = protocol['campaign_role']=='confirmation'
    integrity = diagnostic_integrity(protocol,diagnostics,run,F_rows)
    statistical = result['statistical_verdict']
    verdict = 'EXPLORATORY_ONLY' if not confirmatory else 'DESIGN_INVALID' if not integrity else 'SUPPORTED_IN_SCOPE' if statistical=='ALL_MARGIN_LOWER_BOUNDS_POSITIVE' else 'NUMERICAL_UNRESOLVED' if statistical=='REFUSED_INCOMPLETE' else statistical
    result.update(confirmatory=confirmatory,integrity_gate=integrity,baseline_adequacy_gate=confirmatory,verdict=verdict,primary_precision_gate=verdict=='SUPPORTED_IN_SCOPE' and result['precision_status']=='PRECISION_TARGET_MET',scaling_gate=False)
    if 'outer_bootstrap_sensitivity' in reported:
        if result['status']!='complete':
            raise ValueError('bootstrap cannot supply inference for an incomplete family')
        result['outer_bootstrap_sensitivity']=bootstrap_sensitivity(protocol,result,reported['outer_bootstrap_sensitivity'])
    if result['config_hash']!=identity['config_hash']:
        raise ValueError('raw resolved configuration differs from store')
    scale = max((row['mean'] or 0. for row in result['risks'].values()),default=0.)
    _compare(result,reported,scale)
    if inventory is not None:
        audit_primary_csvs(root,result,scale)
    if result['status']=='complete' and terminal['status']!='completed':
        raise ValueError('campaign terminal contradicts finite complete family')
    return {'status':'verified','claim_scope':'recorded hashes, frozen gate references and independently reconstructed arithmetic; no meta-training rerun or fresh HPO adequacy assessment','portable_package':inventory is not None,'training_rerun':False,'gate_reassessment':False,'confirmatory':confirmatory,'files_checked':checked,'arithmetic_roundoff_rule':'max(32 ulps of largest risk mean,5e-12*absolute expected field); no tolerance changes scientific signs','analysis':result}


def verify_bundle(root:Path):
    root = Path(root).resolve()
    if root.is_dir():
        source = next((parent for parent in root.parents if (parent/'src/prepared_learning/nonlinear/data.py').is_file()),None)
        return _verify_root(root,source)
    try:
        with zipfile.ZipFile(root) as archive:
            names = archive.namelist()
            if len(names)!=len(set(names)):
                raise ValueError('duplicate archive members')
            for entry in archive.infolist():
                name = PurePosixPath(entry.filename)
                if name.is_absolute() or '..' in name.parts or '\\' in entry.filename or stat.S_ISLNK(entry.external_attr>>16):
                    raise ValueError('archive path/symlink escapes package')
            return _verify_root(_ZipMember(archive))
    except (zipfile.BadZipFile,KeyError) as exc:
        raise ValueError('invalid or missing archive member') from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    args = parser.parse_args(argv)
    try:
        result = verify_bundle(args.run)
        print(json.dumps(result,sort_keys=True,allow_nan=False))
        return 0 if result['analysis']['status']=='complete' else 2
    except (ValueError,TypeError,KeyError,OSError,ArithmeticError) as exc:
        print(json.dumps({'status':'error','code':'INVALID_OR_INCOMPLETE_EVIDENCE','message':str(exc)},sort_keys=True,allow_nan=False))
        return 2


if __name__=='__main__':
    raise SystemExit(main())
