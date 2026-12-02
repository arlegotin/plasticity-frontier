"""Explicit arithmetic fixtures; no protected-generation capability is issued."""
from pathlib import Path

from prepared_learning.nonlinear.config import METHOD_IDS, TRAINED_IDS, MethodConfig, Phase, StudyConfig
from prepared_learning.nonlinear.data import content_hash
from prepared_learning.nonlinear.protocol import FrozenManifest
from prepared_learning.nonlinear.store import LossRow, TerminalRecord, _json_record


def arithmetic_fixture(directory, *, goal=.02):
    config = StudyConfig(phase=Phase.CONFIRM, preparations=24, target_tasks=128)
    methods = {name: MethodConfig(name, **({'predictor_mode': 'zero'} if name == 'B0' else {'penalty': .01, 'outer_rate': .0003} if name in ('B7','B9') else {'inner_rate': .01, **({'outer_rate': .0003} if name in TRAINED_IDS else {})})).as_dict() for name in METHOD_IDS}
    scientific = {'schema_version': 1, 'files': {}, 'closure': 'arithmetic fixture only'}
    scientific['content_hash'] = content_hash(scientific)
    payload = {'schema_version':1, 'campaign_role':'fixture', 'study_id':config.study_id, 'study_config':config.as_dict(), 'methods':methods, 'source_commit':'a'*40, 'scientific_manifest':scientific, 'protected_root':'ab'*16, 'h':{name:goal for name in METHOD_IDS if name != 'F'}, 'numerical_policy':{'numerical_risk_resolution_allowance':1e-9}}
    payload['protocol_hash'] = content_hash(payload)
    manifest = FrozenManifest(Path(directory)/'protocol.json', payload)
    rows, terminals = [], []
    for preparation in range(24):
        for task in range(128):
            support = content_hash(['support',preparation,task])
            query = content_hash(['query',preparation,task])
            for name in METHOD_IDS:
                value = (.4+.002*preparation if name=='F' else 1+.004*preparation if name=='B0' else .8+.003*preparation)+.05*(task%2)
                row = LossRow(config.study_id,Phase.CONFIRM.value,preparation,task,name,5,'completed',value,256,support,query,content_hash(['initial',preparation,name]),None,'3'*64,manifest.payload['protocol_hash'],scientific['content_hash'])
                rows.append(_json_record(row))
        terminals.extend(_json_record(TerminalRecord(config.study_id,Phase.CONFIRM.value,preparation,name,'completed')) for name in METHOD_IDS)
    return manifest, rows, terminals
