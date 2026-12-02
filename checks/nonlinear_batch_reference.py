# SPDX-License-Identifier: AGPL-3.0-only
"""Serial/execution-batch comparison using production code, not an algebra proof."""
import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import uuid

import numpy as np


def run_reference(config, output):
    import torch
    from prepared_learning.nonlinear.baselines import get_method
    from prepared_learning.nonlinear.config import Phase, TRAINED_IDS
    from prepared_learning.nonlinear.data import RngKey, episode_ids, source_bank
    from prepared_learning.nonlinear.meta import outer_gradients, train_preparation, validate, _restore_arrays
    from prepared_learning.nonlinear.runtime import configure_runtime, discover_runtime, resolve_envelope
    from prepared_learning.nonlinear.store import EvidenceStore, _atomic_json
    from prepared_learning.nonlinear.tuning import _draft_scientific_hash, _store_identity, default_method

    if config.logical_meta_batch != 16:
        raise ValueError('batch reference requires logical batch16')
    output = Path(output).resolve()
    root = output/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8])
    root.mkdir(parents=True, exist_ok=False)
    base = replace(config, phase=Phase.FIXTURE, max_outer_updates=20)
    key = RngKey('mechanism2026110302', Phase.MECHANISM).child('execution-reference', 'logical16')
    bank = source_bank(base, key)
    runtime = discover_runtime(storage_path=root)
    envelope = resolve_envelope(runtime, {})
    configure_runtime(envelope)
    scientific = _draft_scientific_hash()
    result = {'schema_version': 1, 'status': 'running', 'role': 'execution_batch_reference', 'confirmatory': False, 'scientific_hash': scientific, 'source_config': base.as_dict(), 'source_key': key.as_dict(), 'source_hash': bank.source_hash, 'unique_source_labels': bank.unique_labels, 'methods': {}, 'source_training_outer_updates': 360, 'source_training_episode_presentations': 5760, 'gradient_probe_episode_presentations': 288, 'new_independent_preparations': 0, 'rtol': 1e-9, 'atol': 1e-11, 'claim_scope': 'execution equivalence and measured cost only; independent NumPy mathematical checks are separate'}
    start = time.perf_counter()
    ids = episode_ids(key, 0, 16, base.train_tasks)
    episodes = tuple(bank.train[i] for i in ids)
    for name in TRAINED_IDS:
        method = default_method(name, base)
        procedure = get_method(name)
        meta = procedure.initialize(method, key)
        left = outer_gradients(procedure, meta, episodes, method, 1)
        right = outer_gradients(procedure, meta, episodes, method, 16)
        gradient_error = 0.
        for field in left:
            torch.testing.assert_close(right[field], left[field], rtol=1e-9, atol=1e-11)
            gradient_error = max(gradient_error, float((right[field]-left[field]).abs().max()))
        fits = {}
        for micro in (1, 16):
            study = replace(base, execution_microbatch=micro)
            identity = _store_identity(study, Phase.MECHANISM, scientific)
            store = EvidenceStore.create(root/name/str(micro), identity)
            trained = train_preparation(method, bank, key, 20, store, replace(envelope, execution_microbatch=micro))
            if trained.status != 'completed' or trained.updates_completed != 20:
                raise ValueError('incomplete batch-reference source fit: '+name)
            checkpoint = store.load_checkpoint(trained.latest)
            learned, _ = _restore_arrays(checkpoint)
            validation = validate(learned, method, bank.validation)
            updates = [row for row in store.iter_rows() if row['kind'] == 'training_update']
            fits[micro] = (trained, checkpoint, validation, updates)
        serial, batched = fits[1], fits[16]
        if serial[1].metadata['optimizer_step'] != 20 or batched[1].metadata['optimizer_step'] != 20:
            raise ValueError('batch execution changed number of optimizer updates')
        if set(serial[1].arrays) != set(batched[1].arrays):
            raise ValueError('batch execution changed model/optimizer fields')
        tensor_error = 0.
        for field, expected in serial[1].arrays.items():
            actual = batched[1].arrays[field]
            np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-11)
            tensor_error = max(tensor_error, float(np.max(np.abs(actual-expected))))
        for a, b in zip(serial[3], batched[3]):
            if (a['update'], a['episode_ids'], a['source_hash']) != (b['update'], b['episode_ids'], b['source_hash']):
                raise ValueError('batch execution changed logical schedule or observations')
            np.testing.assert_allclose(a['objective_half_mse'], b['objective_half_mse'], rtol=1e-9, atol=1e-11)
        if len(serial[3]) != 20 or len(batched[3]) != 20:
            raise ValueError('batch reference lost/duplicated logical updates')
        np.testing.assert_allclose(serial[2]['task_mse'], batched[2]['task_mse'], rtol=1e-9, atol=1e-11)
        risk_difference = abs(serial[2]['mean_noisy_query_mse']-batched[2]['mean_noisy_query_mse'])
        result['methods'][name] = {'status': 'passed', 'initial_gradient_max_absolute_error': gradient_error, 'model_and_optimizer_max_absolute_error': tensor_error, 'noisy_source_validation_mse_absolute_difference': risk_difference, 'schedule_equal': True, 'optimizer_steps_equal': True, 'serial_preparation_seconds': serial[0].costs['end_to_end_wall_ns']/1e9, 'batched_preparation_seconds': batched[0].costs['end_to_end_wall_ns']/1e9, 'serial_latest': asdict(serial[0].latest), 'batched_latest': asdict(batched[0].latest)}
    if _draft_scientific_hash() != scientific:
        raise ValueError('scientific bytes changed during batch-reference execution')
    result.update(status='passed', wall_seconds=time.perf_counter()-start, artifact_path=str(root/'batch-reference.json'), serial_family_seconds=sum(row['serial_preparation_seconds'] for row in result['methods'].values()), batched_family_seconds=sum(row['batched_preparation_seconds'] for row in result['methods'].values()), environment=runtime)
    _atomic_json(root/'batch-reference.json', result)
    return result


def main():
    from prepared_learning.nonlinear.config import load_config
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = run_reference(load_config(args.config), args.output)
    print(json.dumps({key: result[key] for key in ('status', 'artifact_path', 'scientific_hash', 'wall_seconds', 'serial_family_seconds', 'batched_family_seconds')}, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
