# SPDX-License-Identifier: AGPL-3.0-only
"""Reconstruct the published exploratory pilot means and preparation SEs."""

import csv
import gzip
import hashlib
import json
import math
import statistics
from pathlib import Path


METHODS = ('F', *(f'B{i}' for i in range(10)))
PREPARATIONS = 24
TASKS = 128
COHORTS = ('archived', 'actual_storage', 'indexed')


def main():
    root = Path(__file__).resolve().parent
    index = json.loads((root / 'pilot-losses.json').read_text())
    closeout = json.loads((root.parent / 'closeout-evidence.json').read_text())
    expected_units = {(j, t, m) for j in range(PREPARATIONS)
                      for t in range(TASKS) for m in METHODS}
    if set(index['pilots']) != set(COHORTS) or index['role'] != 'exploratory_pilot':
        raise ValueError('expected three exploratory pilots')
    for cohort in COHORTS:
        entry = index['pilots'][cohort]
        recorded = closeout['pilots'][cohort]
        if any(entry[key] != recorded[key] for key in ('pilot_hash', 'scientific_hash', 'source_commit')):
            raise ValueError(f'{cohort}: recorded provenance differs')
        path = root / f'{cohort}.csv.gz'
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError(f'{cohort}: gzip checksum differs')
        losses = {}
        with gzip.open(path, 'rt', encoding='utf-8', newline='') as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != ['preparation', 'task', 'method', 'noiseless_query_mse']:
                raise ValueError(f'{cohort}: unexpected loss columns')
            for row in reader:
                key = (int(row['preparation']), int(row['task']), row['method'])
                value = float(row['noiseless_query_mse'])
                if key not in expected_units or key in losses or not math.isfinite(value) or value < 0:
                    raise ValueError(f'{cohort}: invalid or duplicate loss {key}')
                losses[key] = value
        if losses.keys() != expected_units:
            raise ValueError(f'{cohort}: incomplete task or method inventory')
        risks = {}
        for method in METHODS:
            means = [statistics.mean(losses[j, t, method] for t in range(TASKS))
                     for j in range(PREPARATIONS)]
            result = {'mean': statistics.mean(means),
                      'preparation_standard_error': statistics.stdev(means) / math.sqrt(PREPARATIONS)}
            for field, value in result.items():
                if not math.isclose(value, recorded['risk_by_method'][method][field], rel_tol=2e-14):
                    raise ValueError(f'{cohort}: {method} {field} differs from closeout record')
            risks[method] = result['mean']
        print(f'{cohort}: {len(losses):,} losses verified across {PREPARATIONS} preparations. '
              f'F {risks["F"]:.4f}, Meta-SGD {risks["B5"]:.4f}, RBF ridge {risks["B9"]:.4f}.')


if __name__ == '__main__':
    main()
