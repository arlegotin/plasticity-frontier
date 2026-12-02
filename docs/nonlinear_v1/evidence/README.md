# Nonlinear pilot data

This directory contains **101,376 recorded task losses** from the three completed
exploratory pilots, with a standard-library checker. The protected campaign is
outside this data package. Each pilot contains 24 independent preparations, 128
tasks per preparation, and all 11 methods on each task. The outcome is noiseless
query MSE averaged over 256 query inputs for one method on one task. Lower is
better. Preparation and task IDs are local to a pilot.

```sh
python3 docs/nonlinear_v1/evidence/verify_pilot_losses.py
```

The checker verifies the file hashes and complete paired inventory, recomputes
means and standard errors across preparations, and compares them with the
[closeout record](../closeout-evidence.json). It does not retrain the models or
produce protected inference. The CSVs are a four-column projection of the
original exploratory loss rows. The [index](pilot-losses.json) binds their
published bytes to the pilot IDs and recorded source identities. Local closeout
paths identify earlier receipts and checkpoints kept on the original machine.

Columns are `preparation`, `task`, `method`, and `noiseless_query_mse`. Method IDs
are defined and all cohort means and standard errors are shown in
[results.md](../results.md). The gzip files can be read with Python's `gzip` and
`csv` modules. Evidence tables and writing are CC BY 4.0, credited to Artem
Legotin. The checker is AGPL-3.0-only.
