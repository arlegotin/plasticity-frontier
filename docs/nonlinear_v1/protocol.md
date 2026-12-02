# Nonlinear V1 protocol and admission

**Closeout, 2 December 2026.** The protocol remains the original test of the
nonlinear comparison. One [frozen design](closeout-evidence.json)
was issued after the old disk ceiling was removed. Its campaign was interrupted
at 18 of 419 preparations. See [the results and evidence boundaries](results.md).
The interfaces below document the research machinery. The supported lightweight
workflow is in the [reproduction guide](reproduce.md).

Original writing: Artem Legotin / Plasticity Frontier, CC BY4.0. The standalone
scientific contract is the [2026-11-03 nonlinear specification](../superpowers/specs/2026-11-03-nonlinear-iteration-v1-design.md).
Its comparator definitions specify what each method learns, sees, and adapts.

Confirmation requires d8, width32, support16, five neural support updates,320
neural task coordinates, all eleven methods, ten primary contrasts and an actual
pilot-planned J>=24/T. Source queries are noisy; target query truth is evaluator
only. The primary endpoint is noiseless query MSE. Preparation-level
`0.98*R_b-R_F` intervals use two-sided Bonferroni Student critical values with
dfJ-1 and C10. Precision status and statistical verdict remain separate.

`freeze` takes a concrete gate-evidence JSON alongside the design:

```sh
.venv-nonlinear/bin/python -m prepared_learning.nonlinear freeze --design ACTUAL_DESIGN_JSON --evidence ACTUAL_GATE_EVIDENCE_JSON --output protocol/nonlinear_v1/confirmation.json
```

Both uppercase paths are placeholders for real emitted artifacts. Evidence JSON
contains `source_root`, an immutable full `source_commit`, and `artifacts` with
relative-path/SHA256/byte-count/kind references for `cpu_tests`,
`historical_checks`, `mechanism`, `calibration`, `selection`, `pilot`,
`environment`, and `diagnostics`. Hand-written success flags are not sufficient:
the controller verifies artifact hashes, executed CPU-test identities, source
content, complete paired HPO finalists, chronological adequacy, ridge endpoints,
raw pilot moments and the reconstructed precision design. The diagnostic gate
records source-only UNPREPARED_F rate selection on the four HPO cohorts.

The scientific manifest covers source, checks, scripts, test contracts,
configurations, both relevant dependency locks and the normative RNG/specification
files. Local AST imports and parent package initializers are added to the closure.
Every scientific member must match a committed blob and the clean index/worktree;
new untracked scientific files are rejected. Generated logs, results and reports
are outside the scientific manifest. A later narrative/protocol commit may change
HEAD while the recorded scientific source commit and bytes stay fixed.

The protocol payload includes resolved training/prediction configurations, data
roles, inference, resource/numerical/resume policy, diagnostic selection and replay
scope. SHA256 excludes only its own protocol-hash field. Atomic link publication
refuses overwrites, including competing writers. Only then is a fresh128-bit
system-random protected root recorded. New campaigns use new identity/path/root;
the original campaign remains. Fixture manifests cannot issue capabilities.

Frozen same-build replay tolerances are prediction/loss rtol1e-9 and atol1e-11.
Scientific initializer tensor hashes and selected updates are compared explicitly;
timing-bearing checkpoint manifest hashes need not match. A different numerical
build cannot silently acquire a same-build replay claim. Replay attempts and
paid interruptions remain separate from additional independent preparations.

Protected capabilities bind the exact configuration, root and preparation/task
bounds. They check immutable protocol bytes and scientific filesystem signatures;
a changed signature triggers full source/Git revalidation. This avoids spawning
hundreds of Git commands for every score while detecting changed scientific files.
No frozen configuration or protected capability is a tuner input.

The current mandatory numerical policy is deterministic CPU float64, no implicit
ridge jitter or gradient clipping, and no precision downgrade on failure. Resource
limits or interruptions preserve resumable equivalent work. Missing/nonfinite
required outcomes prevent complete-case primary inference; no fallback predictor
is invented. B7/B9's predeclared source-selected zero endpoint is categorical, with
no active penalty or feature checkpoint and all paid preparation retained.

Development failure replay found an avoidable overflow in the original functional
outer Adam: squaring a very large gradient before beta2 weighting, and dividing
the second moment by its bias correction before taking its square root, can
overflow despite a finite standard Adam update. The repaired implementation uses
Torch's stable lerp/addcmul moment operations and square root before bias-correction
division. Betas, epsilon, decay, precision and optimizer semantics are unchanged;
no gradient is clipped. Independent Torch Adam comparison and two regression
tests cover both failure modes. The first completed HPO selection is retained
with an implementation-invalid amendment and cannot enter confirmation. Matching
acceptance/calibration and the full tuning schedule must be regenerated under
the corrected committed scientific identity before a pilot or frozen root.

Fresh-training replay is distinct from checkpoint re-evaluation and arithmetic
verification. Its declared subset is the first two preparations, all methods,
first16 tasks. Timing is remeasured; cross-backend bitwise equality is not promised.

Before HPO, independent review found and fixture tests reproduced failure/resume
and storage-accounting defects. Repairs preserve failed primary outcomes, cache
each completed pilot source asset immediately, publish method terminals
idempotently, and retain paid invocation/task costs across interruptions. A
missing optional diagnostic asset is recorded as unavailable, never replaced by
a successful primary prediction. Crash-boundary publication I/O that was not
measured is explicitly identified as a lower-bound cost qualification.

Resource admission charges the same retained study scope as execution, plus
predetermined subset replay, diagnostics, archive/index and report reserves.
Source-only diagnostic timing and existing-file compression measurements inform
the projection; they do not change methods or use pilot advantage signs.
Compression and a10% raw-storage allowance are engineering forecasts, not disk
guarantees. Freeze rechecks growth since planning before issuing protected keys;
exceeding the envelope requires replanning. The independent archive reader allows
an all-member inventory up to256MiB, with the ordinary16MiB record limit retained.

Primary arithmetic first checks every scheduled method/task and preparation
terminal, paired observation hashes, constant per-preparation initializer and
checkpoint identities, and frozen loss units. Failed outcomes remain explicit;
they prohibit a complete-case mean or superiority verdict. Arithmetic fixtures
are always labelled `EXPLORATORY_ONLY`, even when their artificial intervals are
positive. Statistical signs, integrity/adequacy, achieved precision and scaling
are reported separately. A positive primary result alone does not pass scaling.

The analysis streams bounded record blocks into compact numeric/hash arrays.
Its raw-row provenance digest is SHA256 of a canonical JSON list of each row's
SHA256, ordered by preparation, task and lexical method ID. The independent
verifier reconstructs that digest and preparation-level statistics using its own
Python `statistics` aggregation and pinned SciPy Student quantile. It imports
neither Torch nor the production analysis/training implementation. Its arithmetic
comparison allowance is the larger of32 ulps of the largest risk mean and
5e-12 times the absolute expected field; statistical sign labels must agree
exactly. It verifies frozen gate references, not a new training/adequacy rerun.

Paired outer bootstrap sensitivity uses2000 draws by default, the diagnostic
phase and distinct `analysis/paired-outer-bootstrap-v1/protocol_hash` stream under
the recorded root. The same resampled preparation IDs apply to every comparator;
percentile Bonferroni tails remain sensitivity evidence and cannot replace the
primary Student intervals.
