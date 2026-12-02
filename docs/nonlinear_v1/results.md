# Nonlinear V1 closeout

**Finished scope, 2 December 2026.** A validated research prototype, an exact
first-step construction, and an exploratory baseline comparison. F learned the
synthetic tasks, but five-step Meta-SGD and learned RBF ridge had lower mean
noiseless query error in all three completed pilots. The original protected
claim remains unresolved. [Run the supported checks](reproduce.md).

## The comparison

The prespecified claim required **more than 2% lower population mean noiseless
query MSE for F against each of ten controls**. It called for simultaneous
preparation-level intervals on `0.98 R_baseline − R_F`, with independent
preparations as the units. The acceptance rule is preserved in the
[scientific contract](../superpowers/specs/2026-11-03-nonlinear-iteration-v1-design.md)
and the [frozen design summary](closeout-evidence.json).

Each column below covers a distinct, complete exploratory pilot of 24
preparations and 128 tasks per preparation. Methods within a preparation
shared the source data and target-like tasks. Preparations draw fresh task
environments and source and evaluation cohorts. Each task is an eight-dimensional
sinusoid along a random direction, with 16 noisy support labels and 256 independent
query inputs scored against the latent function. The nine meta-trained methods
each had 1,024 training and 256 validation tasks (118,784 unique noisy source
labels shared within a preparation) and a 2,000-update budget. Rates or penalties
were tuned with source validation. Random SGD used a globally source-selected
rate and skipped meta-training. Ridge methods fit support data by solving a
regularized system. Their solve counts and costs differ from five SGD steps.

Entries are mean MSE ± one standard error across the 24 preparation means. Lower
is better. These standard errors describe exploratory variability and are neither
paired contrast intervals nor a test of the 2% claim. The columns use the same
design and selected method configurations with distinct pilot keys and recorded
source revisions. They are reported separately without pooling.

| Method | Archived pilot | Actual-storage pilot | Indexed pilot |
| --- | ---: | ---: | ---: |
| F, nonlinear floor | **0.5044 ± 0.0068** | **0.5181 ± 0.0076** | **0.5146 ± 0.0059** |
| B0, zero | 0.9960 ± 0.0111 | 1.0083 ± 0.0097 | 1.0056 ± 0.0116 |
| B1, zero-head meta | 0.5107 ± 0.0067 | 0.5247 ± 0.0071 | 0.5223 ± 0.0058 |
| B2, antisymmetric meta | 0.4800 ± 0.0068 | 0.4917 ± 0.0069 | 0.4910 ± 0.0056 |
| B3, linear-floor meta | 0.5067 ± 0.0068 | 0.5205 ± 0.0074 | 0.5163 ± 0.0059 |
| B4, MAML | 0.5056 ± 0.0068 | 0.5184 ± 0.0076 | 0.5150 ± 0.0061 |
| B5, five-step Meta-SGD | 0.4486 ± 0.0070 | 0.4576 ± 0.0073 | 0.4502 ± 0.0057 |
| B6, tangent GD meta | 0.5081 ± 0.0067 | 0.5223 ± 0.0075 | 0.5185 ± 0.0058 |
| B7, learned-feature ridge | 0.4973 ± 0.0069 | 0.5098 ± 0.0072 | 0.5081 ± 0.0057 |
| B8, random initialization and tuned SGD | 0.6283 ± 0.0096 | 0.6447 ± 0.0097 | 0.6515 ± 0.0094 |
| B9, learned RBF ridge | 0.4214 ± 0.0057 | 0.4301 ± 0.0060 | 0.4291 ± 0.0046 |

The sampled zero risk is close to the generator's population value of 1.
F has lower observed error than random initialization in all three pilots. Its
mean is close to the linear floor, MAML, and learned tangent model. The observed
gaps to Meta-SGD and RBF ridge go in the opposite direction from the original
hypothesis. These pilots do not establish that the nonlinear floor itself
caused the gain over random initialization. The methods have different learned
initializers, and the same-initializer controls lack a complete protected assessment.
The learned RBF kernel imposes its own model of similarity and does not receive
latent teacher parameters. See the [method definitions](protocol.md) and
[machine-readable results and provenance](closeout-evidence.json).

## What is worth preserving

| Claim | Evidence and limit |
| --- | --- |
| A zero-output tanh network can encode a tunable isotropic component in its initial kernel. The finite first step has an exact saturating term. | [Derivation](mathematics.md), [initializer](../../src/prepared_learning/nonlinear/models.py), [simultaneous update](../../src/prepared_learning/nonlinear/adaptation.py) and [independent reference](../../checks/nonlinear_reference.py). The derivation is for the stated initialization, loss and first step. Later kernel behavior and generalization are empirical. |
| The prototype can train and score the full method family. | [Quick start](reproduce.md) and [closeout check record](closeout-evidence.json). Independent Jacobian and outer-gradient fixtures, typed data roles, and the all-method smoke check exercise the supported workflow. |
| F is compact relative to some neural baselines. | F stores 280 learned scalars, MAML 320, Meta-SGD 640 (including update rates), and RBF ridge 64. F still adapts 320 task coordinates. Tangent GD adapts 40 coefficients and feature ridge fits 41. [Parameter accounting](../../reports/nonlinear_v1/blocked-20261104/csv/parameter-and-checkpoint-accounting.csv). |
| The recorded timings show a trade-off with no clear practical advantage for F. | In the archived CPU pilot, mean adaptation plus 256-query prediction was about 0.620 ms for F, 0.595 ms for Meta-SGD, 0.223 ms for tangent GD, and 0.309 ms for RBF ridge. These technical repetitions exclude source preparation, global tuning and shared data acquisition. Local load and measurement scope limit throughput claims. [Timing data](../../reports/nonlinear_v1/blocked-20261104/csv/pilot-method-costs.csv). |
| The archived exploratory results can be checked without repeating training. | [Public loss data](evidence/) for all 101,376 initial pilot outcomes across the three cohorts. The original archive with checkpoints and the locked environment is retained locally. The earlier same-build replay independently trained the first two pilot preparations and matched 2,816 losses and 18 selected models exactly. That replay covers those two preparations. [Replay receipt](../../reports/nonlinear_v1/blocked-20261104/checks/pilot-reproduction.json). |

## Where execution ended

- **Archived pilot (`f352789`).** The old 5 GiB policy blocked confirmation. That
  policy was removed in the later continuation. The original archive still
  verifies and retains both the ineligible and corrected tuning attempts.
- **Actual-storage continuation (`cf9367c`).** The extended pilot reused the
  original 24 preparations with more tasks. It led to a frozen `J=419, T=512`
  design. The run committed 18 complete preparations (101,376 loss rows) and
  left 2,258,432 required rows unrun. Repeated revalidation of earlier records
  caused growing I/O overhead, so execution was interrupted. The closeout
  verified the terminal inventory and did not calculate protected rankings or
  intervals. There is no protected superiority or negative verdict.
- **Indexed continuation (`2180a32`).** Bounded preparation reads removed that
  measured I/O defect. A fresh complete pilot passed the independent audit.
  Planning then failed because it recomputed its RAM ceiling from changing
  machine telemetry and mistook that for a different configuration.
- **Stable runtime (`b90ee03`).** The repair reuses the recorded envelope during
  resume and extension. The matching November CPU suite passed all 276 tests.
  The new HPO attempt stopped at the user's pause with 512,054 updates in fit
  receipts, three retained failed high-rate candidates, and no new selection or
  protected run. This closeout leaves the experiment ended at that boundary.

The main tuning and pilot invocations across these campaigns account for about
12 hours of recorded elapsed execution, before the partial confirmation,
the paused tuning attempt, software verification, or replay. The first tuning
attempt is ineligible because of an avoidable Adam overflow. The later failed
high-rate linear-floor candidates had second moments outside float64 range.
Their failure records remain available alongside the completed selected fits.
The table uses pilots from corrected tuning runs whose selected candidates
completed their scheduled fits.

All three pilot columns use the initial 128-task cohorts. The [public CSVs](evidence/)
contain those per-task losses. Full record stores, checkpoints and the partial
protected outcomes remain on the original machine, with recorded revisions in
[closeout-evidence.json](closeout-evidence.json). No new tuning, confirmation,
or retraining replay was performed for this closeout. Deferred research includes
full protected confirmation, broader learned preconditioners and independent
task families. The evidence supports neither a nonlinear global optimality nor
a novelty or transfer claim.

## Closeout verification

On the current implementation, 52 focused CPU tests passed, including the
data-role boundary and rejection of incomplete primary families. The independent
fixture's relative kernel error was `1.13e-16`, its maximum absolute first-step
error was `8.33e-17`, and the largest reported outer-gradient relative error
across the nine trained methods was `2.34e-8`. All eleven smoke methods completed.
The historical public verifier, exact-theory fixtures, and 605-derivative geometry
check also passed. The full suites were last run in November on the same
scientific sources. The ARM64 Mac passed all 395 original tests then. A separate
Linux attempt reported 11 failures and 120 errors, including 111 NumPy lock
identity errors. This closeout did not rerun or resolve that portability issue.
The exact check scopes are in the [evidence record](closeout-evidence.json).
