# Plasticity Frontier Nonlinear Iteration V1 — specification

Date: 3 November 2026. Author/owner: Artem Legotin, Plasticity Frontier.
Original writing is CC BY 4.0; software, tests, executable configurations and
embedded executable examples are AGPL-3.0-only, under `LICENSING.md`. Preserve
existing historical authorship, including the supplied note's attribution.

Status: **planning specification; no nonlinear implementation, fitted model,
pilot, frozen confirmation or nonlinear experimental evidence exists from this
planning task.** This document fully absorbs the supplied continuation. Its
scientific requirements are normative; the companion implementation plan travels
with it. Neither requires the originating conversation. Later results must say
what actually ran, including verified negative, inconclusive or blocked outcomes.

Companion: [implementation plan](../plans/2026-11-03-nonlinear-iteration-v1.md).
Repository: <https://github.com/arlegotin/plasticity-frontier>.

## 0. Design decision, current repository and authority

The requested outcome of this turn is a specification and plan. Execution of the
mission below is a subsequent implementation task. Proposed interfaces in this
document do not already exist. Do not treat writing the implementation or listing
commands as a completed scientific iteration.

Approaches considered:

1. Extend the old linear protocol/generator/CLI in place. Rejected: its population,
   information access, schemas, runtime identity and evidence refer to a different
   experiment, and changing them risks historical evidence.
2. A separate `prepared_learning.nonlinear` package, new study schema and evidence
   namespace, retaining compatible low-level hash/immutable-record conventions.
   **Chosen design**, following the user's prescribed layout. This provides a
   controlled nonlinear continuation without rewriting the linear campaign.
3. An exploratory notebook or transformer branch. Rejected: neither satisfies the
   specified population, baselines, protected inference and reproducible evidence.

Planning inspection on 3 November 2026 found a clean `main` checkout at
`e99eeed121474ce5d0ea38fb8f68053835a40722`, also `origin/main`. There is no history
or material change since the supplied inspected revision. `git diff` also shows
no differences in `src/`, `checks/`, or `tests/` against executed source
`0b493b194c23456845812bea905f76ebbdd01b13`. No applicable `AGENTS.md` was found
in this checkout or its inspected ancestors. Preserve any changes present when
implementation begins; repeat inventory then. The planning edits are new docs.

Inspected materials: `README.md`, `REPRODUCE.md`, the scope/theorem and experimental
sections of `docs/blueprint.md`, `docs/results/` publication/provenance/verdict,
`pyproject.toml`, `LICENSING.md`, both package entry points, the interfaces and
relevant bodies of `geometry.py`, `metrics.py`, `records.py`, `tasks.py`,
`analysis.py`, `runner.py`, `protocol.py`, `selection.py`, `baselines.py`, independent
checks and relevant geometry/baseline/metrics/tasks/analysis/runner/selection/
environment/source-reproduction tests. Full implementation preflight rereads the
entire relevant files and records its own baseline; this is not a claim of a
fresh full-suite replay in the planning turn.

Important integration facts:

- `pyproject.toml` requires Python >=3.12, base NumPy/SciPy/Matplotlib, and explicitly
  packages only `prepared_learning` and `checks`; add the nonlinear subpackage
  explicitly and a Torch optional extra without making Torch a base import.
- `records.content_hash` hashes sorted compact JSON with `allow_nan=False`;
  `ImmutableArrays` prevents mutable array aliasing; `TaskKey` has independent
  root/phase/replicate/task/stream fields. Reuse concepts and compatible helpers,
  not historical nonlinear-inapplicable records or validators.
- `tasks.py` draws Gaussian linear teachers and a root-level orientation; the new
  population needs an orientation **per preparation** and its own generator.
- `analysis.paired_interval(..., alpha, procedure, seed)` can inform a Student
  implementation only with explicit preparation units and `alpha=.05/C`.
  Old selector gates, coefficient risks and Holm rules are not this study's rules.
- `runner.RunStore` has atomic block/journal/checksum patterns but hard-bound
  historical record schemas. Build a separate store; never bypass validators.
- `protocol.checkout_identity` hashes only top-level Python modules, and
  `runtime_identity` enforces the historical lock. Neither is sufficient for a
  new nested package or separate nonlinear runtime. Include transitive shared
  modules, analysis, generator, verifier, configuration and lock explicitly.
- Historical cross-moment priors and `mean(y²)-1` noise estimates are not new APIs.
- Existing `.venv` was read-only inspected: macOS 26.7.1 ARM64, Python 3.14.6,
  NumPy 2.5.4, SciPy 1.18.1, no Torch. It is not a resolved nonlinear environment.

Actually executed during planning: `git status --short --branch`,
`git rev-parse HEAD`, recent history/worktree/diff inspections, read/search
commands, environment-version inspection, and
`python3 scripts/verify_public_results.py`. The verifier exited 0, reporting
31 paired preparations, 2,048 shared tasks, 14 methods and six equality controls;
it also states the full historical raw store is not included. Theory, geometry,
full unittest suite, new-method tests and experiments were **not** rerun here.
Do not transfer a documentation check into a scientific evidence ledger.

## 1. Mission, historical contract and protected history

Implement, test, execute, analyze, independently check and document **one** research
iteration. Deliver actual experimental evidence or a precisely documented blocking
outcome. Test whether the original zero-output isotropic-floor construction is
useful in a genuinely nonlinear multi-step few-shot learner, using the small tanh
MLP F below. Primary comparison: **five support updates**, the exact population in
§4, width 32. No transformer, language model, LoRA experiment or external dataset
or weights belongs in this iteration.

Historical facts to retain, without promoting their scope:

- Inspected main: `e99eeed121474ce5d0ea38fb8f68053835a40722`.
- Published experiment source: `0b493b194c23456845812bea905f76ebbdd01b13`.
- Their `src/`, `checks/`, `tests/` are identical.
- The historical **constrained selector comparison**, across 31 independent
  source preparations, has analytic conditional coefficient risks
  `.7547938095665752` and `.7061053274739573`; paired difference
  `.048688482092617925`; approximate 95% Student interval
  `[.04246018337889255,.0549167808063433]`.
- The separate 2,048-task fixed-preparation panel favors empirical Bayes on error.
  All six direct operators reproduce their network losses.
- The old exact norm/count theorem concerns scalar-output **deep linear** networks,
  every matrix entry trainable, fixed Euclidean coordinates and specified SGD.
  Its optimality conclusion does not apply to the new tanh learner.

Before editing implementation, inspect current HEAD/status/local instructions,
history since the inspected revision, all paths named in §0, checks and relevant
tests. Report material changes. Use an isolated local branch/worktree when needed;
preserve uncommitted user work. Preserve historical sources, protocols, results,
raw records, PDF/ZIP, lock, licenses and attribution. No old validator may be
loosened and no old evidence edited to admit this study. A portability fix needs
a separate reviewed change and runtime identity, never rewritten historical data.
Record actual licenses/notices of new dependencies.

Historical investigation commands:

```sh
python3 scripts/verify_public_results.py
.venv/bin/python -m prepared_learning check-theory --config configs/exploration/exact_cases.json
.venv/bin/python -m prepared_learning check-geometry --suite adversarial
.venv/bin/python -m unittest discover -v
```

The investigation reported Linux x86_64/Python 3.12.14/NumPy 2.3.5/SciPy
1.17.0/Matplotlib 3.10.8, with Torch absent. Public verifier, exact fixtures,
adversarial geometry (605 derivatives, max relative error `2.24e-14`) and 49 focused
tests passed. The full 395-test run reported 11 failures and 120 errors: 111 explicit
NumPy lock-identity exceptions, other worker failures, exact-float fixture
mismatches and an exact-rank resource assertion; not all causes were resolved.
**This is not a clean full-suite reproduction.** Historical protected runtime was
ARM64 macOS/Python 3.14.6 with different locked dependencies. The release's recorded
395-pass same-machine result does not erase the supplied Linux qualifications.
Integration tests expect `.venv/bin/python` and a `runs/` directory. If unavailable,
create/install as `REPRODUCE.md` permits. Run the same regressions before/after,
retain all failures and environment causes, and require no new historical
regression plus all relevant portable core and mandatory new tests passing.
Unavailable original runtime/artifacts means full historical replay is blocked.

## 2. Success criteria and estimand

Report separately (a) implementation correctness, (b) exact mechanism validation,
(c) useful nonlinear adaptation, (d) comparative statistical superiority,
(e) practical costs and scope. Smoke success, drift or beating random initialization
does not prove the primary hypothesis.

Primary hypothesis: F reduces **population mean noiseless query MSE by more than
2%** relative to **each** of nine substantive comparators and the fixed zero
predictor. There are eleven methods, nine meta-trained methods including F,
ten primary contrasts (`C=10`). The 2% margin is a design convention, unrelated
to a universal bound or an extrapolation of the old 6.45% descriptive reduction.

For preparation `j` and comparator `b`:

```text
L_jtm = mean_query (prediction_jtm - g_jt(x))²
Rhat_jm = mean_t L_jtm
D_jb = 0.98 Rhat_jb - Rhat_jF
```

Positive simultaneous lower confidence bounds for **all** comparators, plus
integrity and baseline-adequacy gates, support the hypothesis. Select neither a
favorable comparator, dataset, step nor endpoint after protected outcomes.
A verified negative or inconclusive experiment completes an iteration.

## 3. Model, initialization and exact mathematics

Primary `d=8`, `m=32`, augmented input `q=(x,1)`, `p=9`, no output bias,
normalization, dropout, residual or unspecified width normalization:

```text
f_(V,a)(x) = sum_(i=1..m) a_i tanh(V_i q)
V: [32,9], a: [32], P=320 independent inner scalars.
F meta-parameters: U:[31,9], gamma:scalar, c=softplus(gamma)>0.
V0=[U; zeros([1,9])], a0=[zeros([31]); c].
U_ab iid N(0,1/9); c=1 via inverse softplus.
```

`N(mean,variance)` always specifies variance: standard deviations are `sqrt(1/9)`
and `sqrt(1/32)` in APIs expecting a standard deviation. These engineering initial
values are not observations. Only U/gamma source-learn the F initializer, but
**all 320 constructed entries** receive independent inner gradients, including
zeros. Never freeze/mask them after updates or tie task states. The special head
is positive only at initialization, then an ordinary scalar. F uses no reference
network/cancellation copy.

Width 32 deliberately avoids an automatic support-rank advantage: with 16 support
examples Z's initial feature Gram can be full support rank. Width 8 is a secondary
boundary: Z rank <=8 versus F rank <=7+9=16. Width cannot rescue primary width 32.

For `Q_S:[n,9]`, `y:[n]`, `n=16`, support objective and simultaneous old-state SGD:

```text
L_S = sum_i (f(x_i)-y_i)²/(2n)
gV,ga = gradients at (V_k,a_k)
V_(k+1)=V_k-eta*gV ; a_(k+1)=a_k-eta*ga
```

F uses the same positive eta for every parameter and all five steps: no inner
momentum, weight decay, clipping, Adam, projection or query information.
Comparator exceptions are only their explicit definitions in §5.

At exact F initialization, with `phi(x)=tanh(Uq)` and `z=Q_S^T y/n`:

```text
f0(x)=0 for all x
K0(x,x')=phi(x)^T phi(x') + c² q^T q'
f1(x)=eta*phi(x)^T Phi_S^T y/n + c*tanh(eta*c*q^T z)
tangent_f1(x)=eta*phi(x)^T Phi_S^T y/n + eta*c²*q^T z
t=q^T z
f1-tangent_f1=c*[tanh(eta*c*t)-eta*c*t]
leading remainder= -eta³*c⁴*t³/3
|remainder| <= |eta|³*|c|⁴*|t|³/3 globally.
```

Step two onward can change original features and special head. No fixed-kernel
dynamics or global nonlinear norm optimum is asserted. Independently check the
general smooth-model identity:

```text
delta_theta=-eta*J_S^T(f_S-y)/n
delta_f_Q=-eta*J_Q*J_S^T(f_S-y)/n + Taylor remainder.
```

Finite prediction generally differs from tangent prediction. Initial squared
weight norm `E0=||V0||_F²+||a0||²` is a diagnostic, **never energy**, with no
favorable hard cap. Report c, E0, eta, kernel trace/spectrum; changing feature
scale or c changes effective rates. Primary resources: architecture/count,
finite source labels, examples/steps, episode exposure, actual time/memory/storage.

## 4. Exact population, data roles and randomness

Each independent preparation draws its own environment with an environment RNG:
8x8 iid N(0,1) matrix, QR, column signs making `diag(R)>=0` (zero uses +1), then
`Sigma_j=O_j diag(4^(-r/7),r=0,...,7) O_j^T`. Independently for every task:

```text
v ~ N(0,Sigma_j); u=v/||v||
A ~ Uniform[.5,1.5]
omega ~ Uniform[.75,1.5]
phase ~ Uniform[-pi,pi]
x ~ N(0,I_8)
g(x)=sqrt(24/13)*A*sin(omega*u^T*x+phase)
y=g(x)+epsilon ; epsilon ~ N(0,.2²).
```

A numerically zero v is an explicit generator failure, never a replacement
direction (probability zero in exact arithmetic). This is a newly specified
synthetic population, not a standard benchmark or favorable evidence. There is
no added linear component; teacher is not the learner's tanh network. Uniform
phase and `E[A²]=13/12` give population mean zero and signal variance exactly 1.
Scorer-only diagnostic: the infinite-information best affine fit explains
`E_omega[(1+omega²)exp(-omega²)] ≈ .63138`; residual ≈ `.36862` is non-affine.
This diagnostic is neither an admissible fitted method nor a Bayes bound.

Per preparation, acquire exactly:

| Role | Tasks | Noisy support/task | Query/task | Query truth/access |
| --- | ---: | ---: | ---: | --- |
| Source train | 1024 | 16 | 64 | Noisy labels for outer training |
| Source validation | 256 | 16 | 128 | Noisy labels for selection |
| Protected target | frozen T | 16 | 256 | Latent g only in scorer |

Unique source labels = `1024*(16+64)+256*(16+128)=118784` per preparation.
Repeated episodes acquire no new labels. Nominal `T=512` is an engineering start,
not the final design; §7 chooses T before confirmation. Source cohorts and episode
order are shared across methods within a preparation. Each replicate includes its
own environment, source, validation, training randomness and target cohort;
tasks nest within preparations, so inference averages over new preparations and
environments.

Methods receive the published law and authorized observed examples, never O,
Sigma, teacher u/A/omega/phase, target query labels/losses, or target normalization
statistics. Source outer and validation query targets are **always noisy**.
Prediction receives query inputs but uses no query-dependent adaptation,
normalization, hyperparameter selection or transductive fitting.

Use distinct immutable typed `SourceEpisode`, `TargetSupport`, `QueryInputs` and
evaluator-truth interfaces. Training accepts no hidden fields; reject nested
truth/query-label sentinels, not just visibly named top-level fields. Protected
generation/scoring needs a valid frozen-manifest capability; smoke/tune/pilot
cannot request protected keys and use explicitly exploratory target-like roles.

Version stateless RNG domains for root, phase, replicate, task, stream, environment,
train/validation/target support/query/noise, initializer, minibatch, pilot, HPO,
bootstrap and shifts. Reuse TaskKey/SeedSequence ideas, never the old task law,
Python randomized hash, ambiguous string concatenation or mutable RNG counter.
Record mapping/version, NumPy and Torch RNG implementation, data hashes, keys and
generator version. Episode schedule: sample 16 train task IDs uniformly **with
replacement** from fixed 1024 bank for each outer update with stateless
update/slot keys. Duplicate occurrences use fresh independent states but identical
observations. All methods share the schedule; logical batch stays 16 regardless of
execution microbatching.

Development roots, encoded by documented stable cryptographic hash + SeedSequence:

```text
HPO2026110301
mechanism2026110302
variance-pilot2026110303
diagnostics2026110304
```

At freeze generate a fresh system-random 128-bit protected root, record it and
verify root/key disjointness. All protected data then regenerate deterministically.
New study identities use new roots. Seeds alone are not evidence of independence;
domains and protocol define the intended design.

## 5. Complete primary method family and diagnostic controls

IDs below are new-study IDs, unrelated to historical IDs. All neural primary
methods have width 32 and the stated tanh architecture except B3's explicit
single linear branch. Use common authorized data and paired target inputs/support.
A larger meta-state or solve is recorded, never prohibited to manufacture parity.
Nine trained methods: F, B1, B2, B3, B4, B5, B6, B7, B9. B0/B8 are not meta-trained.

| ID/name | Source-learned state/count | Task-adapted state/count |
| --- | --- | --- |
| F | U:[31,9], gamma; 280 | V,a; 320 |
| B0 ZERO | none | none; 0 |
| B1 Z_META | U:[32,9]; 288 | V,a; 320 |
| B2 ASI_META | U:[16,9],h:[16]; 160 | V,a; 320 |
| B3 LINEAR_FLOOR_META | U:[31,9],gamma; 280 | V:[31,9],a:[31],w:[9],b; 320 |
| B4 MAML | V0,a0; 320 | V,a; 320 |
| B5 META_SGD5 | V0,a0,alpha:[320]; 640 | V,a; 320 |
| B6 TANGENT_GD_META | U:[31,9],gamma; 280 | coefficient w:[40]; 40 |
| B7 FEATURE_RIDGE_META | U:[32,9],gamma; 289 | coefficient w:[41]; 41 |
| B8 RANDOM_OPT | no learned state; one stored initializer | V,a; 320 |
| B9 RBF_RIDGE_META | H:[8,8]; 64 | support dual coefficients; n=16 |

Counts exclude fixed selected scalar hyperparameters and optimizer moments, which
must also be counted and stored. B7/B9 zero mode has no active fitted/adapted state.

**B0 ZERO.** Always predict zero; record `mean g(x)²` on the **same** queries.
Exact population risk 1 checks the generator, but primary paired contrasts use
sampled B0 losses, never a substituted analytic mean.

**B1 Z_META.** `V0=U:[32,9]`, `a0=0:[32]`. All 320 coordinates adapt through
its own five SGD steps; independently meta-train. F with c=0 is not this baseline:
it would waste a permanently dead unit.

**B2 ASI_META.** Learn 16 rows U and 16 heads h; initialize `[U;U]`, `[h;-h]`.
Initialize incoming entries N(0,1/9), h N(0,1/32), no `1/sqrt(2)` multiplier.
All 320 inner entries are independent, pairs untied after construction. Meta-train
initializer variables through its own algorithm. This parameter-matched ASI-style
control has fewer initializer degrees of freedom than unrestricted MAML and is
not a verbatim paper reproduction.

**B3 LINEAR_FLOOR_META.**
`f=sum_(i<32) a_i*tanh(V_i q)+b*w^T q`; init `a=0`, `w=0`, `b=c>0`, prepared
31 feature rows. Independent simultaneous SGD on all `279+31+9+1=320` coordinates,
five steps. Same initializer count, E0 and K0 as F with matched assets. Independently
train/tune for primary comparison. Also transplant the **same F initializer** as
a causal activation-swap diagnostic. First-step floor is exactly `eta*c²*q^T z`.

**B4 MAML.** Learn unrestricted V0/a0, possibly nonzero initial output; 320 inner
scalars, exact higher-order differentiation through five SGD steps. Start V entries
N(0,1/9), a N(0,1/32); tune its own rates. Its initializer includes F as a possible
value. F advantage would be inductive bias/optimization, not greater function
capacity.

**B5 META_SGD5.** Unrestricted V0/a0 plus a learned **signed** alpha:[320].
Initialize V/a by B4's distributions with its own recorded seed; alpha starts at
the candidate positive rate. Five steps `theta <- theta-alpha*grad L`, same alpha
each step; do not clamp, force PSD or replace with scalar SGD. Exact outer
differentiation, 320 extra stored meta-rates. Call it five-step Meta-SGD-style,
not reproduction of the original one-step experiment.

**B6 TANGENT_GD_META.** Independently learn U:[31,9], c>0 for
`psi=[tanh(Uq),c*q]` dimension 40. Task `w0=0:[40]`, five coefficient SGD steps
on half MSE, its own tuned eta; differentiate through this algorithm. It exactly
realizes the fixed initial kernel family. Do not replace it with frozen features
optimized for F. Report cheaper adaptation and 40 coefficients.

**B7 FEATURE_RIDGE_META.** Independently learn U:[32,9], c>0 for
`psi=[tanh(Uq),c*q]` dimension 41. For objective
`||Psi*w-y||²/(2n)+(lambda/2)||w||²`, use
`w=Psi^T solve(Psi Psi^T+n*lambda I,y)`, lambda>0. Differentiate through the
solve and tune lambda on noisy source validation. Its extra nonlinear feature,
stored state and task state are deliberate stronger challenges. No hidden noise
or task-covariance oracle. Same-F-initializer ridge with source-only selected
lambda is an additional diagnostic, never its replacement. Include independently
checked zero-regularization SVD/pseudoinverse and zero-predictor limits as
validation endpoints, not unstable differentiable shortcuts.

**B8 RANDOM_OPT.** Unprepared V N(0,1/9), a N(0,1/32). Draw **one** initializer
per preparation, reset identically for every task, never carry adapted weights.
All rate/optimizer candidates share that initializer within a preparation. Select
SGD vs Adam and rate globally on initial HPO preparation IDs 0,1,2,3, then freeze
before pilot; no per-confirmation-preparation reselection. Both use five full-batch
support steps; Adam betas (.9,.999), eps 1e-8, zero decay, fresh task state. Also
record random zero-head diagnostics reusing its V. No source meta-training: beating
B8 alone is neither novelty nor superiority to source-trained methods.

**B9 RBF_RIDGE_META.** `k_H(x,x')=exp(-.5*||H^T(x-x')||²)`, H:[8,8], start
`I/sqrt(8)`. Source-learn H through noisy predictive query loss and
`K_QS solve(K_SS+n*lambda I,y)`, positive source-validation-tuned lambda.
Amplitude fixed 1; no test-dependent centering/covariance/scale. This is
kernel-ridge/GP mean under its assumed kernel, not the true sinusoid Bayesian
posterior; H is not trained by EB marginal likelihood.

B7/B9 checkpoint selection includes the fixed ZERO endpoint (`lambda=infinity`
only as mathematics). Store `predictor_mode="zero"` and null/inactive penalty or
rate, **never numeric Infinity in JSON**; no trained checkpoint belongs to that
endpoint. Preserve all paid preparation costs. Ties prefer zero, then earliest
checkpoint and configuration ID. Duplicate zero contrasts remain in C (valid,
conservative Bonferroni). Zero selection does not trigger grid expansion; adequacy
still examines the actual fitted trajectories.

All positive-penalty systems use Cholesky/linear solves with residual checks,
never explicit inverses. Diagnose failure, never silently add jitter. If needed
on development data, a bounded quantified shared jitter rule must be explicit and
frozen. At zero penalty use independently checked SVD with recorded rank rule.

Full WarpGrad, Meta-Curvature, GAP, hypernetworks and non-diagonal learned
preconditioners are novelty threats, not tested algorithms claimed inferior.
No universal state-of-the-art claim or class-wide learned-preconditioning win.

## 6. Preparation, numerical policy, calibration and tuning

Outer objective: average **noisy source-query half MSE** after support adaptation
or solve. Default meta-batch 16, outer Adam (.9,.999), eps 1e-8, no decay or
clipping. Log gradient norms, updates, nonfinite events and any development
amendment introducing clipping. Never insert clipping into a protected algorithm
after divergence.

Functional neural reference algorithm, one independent state per occurrence:

```python
query_losses = []
for episode in source_batch:
    V, a = construct_initializer(meta_parameters)
    # Every constructed coordinate is differentiable, including fixed init zeros.
    for k in range(5):
        loss = ((predict(V, a, Xs) - ys)**2).sum() / (2 * len(ys))
        gV, ga = autograd.grad(loss, (V, a), create_graph=True)
        V, a = V - eta * gV, a - eta * ga
    query_losses.append(((predict(V, a, Xq) - yq)**2).mean() / 2)
outer_loss = mean(query_losses)
# Differentiate to initializer parameters, then exactly one outer Adam update.
```

Do not detach inner initialization during training, use `.data`, mutate a leaf in
place, silently use first-order MAML, or treat Z's zero head as a missing inner
variable. Functional construction must preserve U/gamma outer gradients while
allowing inner gradients in every coordinate. Verify **outer** gradients by
independent finite differences. Evaluation uses fresh detached task coordinates,
inner gradients enabled with `create_graph=False`; no `no_grad` around adaptation.
Detach predictions/records and release task graphs; test memory growth.

Serial task loops are the reference. Batched independent inner states require
**sum** of per-task support losses before inner differentiation (averaging adds
an erroneous `1/meta_batch` factor). Outer losses average. Test states, predictions
and meta-gradients against serial. Microbatches accumulate the correctly normalized
outer gradients for the **same 16 occurrences**, then one Adam update. Changing
logical batch, episode keys or update count is a scientific amendment, not a
memory workaround.

Primary correctness and default science: deterministic **CPU float64**. Discover
accelerators; do not assume MPS float64. Optional acceleration requires reference
comparisons of predictions, inner/outer gradients, selected validation results
and risk differences. Float32 is a distinct recorded configuration; numerical
discrepancy budget must be below one tenth of target statistical half-width.
Mixed precision is outside primary contract. Dtype/tolerance-dependent winners
cannot pass scaling. Never downgrade precision to turn a failing test into a pass.

Engineering default: maximum 2000 updates, validation at 0 and every 250, select
lowest validation-query MSE, ties earliest update then configuration ID. Retain
training and chronological validation trajectories, chosen checkpoints and every
failed candidate. No adequacy claim follows from this default alone.

Before large HPO, run full-dimension calibration:

1. On separate exploratory source data, **20 primary-shape outer updates for each
   of nine trained methods**, measuring complete forward/backward times and peak
   memory. Check finite/nondegenerate expected gradients and support-loss descent
   for a sufficiently small step at a nonstationary fixture.
2. Continue all nine on that same cohort to 250 updates, outer `3e-4`, inner/penalty
   `.01` (B5 initial alpha `.01`), using the specified noisy validation objective.
3. If no fitted method beats noisy-validation ZERO by at least 1%, continue all
   uniformly to 2000. If still none, record `CALIBRATION_NO_LEARNING`, independently
   verify implementations and run the existing nine source-only rate/penalty
   choices in a bounded 250-update bracket before deciding to launch HPO.
4. Failed defaults do not prove unlearnability. `BENCHMARK_UNINFORMATIVE` requires
   broader documented source-only checks or an independent reason; otherwise
   `EXPLORATORY_FEASIBILITY_UNRESOLVED`. Zero reference loss is a degenerate fixture
   needing diagnosis. Do not demand every method win or discard valid losers.

The 1%/250 defaults are engineering heuristics, not significance tests. Forecast
HPO, pilot and confirmation with measured costs and uncertainty before long stages.

HPO, finalized **before a fresh variance pilot**:

| Methods | Outer Adam grid | Second axis |
| --- | --- | --- |
| F, B1–B6 | 1e-4, 3e-4, 1e-3 | SGD eta 1e-3, 1e-2, 1e-1; B5 initializes alpha |
| B7, B9 | same | positive lambda 1e-3, 1e-2, 1e-1 |
| B8 | no outer training | SGD and Adam rates 1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1,3e-1,1 |

Keep primary initial feature scale and c=1 fixed; scale sensitivities are secondary,
not extra hidden F opportunities. Disclose B8's 18 cheap configurations vs nine
trained ones.

Each trained method: nine configs on two independent exploratory preparations to
500; continue top three to 2000; train top two on two **fresh** preparations to
2000. Rank finalists by mean validation risk over their **four** full-length fits.
Initial schedule costs 26000 updates/method. Common exploratory environments/data
pair methods when applicable. Only candidates with **all scheduled fits complete
and finite** are eligible: never average a favorable subset. Retain source hashes,
episode exposures, wall time, memory, failures, repairs and every attempt.
Finalists use exactly the same comparison cohorts. B8's 18 choices use initial
HPO cohorts 0,1,2,3 with common per-preparation initialization keys; freeze one
global procedure before pilot.

Before locking HPO:

- Artificial selected rate/penalty edge: expand one decade outward; compare the
  two incumbent finalists plus new boundary candidates on two **fresh paired**
  exploratory preparations at the same common maximum length. Rank only that
  shared block, not four old incumbent fits vs two challengers. At most three
  rounds; unresolved boundary => `TUNING_UNRESOLVED`. Retain complete candidate
  union, grids and exposure asymmetries. Zero categorical mode is not a boundary.
- Independently check ridge lambda=0 SVD endpoints. If zero penalty improves the
  selected validation score by >1%, mark `BASELINE_INADEQUATE` until a numerically
  valid independently trained/tuned zero-penalty method is added by prefreeze
  amendment, or withhold the competitive claim. Tiny positive lambda does not
  establish the exact endpoint; never chase toward zero indefinitely.
- For **any** selected trained method including F at common max N in
  `{2000,4000,8000}`, compare chronological mean validation losses at
  `(N-250,N)` with `(.75*N-250,.75*N)` over common comparison preparations.
  Trigger if `(early-late)/early > .01`. Do not use cumulative best losses;
  zero/nonfinite denominator requires diagnosis, not epsilon/silent pass.
  Extend common max 2000→4000→8000 for retained finalists of **all nine** trained
  methods, retain earlier best checkpoints, rerank using identical cohorts,
  previous winner and at least one challenger. Lock only afterward. Unresolved at
  8000 => preconfirmation amendment or `BASELINE_INADEQUATE`, no fully competitive
  claim. This engineering check is not a convergence proof.
- Final common budget/checkpoint rule applies to every confirmation preparation.
  Equal episode exposure is not equal time/FLOPs; report both.
- A simpler source-trained/preconditioned development method materially beating
  the whole family must be retained and added before freeze, not discarded.
  Amendment changes C and requires a fresh variance pilot.

Prefitting operational resolutions of otherwise ambiguous schedule details:

- A grid edge means the numerical minimum/maximum on a **tuned axis**, not a
  failed neighboring fit. If both axes touch edges, extend each implicated axis
  by one decade, evaluate every new Cartesian grid point plus the two previous
  finalists on the same fresh paired block. Existing points outside those two
  finalists remain in the ledger, not the current comparison. B5's rate axis is
  initial alpha, not the sign of a learned coordinate. For B8 extend the selected
  optimizer's rate edge and retain its current best and the other optimizer's
  best on the same fresh two-preparation comparison block only if an extension
  is needed; preserve common initializer keys. Record changed cheap-HPO exposure.
  Any expansion resets finalist ranking to its new paired block; do not pool
  previous unequal fits. At most three expansion rounds per method.
- Initial trained finalist comparison is the specified four HPO cohorts. An
  expansion uses its specified two fresh cohorts. If a common budget extension
  triggers, create one new shared two-preparation comparison block for retained
  finalists of all nine trained methods, train to the new common N, and rank only
  that block. Include each previous winner and at least one challenger, retain
  all earlier fits/checkpoints/costs. Repeat adequacy on this current common block.
  These extra fits are included in the forecast, not hidden in the 26000 default.
- Zero-penalty screening reevaluates the **selected positive-penalty initializer/
  H checkpoint from each fit in its current comparison block**, with lambda=0
  SVD and the same validation tasks; compare paired mean MSE against those same
  selected fitted predictions. This is an adequacy diagnostic, not an independently
  trained zero-penalty competitor. A >1% improvement triggers the stated hold and
  prefreeze independently trained/tuned amendment or withheld competitive claim.
  If categorical zero wins selection, compare the SVD diagnostic against its
  selected ZERO score as well; still inspect the best fitted trajectories.

These resolutions are declared in planning before data access. They must be
copied into resolved configuration/decisions and reviewed before HPO, not chosen
from observed outcomes.

## 7. Fresh pilot, precision planning, freeze and primary inference

After final HPO, run **two new blocks of eight independent preparations**, each
`T0=128` target-like tasks and 256 scorer-only noiseless queries/task; freshly
prepare all methods. Preserve full pilot records as exploratory. Never use pilot
comparative signs/means to change methods, law, K or sample size. Planning may use
baseline risk scale, **centered** paired variability and measured costs.

For comparator b, within each block:

```text
W_b = mean_j var_t(.98 L_jtb - L_jtF)
S_b² = var_j(D_jb)
B_b_raw = S_b²-W_b/T0 ; B_b=max(0,B_b_raw)
```

Retain negative raw estimates. Undefined variance/failure requires diagnosis.
If any two positive block variances differ by >4x, add **one** fresh eight-
preparation block; positive/zero ratio is infinite, two exact zeros require
degeneracy verification. Use largest valid block estimates and disclose residual
instability; never add blocks on advantage signs. This is a planning diagnostic.

Here “block variances” in the >4x rule means the total preparation-contrast
variance **S_b²** for each comparator, not the truncated B estimate or W alone.
Keep W/B/raw-B and their instability visible. Fix `h_b` once from the equally
weighted mean baseline risk over all initial valid pilot preparations and their
first T0 tasks, including the third block if triggered. Extending to selected T
updates variance/cost estimates but **does not** change this precision scale.
An invalid/missing method blocks pilot planning; it cannot be omitted from h.

Precision goal `h_b=.01*(pilot mean baseline-b risk)` is half the 2% margin scale,
not power at the null boundary. Below numerical resolution => relative-margin
question unresolved, no fabricated epsilon denominator.

For each `T in {128,256,512,1024,2048}`, choose `J>=24` meeting every comparator:

```text
t_(1-.05/(2C),J-1) * sqrt((B_b+W_b/T)/J) <= h_b ; C=10 initially.
```

Use largest block B/W estimates. Measure complete-family preparation cost and
marginal all-method target-task cost. Among feasible designs minimize
`J*(C_preparation+T*C_task)`, ties larger J; check disk and RAM. Then extend the
**same pilot preparations** to selected T with new pilot task keys (not new
independent preparations), recompute actual D variance and use:

```text
U_b = max_blocks ((J_block-1)*S_block,b² / chi2_.10(J_block-1))
```

Final `J>=24` satisfies `t_critical*sqrt(U_b/J)<=h_b` for all b. Label allowance
**normal-theory 90% variance allowance**, never distribution-free. Recalculate
before protection if costs/variances materially change. Compare required additional
storage with actual filesystem availability; previously retained files already
consume that free-space measurement and must not be charged twice. Infeasible
precision against genuine available resources =>
`RESOURCE_INFEASIBLE_FOR_DECLARED_PRECISION`; first attempt equivalent execution,
owned temporary cleanup and lossless archival. A made-up storage budget never
qualifies. Do not cap J, weaken
margin/family or retain an adequate-power claim.

Freeze a versioned immutable protocol containing source revision/scientific-code
hashes; fully resolved methods/training/HPO/checkpoint policies; exact population,
roles/roots; J/T/256/K=5/loss units/2%/C/interval; failure/missingness/resume/
numerical/precision policy; resource envelope and permitted execution microbatch
changes. Commit scientific code **before** protected execution.

Noncircular identity:

1. Record committed scientific source and an explicit scientific-file manifest
   with content hashes. Include executable source, relevant imported shared
   modules, generator, numerical/analysis policy, independent verifier, lock and
   resolved scientific configs. Exclude generated reports/results/logs only.
2. Freeze writes canonical JSON with payload hash excluding its own hash field,
   plus fresh 128-bit protected root. Reject overwrite/races and key overlap.
3. Later protocol/report commits may change HEAD, while scientific source commit
   and content hashes remain separately recorded and match. Reject dirty or
   mismatched scientific files or resolved configuration.
4. After protected access, a change capable of changing scientific outputs
   requires a new identity/amendment/fresh root; preserve original campaign.

During protected execution expose completion counts, resource usage, numerical
health only; never running winner rankings/CIs. No significance stopping/top-up.
Only after **all frozen units are terminal** may primary analysis run. Missing or
nonfinite required results make family incomplete; analysis explicitly refuses a
superiority verdict. Terminal failure does not authorize complete-case inference.

Primary intervals, preparation-level paired units:

```text
mean_j D_jb +/- t_(1-.05/(2C),J-1)*sd_j(D_jb)/sqrt(J)
```

Approximate simultaneous 95% Bonferroni Student intervals, independent preparations
and paired methods. Never count J*T tasks/queries as independent preparations.
Report every risk, within/between variation, raw absolute differences, descriptive
relative reductions and margin intervals in **MSE units**, not percentage units.
Paired outer bootstrap is sensitivity only, never a post hoc replacement.
Statistical verdict and precision status are separate: all lower bounds positive
with achieved half-width above planned h can support comparison while carrying
`PRECISION_TARGET_UNMET`; it fails scaling, not automatically the sign verdict.

## 8. Mechanistic diagnostics, adversarial fixtures and secondary scope

On first 32 target tasks per preparation, preserve:

- f0, gradient-block norms, actual trainable/meta/frozen counts;
- exact first-step vs autodiff discrepancy;
- full nonlinear and frozen-Jacobian predictions at k=0,1,2,5,10;
- K_k on fixed diagnostic inputs, relative `||K_k-K0||F/||K0||F` drift;
- parameter movement and hidden-feature Gram change;
- special-row contribution, saturation-argument quantiles, c, eta;
- source-only effective-rate checks, same-F linear-floor activation swap,
  same-F ridge, and **independently prepared B6/B7** risks.

Mandatory trajectory control: freeze **only original F U rows** during task
adaptation; adapt all heads plus special row/head. Same F initializer/rate, same
initial K0, only **41** adapted scalars. It tests whether special-row saturation
suffices; it is not independently optimized primary competition. Claiming original
feature-row adaptation is necessary needs a separate preregistered independently
trained/tuned secondary comparison.

`UNPREPARED_F`: random U, c=1, identical split architecture, no meta-training;
one reset initializer per preparation. Select scalar eta from source-only B8
SGD grid on the same four exploratory cohorts. Random zero-head uses B8's incoming
matrix with zero heads. Retain these to distinguish preparation and architecture.

Effective-rate control: first **256 distinct source-training inputs** in canonical
task/example order, fixed before fitting. `kappa_m=mean_i K0_m(x_i,x_i)` and
`eta_matched_m=eta_F*kappa_F/kappa_m` with fixed same-asset linear floor and
separately specified Z/UNPREPARED_F initializers. Report native tuned and matched
rates. Zero/nonfinite trace => undefined, no epsilon. This scalar control replaces
neither signed coordinate B5 nor independently tuned primary methods.

F frozen tangent starts at zero; using old fS in both updates:

```text
fS_(k+1)=fS_k-eta*K_SS*(fS_k-y)/n
fQ_(k+1)=fQ_k-eta*K_QS*(fS_k-y)/n
```

Verify against independent linearized-parameter SGD. MAML starts at its own f0;
Meta-SGD needs `J_Q diag(alpha) J_S^T`, not the zero-start scalar recurrence.
Compare K=5 full F with frozen tangent and separately trained B6/B7. Drift without
held-out improvement is not useful feature learning. Useful finite nonlinear
adaptation may arise from special-row shrinkage; Gram drift alone does not prove
original feature-row movement caused it.

Required integrity/adversarial fixtures:

- all-zero V/a => zero gradients/no learning;
- c=0 and zero special row => dead special unit, distinct from full-width Z;
- tanh everywhere replaced by identity => exact canonical linear first step;
- special tanh replaced by identity => identical initial K/P/E0 and linear floor;
- symmetric x, centered even target
  `A[cos(omega*u^T*x)-exp(-omega²/2)]`: population `E[(x,1)y]=0`, so no population
  first-step floor signal. Finite-sample fluctuations are expected, not forced zero;
- n=1, repeated inputs, zero labels, high noise, rank-deficient kernels,
  large/small c and feature scales, saturated tanh;
- coordinate reordering and independent reset/task/optimizer-state checks.

Secondary work is conditional on a sound primary or informative negative. Choose
a **small predeclared** set, never a Cartesian product or a primary rescue:

1. Traditional sine family: 1D `x~U[-5,5]`, amplitude `U[.1,5]`, phase `U[0,pi]`,
   frequency 1; report its different scale and retrain every compared method.
2. Primary population with isotropic direction covariance or omega `U[1.5,2]`,
   fresh keys as frozen-preparation shifts.
3. Widths **8 and 64** predeclared as width diagnostics, every comparator retained.
   Optional future secondary axes: support 8/32, sources 256/2048, noise .05/.5,
   K=1/10; declare exact arms before using data.

Implementation design chooses to register the two width diagnostics and one
frozen-preparation high-frequency shift as **descriptive optional arms, initially
NOT_RUN**. This is a planning choice within the specified small-arm allowance,
not an already performed experiment; no secondary inferential claims without a
new predeclared multiplicity rule. Keep other arms visible as unperformed. Width
8-only success cannot rescue width 32; different significance is not interaction.
An interaction claim needs its own prespecified interaction contrast.

Independent-task real data is a **follow-on gate**, unnecessary to complete this
controlled iteration. Random splits of one regression dataset are not unrelated
task identities. Acquisition/license/preprocessing/disjoint populations need a
new scientific contract.

## 9. Package layout, boundaries and CLI contract

Create this new namespace (none of it is an existing implemented interface):

```text
src/prepared_learning/nonlinear/
  __init__.py __main__.py config.py data.py models.py adaptation.py meta.py
  baselines.py diagnostics.py store.py protocol.py analysis.py reporting.py cli.py
checks/nonlinear_reference.py
tests/nonlinear/__init__.py and focused test_*.py
configs/nonlinear_v1/{smoke.json,explore.json,confirm.template.json}
protocol/nonlinear_v1/{README.md,decisions.jsonl}
docs/nonlinear_v1/{mathematics.md,protocol.md,results.md,reproduce.md}
scripts/verify_nonlinear_results.py
```

Small focused additional modules are allowed when boundaries need them; they
must enter the scientific manifest and packaging. The implementation plan fixes
new module responsibilities and interfaces. Model/meta/optimizer checkpoints are
separate from compact per-task loss rows. Share assets by immutable hash instead
of embedding an entire checkpoint per task.

Both package `__init__` files and historical CLI stay free of eager Torch imports.
Add `[project.optional-dependencies].nonlinear`, explicit subpackage packaging,
separate platform/Python nonlinear lock, installation report, wheel URLs/hashes,
backend metadata and dependency-license inventory. Preserve
`requirements.lock.txt`. Test installed imports **outside repository cwd**.

Historical unittest discovery visits `tests/nonlinear`: if Torch missing, skip
**before** importing Torch-dependent production modules. In the nonlinear
environment every mandatory CPU test runs with **zero skips**; only explicit
optional accelerator tests can skip. An all-skipped dedicated suite fails.
`doctor` cleanly reports absent dependency. Verify historical imports/CLI/public
verifier in a Torch-free environment too.

`python -m prepared_learning.nonlinear COMMAND` returns machine-readable JSON,
real artifact paths, and nonzero exit for invalid/incomplete requirements:

| Command | Required result |
| --- | --- |
| doctor | Hardware/dependency/dtype/determinism/resource capability report |
| validate-config | Schema, exact dimensions/family/access/budgets validated |
| check-mechanism | Independent exact/FD/Jacobian checks and numerical evidence |
| smoke | Every method, tiny source cohorts, both two and five support steps, exploratory only |
| calibrate-runtime | 20 primary-shape updates/method, continuations/adequacy and full-family forecast/admission |
| tune | Entire source-only HPO, trajectories and complete success/failure ledger |
| pilot | Fresh variance/resource blocks after locked HPO |
| plan | Final J,T, precision/cost calculations from actual pilot |
| freeze | All gates, committed science, immutable manifest and fresh protected root |
| confirm | Frozen all-method execution with deterministic resume |
| analyze | Verify identity/completeness, then frozen primary inference |
| report | Full tables, CSVs, plots, failures and gate outcomes |
| verify | Reconstruct arithmetic from raw rows and check provenance |
| replay | Distinct arithmetic/checkpoint/retrain modes, subset/full scope |

Replay timing is remeasured, never bitwise promised. Full campaign and declared
subset are supported. Default predetermined subset = first **two preparations**,
all eleven methods, first **16 tasks**, with fresh meta-training using the frozen
procedure. Subset does not certify unreplayed units. If only checkpoint evaluation
is affordable, fresh-training replay remains **BLOCKED**. Compact verifier is
independent of training imports and checks arithmetic/hashes, not rerun training.

## 10. Ordered execution and command receipts

These are **future interfaces/commands to implement and then execute**, not
receipts. Resolve run IDs/absolute selection and pilot paths from actual emitted
JSON. Placeholder tokens below are never literal filenames to execute.

### A. Historical inventory and baseline, before and after implementation

```sh
git status --short --branch
git rev-parse HEAD
python3 scripts/verify_public_results.py
mkdir -p runs
.venv/bin/python -m prepared_learning check-theory --config configs/exploration/exact_cases.json
.venv/bin/python -m prepared_learning check-geometry --suite adversarial
.venv/bin/python -m unittest discover -v
```

Use a discovered compatible interpreter; Python 3.12 preferred when available,
not mandatory blindly. Retain exact command, working directory, time, interpreter,
exit status and full stdout/stderr as receipts. Original runtime/assets unavailable
=> historical full replay blocked, never quietly rewrite its identity.

### B. Separate nonlinear environment and early admission

```sh
mkdir -p runs/nonlinear_v1
python3 -m venv .venv-nonlinear
.venv-nonlinear/bin/python -m pip install --upgrade pip 'setuptools>=77' wheel
.venv-nonlinear/bin/python -m pip install --report runs/nonlinear_v1/project-install.json -e '.[nonlinear]'
.venv-nonlinear/bin/python -m pip check
.venv-nonlinear/bin/python -m prepared_learning.nonlinear doctor --output runs/nonlinear_v1/environment
.venv-nonlinear/bin/python -m unittest discover -s tests/nonlinear -t . -v
.venv-nonlinear/bin/python -m prepared_learning.nonlinear validate-config --config configs/nonlinear_v1/explore.json
.venv-nonlinear/bin/python -m prepared_learning.nonlinear check-mechanism --output runs/nonlinear_v1/mechanism
.venv-nonlinear/bin/python -m prepared_learning.nonlinear smoke --config configs/nonlinear_v1/smoke.json --output runs/nonlinear_v1/smoke
.venv-nonlinear/bin/python -m prepared_learning.nonlinear calibrate-runtime --config configs/nonlinear_v1/explore.json --output runs/nonlinear_v1/runtime-calibration
```

These installation commands are exploratory bootstrap, **not a reproducible lock**.
On Linux CPU, a verified official Torch CPU wheel index may avoid unused CUDA
dependencies; record exact index/build/URL/hash. Do not build Torch from source by
default. No compatible binary => retain independent NumPy checks and report
`DEPENDENCY_UNAVAILABLE`, not a different scientific stack. Before freeze save an
exact platform/Python lock, pip reports/freeze and wheel hashes; replay installs
those artifacts and repository **without dependency re-resolution**.

Smoke uses primary shape/law `d=8,m=32,n=16`, train16, validation8, exploratory
target8, logical batch2, 20 outer updates, query64/128/256 respectively. Exercise
two-step then five-step behavior and all methods/failure paths; never mix it into
confirmation. `d=3,m=6` is only an algebra/unit fixture, not the smoke population.

### C. Development and immutable freeze

```sh
.venv-nonlinear/bin/python -m prepared_learning.nonlinear tune --config configs/nonlinear_v1/explore.json --output runs/nonlinear_v1/tuning
.venv-nonlinear/bin/python -m prepared_learning.nonlinear pilot --selection ACTUAL_SELECTION_JSON --output runs/nonlinear_v1/pilot
.venv-nonlinear/bin/python -m prepared_learning.nonlinear plan --pilot ACTUAL_PILOT_MANIFEST --output runs/nonlinear_v1/design.json
.venv-nonlinear/bin/python -m prepared_learning.nonlinear freeze --design runs/nonlinear_v1/design.json --output protocol/nonlinear_v1/confirmation.json
```

`ACTUAL_SELECTION_JSON` and `ACTUAL_PILOT_MANIFEST` mean emitted absolute paths
from successful preceding stages, documented with a receipt. Scientific code is
committed before freeze. Later protocol/report commits need not equal recorded
scientific source commit. Refuse overwrite of a frozen manifest. Amendment =>
distinct study directory/path, retained original and fresh roots.

### D. Protected execution, report and replay

```sh
.venv-nonlinear/bin/python -m prepared_learning.nonlinear confirm --manifest protocol/nonlinear_v1/confirmation.json --output runs/nonlinear_v1/confirmation --resume
.venv-nonlinear/bin/python -m prepared_learning.nonlinear analyze --manifest protocol/nonlinear_v1/confirmation.json --run ACTUAL_RUN_PATH
.venv-nonlinear/bin/python -m prepared_learning.nonlinear report --run ACTUAL_RUN_PATH --output reports/nonlinear_v1
.venv-nonlinear/bin/python -m prepared_learning.nonlinear verify --run ACTUAL_RUN_PATH
.venv-nonlinear/bin/python -m prepared_learning.nonlinear replay --run ACTUAL_RUN_PATH --mode retrain --scope subset --output runs/nonlinear_v1/replay
```

`ACTUAL_RUN_PATH` is actual confirm output, not an invented directory. Prespecify
replay subset before execution. Full replay must be implemented, run if resources
permit and report exact scope. Record same-build comparison tolerances; no
cross-backend bitwise promises. Export the complete regeneration/config/code/
checkpoint/loss package so full independent rerun is possible.

## 11. Required verification and tolerances

Meaningful independent tests, not production formula called twice.
`checks/nonlinear_reference.py` uses NumPy forward evaluation/manual derivatives
and central difference or valid complex-step. It **must not import production
gradient, kernel or first-step helpers**. The public result verifier must
reconstruct tables/intervals without importing training implementation.

Mandatory CPU acceptance matrix:

| ID | Test obligation |
| --- | --- |
| T01 | Shape/dtype/serialization; no object arrays or nonfinite JSON numbers |
| T02 | F/Z structural zeros on random and adversarial inputs; ASI exact mathematically and reduction-roundoff justified |
| T03 | All 320 adaptation coordinates, initializer/meta-rate/frozen/stored counts |
| T04 | Correct zero/nonzero gradient blocks; nonzero fixture really has z≠0; all-zero/dead/ReLU-at-zero controls |
| T05 | Numerical-Jacobian K0 versus analytic feature-plus-affine kernel |
| T06 | Simultaneous finite nonlinear first step; identity activation recovers old canonical mechanism |
| T07 | Cubic remainder/global bound across eta; halving-ratio nonzero above roundoff/below saturation |
| T08 | Linear-floor K0/P/E0 match and finite-output difference |
| T09 | Serial/batched/microbatched states, predictions, inner/outer gradients; logical-batch/RNG invariance |
| T10 | F U/gamma finite-difference outer gradient through at least two steps |
| T11 | Independent MAML V0/a0, Meta-SGD init and positive/negative alpha, B6/B7 features, B9 H outer gradients; every baseline checked |
| T12 | ASI cancellation with independent copies, broken cancellation after learning, no source/task/optimizer carryover |
| T13 | Frozen-J recurrence versus independent linearized SGD, appropriate MAML/B5 variant |
| T14 | Ridge primal/dual/NumPy equivalence, n*lambda units, lambda→0/infinity, duplicate/rank-deficient support |
| T15 | Hidden truth/query-label sentinel rejection, disjoint role/key/observation hashes |
| T16 | Train/validation/target capabilities, frozen protocol cannot enter tuner |
| T17 | Same-seed/checkpoint-resume equality, atomic-write interruption without duplicates |
| T18 | Manifest/hash corruption, duplicate IDs, missing methods/tasks, partial files rejected before claims |
| T19 | Statistical fixtures catch pseudoreplication, wrong sign, per-task percentages, missing comparisons and wrong C |
| T20 | Freeze enforces d8/m32/n16/P320/K5, eleven methods/ten contrasts, all mandatory CPU tests actually executed, no smoke admission |
| T21 | Torch-absent discovery skips before production import, historical CLI works, nonlinear mandatory suite has zero CPU skips, installed outside-cwd imports |
| T22 | Adversarial scales/saturation/n1/repeats/zeros/even target/permutation; numerical zero direction fails explicitly |
| T23 | HPO full-fit eligibility, paired expansion blocks, zero-mode tie handling and chronological adequacy denominators |
| T24 | Pilot variance instability/zeros, chi-square allowance, cost tie, precision status independent of sign verdict |
| T25 | Export relocation with original paths unavailable; missing/outside-bundle references rejected; three replay levels distinct |
| T26 | Evaluation releases graphs/no memory accumulation; small-step loss descent on nonstationary fixture |

Starting float64 goals: kernel/first-step `rtol=1e-9,atol=1e-11`; ordinary-scale
central-difference relative gradient error `1e-5` across **at least three step
sizes**. Complex-step only for analytic operations, not real clipping, branching,
norm conventions. These are goals, not universal certified bounds. Near-zero
references need explicit absolute/error-scale rules. Record condition numbers and
residuals. Do not erase small c/eigengaps/risk differences with broad tolerances.
Numerical error stays well below 2% margin and planned half-width. Diagnose/repair,
retain reference precision, or label `NUMERICAL_UNRESOLVED`.

## 12. Resources, durable storage, resume and failures

Discover effective CPU affinity/quota, RAM/cgroup/container limits, free disk,
CUDA/MPS and float64 capabilities, library/backend/thread versions, runtime and
concurrent workload. No GPU/credits assumption; no remote training service required
or authorized. CPU correctness and small development must work.

Operational defaults: **one training job, CPU float64**, intra-op
`min(4,effective quota/affinity CPU count)`, inter-op1, microbatch1 with phase's
logical batch unchanged. Soft RAM ceiling `min(4GiB,50% effective available RAM)`,
**no artificial disk/storage cap**. Storage admission uses actual available bytes on
the destination filesystem, together with measured remaining work, checkpoints,
replay and publication requirements. Do not impose a fixed byte ceiling, a fixed
fraction of free disk, or a synthetic preparation-count bound. A user-specified
limit applies only if the user explicitly introduces one. Actual ENOSPC, filesystem
quota, or an insufficient measured remaining-capacity forecast is an operational
problem to resolve and resume, not an acceptable invented reason to end the study.
If framework overhead exceeds the RAM ceiling, document and revise only the
operational envelope before freeze, preserving science.
Walltime cap is **null** unless user/provider supplies one; CPU slowness alone is
not scientific infeasibility. Measure/forecast and resume within actual limits.

Unextended starting workload: HPO 234000 + pilot 288000 + minimum confirmation
432000 = **954000 outer updates, 15.264 million episode presentations**. Excludes
validation, expansion, extended budgets/J, diagnostics and replay. This is not a
trivial smoke run; never guess elapsed time or invent a provider limit.

Bound batches/results; checkpoint at completed update boundary every **250 updates
or 60 seconds, whichever first**, and after every preparation. Keep latest and
selected/best models, optimizer moments, update index, exact episode schedule/key
policy, source hashes, scientific/config/protocol hashes and dtype. Atomic temp
write + rename/checksum publication. Interrupted blocks are uncommitted; resume
cannot duplicate units. No method/target task state reuse. Operational microbatch
reductions need serial-equivalence evidence and unchanged keys/updates; append
operational events without editing frozen protocol.

Portable evidence uses relative member paths/checksums in an **actual export
bundle**, not ignored-path references. Include raw losses, selection ledgers,
checkpoints and replay inputs. Large synthetic arrays may regenerate from full
keys and pinned generator only when regenerated hashes match. Test relocation to
a fresh directory with original run paths unavailable. Reject missing members,
path escape/symlink escapes and external references. Commit a reasonably sized
export or explicitly make complete archive available. An ignored local store is
not publication.

Measure separately:

- tuning vs final preparation, validation/failed attempts included;
- per-task support adaptation, declared-query prediction and I/O;
- end-to-end campaign cost, peak RSS and optional accelerator allocated/reserved;
- model/meta/frozen/checkpoint/optimizer bytes and task scalar counts;
- unique source labels and total episode presentations.

Warm up separately, balance method order, synchronize accelerators at boundaries,
record threads/concurrency. Timing repetitions are not new preparations.
Squared norm is not energy; report energy only with an explicit valid measurement.
If F preparation costs more but target execution saves time, break-even task count
= extra preparation cost/per-task savings. No savings => accuracy/cost tradeoff,
never invented amortization benefit.

Every scheduled method/preparation/task gets a terminal record. Keep all finite
large losses and outliers in means. Never drop/replace adverse seeds, post hoc
clip losses, serialize NaN/Inf as success, or invent fallback predictors. Missing/
nonfinite required outcome makes primary incomplete. Separate method/preparation
failure rates and causes; legitimate divergence is reliability evidence, different
from a coding defect, but neither allows complete-case risk inference.

Outcome vocabulary (retain independent statistical/precision/operational axes):

| Code | Meaning/action |
| --- | --- |
| IMPLEMENTATION_INVALID | Invariant/code fault; repair/retest, fresh protected identity/data if outputs may change |
| MATHEMATICAL_CONTRADICTION | Independently checked counterexample to claimed identity; stop dependent claim and revise |
| DESIGN_INVALID | Leakage, unfair comparison, wrong units; repair before new confirmation |
| BASELINE_INADEQUATE | Mandatory baseline undertrained/under-tuned/unresolved; withhold competitive claim |
| BENCHMARK_UNINFORMATIVE | Broader source-only evidence or independent reason that family cannot answer question |
| CALIBRATION_NO_LEARNING | Default learning check failed; bounded broader checks still required |
| EXPLORATORY_FEASIBILITY_UNRESOLVED | Feasibility unresolved without sufficient broader evidence |
| TUNING_UNRESOLVED | Artificial-grid/budget resolution exhausted |
| LOCAL_RESOURCE_LIMIT | Actual RAM/disk/runtime constraint; resume equivalent work if possible, no scientific falsification |
| RESOURCE_INFEASIBLE_FOR_DECLARED_PRECISION | Measured final declared design exceeds available resources |
| DEPENDENCY_UNAVAILABLE | Compatible binary scientific dependency unavailable; keep independent checks |
| NUMERICAL_UNRESOLVED | Instability/precision dependence prevents required inference |
| PRIMARY_MINIMUM_ADVANTAGE_RULED_OUT | Any simultaneous margin upper bound <0; rejects all-comparator 2% claim, not every narrower benefit |
| INCONCLUSIVE | Complete valid results with neither all lower>0 nor any upper<0 |
| SUPPORTED_IN_SCOPE | Every simultaneous lower>0, integrity and baseline gates pass |
| PRECISION_TARGET_UNMET | Separate achieved-precision failure, even if sign verdict is supported |

Routine reversible engineering choices are permitted. Before changing hypothesis,
law, protected split, primary metric, baselines, optimizer semantics, sample size,
inference/stopping or resource estimand, record a methodological amendment. After
protection such change creates a new campaign with fresh roots; retain original.
No user question is needed for ordinary implementation choices.

## 13. Evidence package, reporting and completion

Publish in the **new namespace** a self-contained package containing:

1. Exact execution revision/diff/dirty state, environment, dependency lock and
   artifact/license/backend receipts.
2. Resolved generators/method configs and immutable frozen protocol; every HPO
   candidate/failure, selected procedure, and source/validation hash.
3. Exact source-label counts, task/RNG keys, observation-role boundary,
   initializer/checkpoint identities for every preparation.
4. All per-task/method raw losses, per-preparation aggregates, selected and latest
   resumable checkpoints/manifests, keys/regeneration inputs.
5. Independent mechanism outputs, full test logs and exact executed-command receipts.
6. Pilot blocks/variances/costs, precision design and reason for J/T.
7. All primary statistics, secondary roles/unperformed arms, missingness/failures,
   stage cost/memory/storage/scalar/exposure accounts, replay level/scope.
8. Figures **and underlying CSVs**: K-risk curves, all-comparator preparation
   contrasts, risk-vs-cost, tangent/feature drift-vs-risk, saturation diagnostics.
9. Scientific results report separating derivations, hypotheses and measured facts,
   preserving negative/inconclusive evidence and limits, and reproduction commands.

Do not retain only favorable checkpoints/results. Public verifier reconstructs
**all** reported tables/intervals from raw compact rows without training imports.
The complete package must support independent full rerun; receipt checks are not
independent meta-training.

Final execution chat/report states actual implementation paths, exact commands,
tests passed/failed/blocked, completed preparations/tasks/method counts, **every
comparator's risks and uncertainty**, numerical/resource costs, failure codes,
evidence paths, supported scope and next-scale decision. Exit 0 without valid
hypothesis evidence is not scientific success.

Completion: mandatory new/portable tests pass with historical deviations accounted
for and no new regression; mechanism independent checks pass; mandatory baselines
adequate; full protected design executed **or a precise validity/resource block**;
no hidden outcomes; inference frozen; evidence/checkpoints/provenance retained;
replay scope explicit; conclusions bounded. A scientifically valid negative is
complete; implementation-only or smoke-only is not a completed experiment.

## 14. Scaling and scenario decisions

Positive synthetic evidence authorizes a second task family, not an LLM claim.
Before even proposing tiny transformers require all of:

- primary >2% support **and achieved planned precision**;
- nontrivial advantage beyond independently trained kernel/ridge and linear-floor
  explanations, not drift;
- persistence at K=5, not K=1-only;
- at least one additional specified task family/shift with fresh data/fair baselines;
- credible preparation/adaptation/inference tradeoffs and reproducible artifacts.

If synthetic gains fail on real tasks, retain only synthetic mechanism scope.
Tuned SGD/Adam/MAML/Meta-SGD matching F means no unique practical advantage.
Linear floor or kernel explaining all gains favors the simpler follow-on and
relabels contribution. Preparation costs overwhelming savings means report the
tradeoff and do not scale. K1-only gain deteriorating at K5 is transient first-step
benefit. Future tiny-transformer results and failed pretrained-LM transfer are
distinct claims. Hardware limits preserve contract in a resource-blocked package.
Unresolved intervals require a new study, not protected top-up. Resolved signs
with unmet precision keep statistical verdict plus `PRECISION_TARGET_UNMET`,
withhold scaling. Unstable tolerance/degenerate initializer fails scaling.
Prior art/source evidence invalidating direction is retained and documented with
a new proposed contract, never relabeled old data.

## 15. Primary references and limits on attribution

Primary-source landing pages were opened during planning. Full relevant method
definitions/equations must be read before implementing their controls; the formulas
in §5 define **this study**, not a claim of paper reproduction. These established
ideas bound novelty: zero output, learned initialization/preconditioning, tangent
kernels and function-preserving adaptation are not newly discovered here.

| Reference | Definition/claim relevant to this design |
| --- | --- |
| [MAML, ICML 2017](https://proceedings.mlr.press/v70/finn17a.html) | Learn an initialization through a few task-gradient steps; B4 uses exact higher-order differentiation |
| [Meta-SGD, 2017](https://arxiv.org/abs/1707.09835) | Learn initialization and coordinate update scale/direction; B5 is five-step style, not original one-step reproduction |
| [ANIL / feature reuse, ICLR 2020](https://arxiv.org/abs/1909.09157) | Head-only adaptation motivates feature-reuse controls; frozen-original-U diagnostic here is not optimized ANIL |
| [R2-D2, ICLR 2019](https://arxiv.org/abs/1805.08136) | Differentiate through a ridge solver; B7 is this study's independently learned feature-ridge procedure |
| [ASI, MSML 2020](https://proceedings.mlr.press/v107/zhang20a.html) | Antisymmetric initialization cancels output; B2's counts/normalization differ |
| [NTK meta-learning, ICLR 2021](https://arxiv.org/abs/2102.03909) | Function-space/tangent-kernel adaptation; B6 tests a specified fixed-kernel family |
| [Meta-Curvature, NeurIPS 2019](https://proceedings.neurips.cc/paper_files/paper/2019/hash/57c0531e13f40b91b3b0f1a30b529a1d-Abstract.html) | Learned gradient transformations remain an untested novelty threat |
| [WarpGrad, ICLR 2020](https://arxiv.org/abs/1909.00025) | Learned warp-layer preconditioning remains outside tested family |
| [SubGD, CoLLAs 2022](https://proceedings.mlr.press/v199/gauch22a.html) | Non-diagonal gradient subspace adaptation is not covered by B5 or tested kernels |
| [LoRA-GA](https://arxiv.org/abs/2407.05000) | Initialization/gradient matching in adapters is related prior art, not an MLP comparator |
| [Meta-Adapters](https://proceedings.mlr.press/v188/bansal22a.html) | Meta-learned adapter preparation is related prior art, no LM-transfer claim here |

Contribution under test: a narrowly specified nonlinear continuation of the
canonical floor construction with exact finite-step and nonlinear controls.
No historical-priority/universal-optimality/universal-SOTA conclusion follows.
Meta-SGD diagonal rates and these kernels do not exhaust learned preconditioning;
without SubGD or another non-diagonal comparison, never claim superiority to that
class.

## 16. Traceability and resolved implementation choices

The original continuation's sections 1–15 correspond to this document's §§1–15;
the completion check is §13. Nothing is intentionally deferred to chat memory.
Implementation task ownership is recorded in the plan's coverage table. A future
executor reads **both files in full**, then current repository instructions.

Resolved engineering choices (proposals by the document author, not claims of
prior user choices): use stdlib dataclasses/JSON plus NumPy/SciPy and optional
PyTorch; stdlib unittest for discovery; canonical JSON/SHA-256; PCG64 with
SeedSequence for NumPy generators and independently keyed Torch generators;
safe array/tensor state storage without arbitrary executable pickles; serial
reference with microbatch accumulation; separate stage manifests and ledgers.
Do not add a scheduler service, external dataset, web app or remote compute.
Changing an engineering implementation must preserve the scientific contract.

The resource envelope is discovered and benchmarked, not guessed. Default optional
secondary arms are descriptive width8/64 plus high-frequency shift, visibly NOT_RUN
until their conditional gates are met. The plan resolves internal type/signature
boundaries and acquisition/analysis separation; ordinary internal refactoring is
allowed only with manifest coverage and no weakened integrity gates.

Planning review receipt: a fresh-context builder review raised three material
questions about pilot variance/precision-scale definitions, HPO expansion/cohort
ranking and the selected-checkpoint zero-penalty screen. The prefitting resolutions
in §§6–7 address them. Follow-up review reported **“nothing important left”** and
no remaining scientific contradiction needing an answer before planning.
This checks the written design's buildability, not implemented mathematics,
executed experiments, statistical results or independent training replay.


## 16. Authorized continuation amendment — 4 November 2026

The user explicitly removed artificial storage caps and directed continuation to
actual results. This supersedes the earlier policy-only storage block. Completing
protected execution, analysis, independent verification and documented results is
the primary goal. The original blocked campaign, source revisions, ledgers and
archives remain historical evidence; they are not the endpoint of this continuation.
No protected root/data have yet been issued. Hypothesis, population, eleven methods,
ten contrasts, K=5, source-label budgets, tuning, precision and inference rules
remain binding. Numerical/integrity gates remain binding.

The amended study identity is `nonlinear_v1_actual_storage_20261104`, with separate
configurations and run/protocol paths. Code-matched correctness/calibration/HPO and
a fresh scoped variance pilot will be executed; old observations are retained with
their original identities rather than relabelled. Plan:
`docs/superpowers/plans/2026-11-04-nonlinear-actual-storage-continuation.md`.

Operational disk policy is `disk_bytes=null`, meaning no self-imposed ceiling.
Measure actual filesystem free space at planning, freeze and execution. Save the
planning snapshot for exact arithmetic reconstruction; separately recheck current
remaining capacity before protection. Free-space fluctuations alone must not
change frozen J/T or scientific outputs. Preserve raw data and all checkpoints;
remove only regenerable owned temporary duplicates after preservation checks.
No remote service, destructive user-file cleanup, weaker margin/family, or
significance stopping is authorized by this amendment. Ordinary local execution
and commits are already authorized.

The resumed campaign may use existing execution microbatch16 after the full-primary
20-update serial/batched gradient/state/schedule/noisy-validation comparison in the
amendment. Logical batch16, one Adam update, CPUfloat64 and all scientific settings
remain fixed. This is execution batching, not a new tuned learner or dtype change.

Actual-space admission follows the declared output filesystem, not cwd or a
read-only evidence volume. Freeze retains the destination capacity snapshot and
remaining-storage projection; confirmation rechecks its actual requested output
before generation and deducts validated resumed bytes once. Original absolute
locations are provenance, not mandatory replay paths. Wrapped ENOSPC/EDQUOT and
SQLiteFULL are operational interruptions and retain the same scientific units.

### 16.2 Storage-index recovery, 4 November 2026

The actual-storage campaign is retained as an interrupted, incomplete campaign
after a timing-only probe exposed quadratic revalidation of previous records.
The binding recovery amendment is
`docs/superpowers/specs/2026-11-04-nonlinear-storage-index-amendment.md`.
Use one validated append session and indexed preparation reads; preserve full
validation on opening/resume and before conclusions. Nullable storage policy uses
live actual free-space checks and forced logical-size accounting. No cap is added.
The active successor is `nonlinear_v1_indexed_20261104`; it requires code-matched
development gates, a fresh scoped pilot and a new protected root. The interrupted
protocol/source/data are never overwritten or relabelled as complete evidence.

### 16.3 Recorded runtime continuation, 4 November 2026

The indexed source completed HPO and a24-preparation pilot, but planning exposed
volatile available-RAM defaults being mistaken for changed execution settings.
The binding correction is
`docs/superpowers/specs/2026-11-04-nonlinear-runtime-continuation-amendment.md`.
Resolve an envelope initially, then reuse the recorded envelope for HPO/pilot
resume and pilot extension while checking current capability, framework RSS and
actual destination capacity. The successor is
`nonlinear_v1_stable_runtime_20261104`, with matching committed-source gates,
fresh pilot/protected roots and the entire unchanged scientific contract.
