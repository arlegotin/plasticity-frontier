# Plasticity Frontier

**A network can predict zero everywhere and still be built to learn particular directions faster.** Plasticity Frontier shows how to build those weights, computes the exact minimum resources in a deep-linear model, and tests the same idea in a small nonlinear learner.

| Contribution | Result |
| --- | --- |
| **Exact linear construction** | Realize a chosen positive semidefinite learning map `G` at zero output. One ordinary gradient step gives `w_after = G @ (X.T @ y / n)`. The minimum squared weight norm and trainable parameter count have closed forms and can be attained together. |
| **Measured linear benefit** | Adding an isotropic floor to the constrained selector lowered mean conditional coefficient risk from **0.7548 to 0.7061**, a **6.45% reduction** across 31 independent preparations. Empirical Bayes had lower error in a separate fixed-preparation benchmark. |
| **Exact nonlinear extension** | A tanh network starts with a kernel that combines learned features with a common learning strength. Its first-step floor term saturates according to an exact `tanh` formula. It had lower mean error than tuned random initialization in all three exploratory pilots. **Meta-SGD and learned RBF ridge had lower means than the floor network in all three.** The protected comparison was interrupted and has no verdict. |

The reusable result is a way to control **what a gradient step learns before a new task arrives**, with a precise accounting of the weights it takes. The repository includes the constructor, a direct estimator for comparison, and independent checks of the nonlinear update and its baselines.

## The linear math: a common floor plus selected directions

Take a scalar-output linear network with no biases, `L >= 2` layers, and all matrix entries trainable. Its initial function is zero, but its parameter Jacobian can have the input-space kernel `K(x, x') = x.T @ G @ x'`. For `n` support examples in `X` with labels `y`, minimize the squared error `||X @ w - y||² / (2 * n)`. Update all layers simultaneously with Euclidean SGD at step size 1. The canonical construction gives the **exact finite update** below. In the equations, `.T` means transpose, `@` means matrix multiplication, and `**` means exponentiation.

```text
z       = X.T @ y / n
w_after = G @ z
```

For a nonzero positive semidefinite `G`, let `lambda` be its smallest eigenvalue, `mu_i` its eigenvalues, and `I` the identity matrix. Write `Gamma = lambda + sum(mu_i - lambda)`, summing over all eigenvalues. The exact joint minima for networks with that initial kernel are:

```text
m_min = rank(G - lambda * I) + (1 if lambda > 0 else 0)
P_min = (d + 1) * m_min + L - 2
E_min = (L - 1) * Gamma**(1 / (L - 1))
```

Here `d` is the input dimension, `m_min` is the first hidden width, `P_min` counts independent trainable scalars, and `E_min` is the sum of squared initial weights. Later hidden layers can each have width one. One initially zero incoming row with a nonzero output head supplies the common gain `lambda * I`. Rows with zero heads supply the excess directional gains in `G - lambda * I`.

**Worked example.** Take `G = diag(4, 1, 1)` at depth two. The three diagonal entries say how strongly the first step learns each input direction. Set the two rows of `W` to `(sqrt(3), 0, 0)` and `(0, 0, 0)`, and set the head `a` to `(0, 1)`. Then `W.T @ a = 0` and `W.T @ W + ||a||² * I = G`. In the simultaneous update below, the quadratic term contains `a.T @ W = 0`, leaving exactly `G @ z`.

```text
W_after = W + outer(a, z)
a_after = a + W @ z
w_after = W_after.T @ a_after = G @ z
```

This uses **width 2, 8 trainable scalars, and squared weight norm 4**. A zero-head factorization of the same `G` needs width 3, 12 scalars, and squared norm 6. At fixed width, the floor uses one slot that could otherwise serve another direction. For `G = 0`, the all-zero, width-one construction uses `d + L - 1` scalars and zero norm.

For Gaussian regression, `S` is the trace-one task second moment, and `noise_var` is the label-noise variance. The conditional coefficient risk for a fixed `G` has a closed form. Here `tr` is the matrix trace and `Q` is the second moment of `z`.

```text
Q         = (1 + 1/n) * S + (1 + noise_var) * I / n
Risk_S(G) = 1 - 2 * tr(G @ S) + tr(G @ G @ Q)
```

This makes selection under the joint norm and parameter caps a small spectral optimization. The [research note](docs/prepared_learning_research.pdf) and [blueprint](docs/blueprint.md) give the proof and assumptions.

## The nonlinear math: the first step is exactly computable

Append a constant to the input to get `q = (x, 1)`. The model sums `a_i * tanh(V_i @ q)` over 32 hidden units. At initialization, the 31 learned incoming rows `U` have zero output heads. The final row is zero and has a positive head `c`. The output is exactly zero. The first 31 units contribute through their **head** gradients and the final unit through its **incoming-weight** gradient. All 320 coordinates can adapt.

Let `phi(x) = tanh(U @ q)` and `Phi_S` be the matrix of those features on the support set. Let `z = Q_S.T @ y / n`, where `Q_S` contains the augmented support inputs, and let `q' = (x', 1)`. The initial Jacobian kernel and the output after one simultaneous SGD step of size `eta` are:

```text
K_0(x, x') = dot(phi(x), phi(x')) + c**2 * dot(q, q')
f_1(x)     = eta * dot(phi(x), Phi_S.T @ y) / n
             + c * tanh(eta * c * dot(q, z))
```

The tangent approximation replaces the last term with `eta * c**2 * t`, where `t = dot(q, z)`. The leading term of the difference near `t = 0` is `-eta**3 * c**4 * t**3 / 3`. The absolute difference is bounded by `abs(eta)**3 * c**4 * abs(t)**3 / 3`. An independent NumPy fixture matched the first-step formula to **8.33 × 10⁻¹⁷ absolute error**. Later updates can change the features and special head. The resource minima above apply to the linear architecture. [Derivation and checks](docs/nonlinear_v1/mathematics.md).

## Evidence from the two studies

**Linear.** In six-dimensional Gaussian regression with four support examples, the joint selector and its baseline used the same nominal squared weight cap of 0.6 and trainable parameter cap of 21. Across 31 paired source preparations, the mean absolute improvement was **0.0487** in analytic conditional coefficient risk, with approximate 95% Student interval **[0.0425, 0.0549]**. The cap used its predeclared floating-point tolerance. On a separate panel of 2,048 shared tasks from one preparation, empirical Bayes had the lowest recorded error, and all six direct operators reproduced their network counterparts. [Recorded verdict and data](docs/results/2026-11-03-source0b493b1-verdict.md).

**Nonlinear.** Each pilot used 24 independent preparations, 128 shared evaluation tasks per preparation, and 16 noisy support labels per task. Neural methods took five support updates and ridge methods used their own solves. The metric below is mean squared error against the true function on 256 query inputs per task. **Lower is better.** Each column is a separate exploratory cohort.

| Method | Archived pilot | Actual-storage pilot | Indexed pilot |
| --- | ---: | ---: | ---: |
| **F · Nonlinear floor** | **0.5044** | **0.5181** | **0.5146** |
| B0 · Zero predictor | 0.9960 | 1.0083 | 1.0056 |
| B1 · Zero-head meta | 0.5107 | 0.5247 | 0.5223 |
| B2 · Antisymmetric meta | 0.4800 | 0.4917 | 0.4910 |
| B3 · Independently trained linear floor | 0.5067 | 0.5205 | 0.5163 |
| B4 · MAML | 0.5056 | 0.5184 | 0.5150 |
| B5 · Five-step Meta-SGD | 0.4486 | 0.4576 | 0.4502 |
| B6 · Learned tangent gradient descent | 0.5081 | 0.5223 | 0.5185 |
| B7 · Learned-feature ridge | 0.4973 | 0.5098 | 0.5081 |
| B8 · Random initialization, tuned SGD | 0.6283 | 0.6447 | 0.6515 |
| B9 · Learned RBF ridge | 0.4214 | 0.4301 | 0.4291 |

The nonlinear floor is close to the linear floor, MAML, and tangent control on this population. It stores 280 learned scalars versus Meta-SGD’s 640, but the archived CPU pilot measured similar adaptation-plus-prediction time (**0.620 vs. 0.595 ms**). RBF ridge was faster in that pilot (**0.309 ms**) and had lower error. These timings cover adaptation and 256 predictions and exclude preparation and I/O. The original goal was more than 2% lower error against **each** of ten controls. The protected run ended at **18 of 419** preparations after an I/O scaling defect, so the criterion remains unresolved. [All uncertainty, costs, and provenance](docs/nonlinear_v1/results.md).

## Run the checks

From the repository root, use Python 3.12 or newer. The first two commands use the standard library and check the recorded arithmetic. The nonlinear mechanism and smoke commands use CPU PyTorch and synthetic data.

```sh
python3 scripts/verify_public_results.py
python3 docs/nonlinear_v1/evidence/verify_pilot_losses.py

python3 -m venv .venv-nonlinear
.venv-nonlinear/bin/python -m pip install -e '.[nonlinear]'
out=$(mktemp -d "${TMPDIR:-/tmp}/plasticity-frontier.XXXXXXXX")
.venv-nonlinear/bin/python -m prepared_learning.nonlinear check-mechanism --output "$out/mechanism"
.venv-nonlinear/bin/python -m prepared_learning.nonlinear smoke --config configs/nonlinear_v1/smoke.stable-runtime-20261104.json --output "$out/smoke"
```

The mechanism and smoke commands emit JSON with `status="completed"` and `confirmatory=false` on success. The smoke exercises all eleven methods in about a minute on the reference Mac. [Nonlinear prerequisites and scope](docs/nonlinear_v1/reproduce.md) · [Historical linear replay](REPRODUCE.md).

## Code and evidence map

| To inspect | Start here |
| --- | --- |
| Exact linear construction and simultaneous update | [`construct_canonical` and `simultaneous_step`](src/prepared_learning/geometry.py) |
| Nonlinear initialization, adaptation, and comparators | [`models.py`](src/prepared_learning/nonlinear/models.py), [`adaptation.py`](src/prepared_learning/nonlinear/adaptation.py), [`baselines.py`](src/prepared_learning/nonlinear/baselines.py) |
| Independent nonlinear reference | [`checks/nonlinear_reference.py`](checks/nonlinear_reference.py) |
| Machine-readable empirical results and scope | [Linear release data](docs/results/release-v0.1.0/), [nonlinear per-task pilot losses](docs/nonlinear_v1/evidence/), [closeout evidence](docs/nonlinear_v1/closeout-evidence.json) |

By **Artem Legotin**. Software is **AGPL-3.0-only**. Original writing, figures, and result compilations are **CC BY 4.0**. [Licensing](LICENSING.md) · [Attribution](THIRD_PARTY_NOTICES.md) · [Citation](CITATION.cff). Development and reporting used AI assistance. Historical README editing used [write-like-me](https://github.com/arlegotin/write-like-me).
