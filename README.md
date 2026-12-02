# Plasticity Frontier

**A network can predict zero everywhere and still be built to learn particular directions faster.** Plasticity Frontier shows how to build those weights, computes the exact minimum resources in a deep-linear model, and tests the same idea in a small nonlinear learner.

| Contribution | Result |
| --- | --- |
| **Exact linear construction** | Realize a chosen positive semidefinite learning map $G$ at zero output. One ordinary gradient step gives $\widehat\theta = G X^\top y/n$. The minimum squared weight norm and trainable parameter count have closed forms and can be attained together. |
| **Measured linear benefit** | Adding an isotropic floor to the constrained selector lowered mean conditional coefficient risk from **0.7548 to 0.7061**, a **6.45% reduction** across 31 independent preparations. Empirical Bayes had lower error in a separate fixed-preparation benchmark. |
| **Exact nonlinear extension** | A tanh network has initial kernel $\phi(x)^\top\phi(x') + c^2 q^\top q'$ and an exact, saturating first-step floor term. It had lower mean error than tuned random initialization in all three exploratory pilots. **Meta-SGD and learned RBF ridge had lower means than the floor network in all three.** The protected comparison was interrupted and has no verdict. |

The reusable result is a way to control **what a gradient step learns before a new task arrives**, with a precise accounting of the weights it takes. The repository includes the constructor, a direct estimator for comparison, and independent checks of the nonlinear update and its baselines.

## The linear math: a common floor plus selected directions

Take a scalar-output, bias-free, depth-$L$ linear network with all matrix entries trainable, $L\ge2$. The initial function is zero. Its parameter Jacobian can still have an input-space kernel of the form $K(x,x')=x^\top G x'$. For $n$ support examples in $X$ with labels $y$, use the squared loss $\|Xw-y\|^2/(2n)$ and update all layers simultaneously with Euclidean SGD. The canonical construction gives the **exact finite update** $\widehat\theta=Gz$ at step size 1, where $z=X^\top y/n$.

For a nonzero $G\succeq 0$, let $\lambda=\lambda_{\min}(G)$, let $\mu_i$ be its eigenvalues, and set $\Gamma=\lambda+\sum_i(\mu_i-\lambda)$. Among the specified linear networks with that initial kernel:

```math
\begin{aligned}
m_{\min} &= \operatorname{rank}(G-\lambda I) + \mathbf{1}_{\lambda>0}, \\
P_{\min} &= (d+1)m_{\min}+L-2, \\
E_{\min} &= (L-1)\Gamma^{1/(L-1)}.
\end{aligned}
```

$m_{\min}$ is the first hidden width, $P_{\min}$ counts independent trainable scalars, and $E_{\min}$ is the sum of squared weights at initialization. The later hidden layers can each have width one. The construction splits $G$ into $\lambda I$ and the eigen-directions of $G-\lambda I$. One initially zero incoming row with a nonzero output head supplies the floor. Rows with zero heads supply the excess directional gains.

**Example.** For $G=\operatorname{diag}(4,1,1)$ at depth two, set the rows of $W$ to $(\sqrt{3},0,0)$ and $(0,0,0)$ and the head to $a=(0,1)^\top$. Then $W^\top a=0$ and $W^\top W+\|a\|^2 I=G$. After the step, the quadratic term in $(W+a z^\top)^\top(a+Wz)$ vanishes because $W^\top a=0$, leaving exactly $Gz$. This uses **width 2, 8 trainable scalars, and squared weight norm 4**. A zero-head factorization of the same $G$ needs width 3, 12 scalars, and squared norm 6. At fixed width, the floor uses a slot that could otherwise serve an extra direction. For $G=0$, the all-zero, width-one construction uses $d+L-1$ scalars and zero norm.

For Gaussian regression with trace-one task second moment $S$, the risk of a fixed $G$ is $1-2\operatorname{tr}(GS)+\operatorname{tr}(G^2Q)$, where $Q=\mathbb E[zz^\top]=(1+1/n)S+(1+\sigma^2)I/n$ and $\sigma^2$ is label-noise variance. This makes source-based selection under the joint norm and parameter caps a small spectral optimization. The proof and scope are in the [research note](docs/prepared_learning_research.pdf) and [blueprint](docs/blueprint.md).

## The nonlinear math: the first step is exactly computable

Use $f(x)=\sum_i a_i\tanh(V_iq)$ with $q=(x,1)$. At initialization, set $V=[U;0]$ and $a=[0;c]$ with $c>0$. The 31 learned rows of $U$ contribute through their **head** gradients. The zero row contributes through its **incoming-weight** gradient. The output is exactly zero and all 320 coordinates can adapt.

Let $\phi(x)=\tanh(Uq)$, let $\Phi_S$ be the support feature matrix, and let $z=Q_S^\top y/n$ with $Q_S$ the augmented support input matrix. The initial Jacobian kernel and the output after one simultaneous SGD step of size $\eta$ are

```math
\begin{aligned}
K_0(x,x') &= \phi(x)^\top\phi(x') + c^2 q^\top q', \\
f_1(x) &= \eta\,\phi(x)^\top\Phi_S^\top y/n + c\tanh(\eta c\,q^\top z).
\end{aligned}
```

The finite step and its tangent approximation differ in the last term. The tangent floor is $\eta c^2 q^\top z$. With $t=q^\top z$, their difference starts at $-\eta^3c^4t^3/3$ and its absolute value is at most $|\eta|^3c^4|t|^3/3$. An independent NumPy fixture matched the first-step formula to **$8.33\times10^{-17}$ absolute error**. The formula describes the first step. Later updates can change the features and special head, and the linear resource theorem applies only to its stated architecture. [Derivation and checks](docs/nonlinear_v1/mathematics.md).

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
