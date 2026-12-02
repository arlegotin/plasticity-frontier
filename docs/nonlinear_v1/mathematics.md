# Nonlinear V1 mathematics and checked scope

Original writing: Artem Legotin / Plasticity Frontier, CC BY 4.0. Executable
examples and checks retain AGPL-3.0-only. Normative full contract is the
2026-11-03 nonlinear specification under `docs/superpowers/specs/`.

The primary learner is `f(x)=sum_i a_i*tanh(V_i*q)`, `q=(x,1)`, d8/m32/p9.
All `32*9+32=320` task scalars are independent. Source preparation F learns
U31x9 and gamma, c=softplus(gamma)>0, then constructs V=[U;0], a=[0;c].
Positivity constrains only the initial special head; task updates are ordinary
simultaneous SGD on **all** coordinates with loss `sum(f-y)^2/(2n)`.

Initial f0 is structurally zero. Only ordinary head derivatives and the special
row derivatives contribute to the initial Jacobian, giving
`K0(x,x')=tanh(Uq)^T*tanh(Uq')+c^2*q^T*q'`. With z=Q_S^T*y/n, simultaneous
old-state gradients change ordinary heads by eta*Phi_S^T*y/n and the special row
by eta*c*z while the initially zero gradient blocks stay unchanged for that
first step. Therefore

```text
f1(x) = eta*tanh(Uq)^T*Phi_S^T*y/n + c*tanh(eta*c*q^T*z).
```

Its tangent approximation replaces the second term by eta*c²*q^T*z. For
t=q^T*z, the difference is c[tanh(eta*c*t)-eta*c*t], leading term
`-eta^3*c^4*t^3/3`, and global absolute bound `|eta|^3*|c|^4*|t|^3/3`.
For `s >= 0`, `s - tanh(s) = integral_0^s tanh(u)^2 du <= s^3/3`, since
`0 <= tanh(u) <= u`. Oddness extends the absolute bound to negative `s`.
This gives the stated bound with `s = eta*c*t`. Taylor expansion at zero
gives the cubic term. When `q^T*z = 0`, both floor contributions vanish on
that query, even if the learned-feature term is nonzero.
The smooth-model general statement is a Jacobian update plus Taylor remainder,
not equality of finite and tangent predictions.

The same-asset linear-floor control replaces the special tanh with b*w^T*q.
At w0=0,b0=c it has the same P/E0/K0 and exact **linear** first-step floor.
From step two the full tanh learner can change original features and special
head. No fixed-kernel dynamics or nonlinear global norm optimum follows.
`E0=sum(V0²)+sum(a0²)` is a diagnostic; it is not measured energy.

The independent `checks/nonlinear_reference.py` imports no production math or
training helpers. It uses separate NumPy forward evaluation, manual derivatives,
complex-step Jacobians for analytic tanh and central differences. The first
executed NumPy fixture (d3/m6/n4, 30 coordinates) gave kernel relative error
`1.130109808908142e-16` and first-step maximum absolute errors
`2.168404344971009e-19`, `5.204170427930421e-18`, `8.326672684688674e-17` at
eta .001/.03/.4. Receipt:
`runs/nonlinear_v1/mechanism-independent-numpy.json`. Torch tests also check the
primary d8/m32 kernel against an independent numerical Jacobian.

The numerical checks test the identities on finite fixtures. Separate tests
check serial and batched five-step adaptation, tangent recurrence, positive-ridge
primal/dual normalization, RBF solves and SVD limits.
Independent NumPy central differences checked every learned initializer block
for F, Z, ASI, linear floor, MAML, signed Meta-SGD, tangent features, feature-ridge
features and RBF H through two inner steps at h=1e-4/3e-5/1e-5, with relative
block-gradient error below1e-5 on explicitly nondegenerate fixtures. These checks
use d3/m6 algebra fixtures, never confirmation data. Microbatch1/3/16 gradients
and one outer Adam update agree for the same16 episodes, at K2 and K5.
[Current check results and empirical scope](results.md).

Method definitions consulted: [MAML Algorithm1](https://proceedings.mlr.press/v70/finn17a/finn17a.pdf),
[Meta-SGD equations2–3](https://arxiv.org/html/1707.09835v2),
[R2-D2 section3.2](https://arxiv.org/html/1805.08136v3), and
[ASI section6](https://proceedings.mlr.press/v107/zhang20a/zhang20a.pdf).
Learning an initializer, learning coordinate-wise update rates, differentiating
through a ridge solve, and using antisymmetry to cancel initial outputs all
have prior art. The study uses matched controls defined for its own five-step
task setting. The contribution documented here is the complementary floor
construction and its finite first-step identity. Novelty has not been established.

## Fixed diagnostic conventions

The first32 target tasks per preparation retain predictions at0,1,2,5,10 updates.
For full kernel/feature-Gram storage, the fixed inputs are the first16 query inputs
of each diagnostic task. Spectra, traces and drift use exactly those same inputs
at every step. This is a finite diagnostic panel, not a claim about all inputs.
Effective-rate matching separately uses the first256 distinct observed source
training inputs in task order, support then query order, selected before fitting.
No target statistic determines an update, selected rate or normalization.

The frozen-original-U control adapts32 heads plus the9 coordinates of the special
row (41 scalars), keeping the original31 incoming rows fixed. It preserves F's
initial kernel because those rows have zero output heads at initialization. It
does not prove the original rows unnecessary, or necessary, in an independently
optimized learner. Same-F linear-floor, ridge and rate controls also remain
diagnostics; independently trained B3/B6/B7 remain primary comparisons.

Width 8 and 64 diagnostics, the higher-frequency shift, and real-data transfer
were deferred. The reported pilot evidence uses width 32 and five support
updates for the neural methods.
