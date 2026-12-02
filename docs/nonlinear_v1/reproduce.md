# Reproduce the nonlinear prototype

The supported closeout workflow checks the exact first step and exercises all
eleven methods on a small synthetic example. For empirical evidence and the
status of the original protected comparison, see [results.md](results.md).

## CPU quick start

Run from the repository root in an environment with Python 3.12 or newer,
PyTorch, NumPy, SciPy, and Matplotlib. The closeout used a pinned ARM64 macOS
environment with Python 3.12.9 and PyTorch 2.15.0. No external data or GPU is
needed. Use an existing `.venv-nonlinear` if you have it. To create one on a
platform with compatible binary wheels, the optional extra is `.[nonlinear]`:

```sh
python3.12 -m venv .venv-nonlinear
.venv-nonlinear/bin/python -m pip install -e '.[nonlinear]'
.venv-nonlinear/bin/python -m pip check
```

The unpinned installation is for exploring the prototype. The recorded macOS ARM64 dependency versions and wheel hashes are in the
[nonlinear lock](../../locks/nonlinear_v1/darwin-arm64-cp312/). The original
archive and its wheelhouse are kept locally.
The closeout reused the existing pinned environment and checked the following
commands. Each uses a fresh temporary output directory:

```sh
out=$(mktemp -d "${TMPDIR:-/tmp}/plasticity-frontier.XXXXXXXX")
.venv-nonlinear/bin/python -m prepared_learning.nonlinear check-mechanism --output "$out/mechanism"
.venv-nonlinear/bin/python -m prepared_learning.nonlinear smoke --config configs/nonlinear_v1/smoke.stable-runtime-20261104.json --output "$out/smoke"
```

Both commands emit JSON with `status="completed"`, `confirmatory=false` and
the path and checksum of their report. Expect seconds for the mechanism check
and roughly a minute for the smoke run on the reference Mac. The mechanism
check compares the Jacobian kernel and first step to an independent NumPy
implementation and checks the outer gradients of all nine trained methods. The
smoke run trains those nine methods for 20 outer updates on a tiny source cohort,
then exercises eleven methods at two and five steps or their native solve. It
uses the primary dimensions and only eight experimental evaluation tasks.
An empty `failures` list means this software exercise completed. Pilot estimates
come from the archived and local records described in the results page.

## Verify the reported pilot outcomes

```sh
python3 docs/nonlinear_v1/evidence/verify_pilot_losses.py
```

This checks all 101,376 per-task losses across three exploratory pilots,
reconstructs the eleven method means and preparation-level standard errors in
each, and checks them against the closeout record. Expect three lines with
33,792 verified losses each. The command uses only the standard library.
[Data and schema](evidence/).

The public snapshot carries the same scientific files as the verified local
implementation. It provides the mechanism and smoke paths plus recorded pilot
arithmetic. Full original stores, wheels, checkpoints and sealed protected
inputs remain local. The earlier exact same-build replay covered the first
two archived pilot preparations. [Replay receipt](../../reports/nonlinear_v1/blocked-20261104/checks/pilot-reproduction.json).
