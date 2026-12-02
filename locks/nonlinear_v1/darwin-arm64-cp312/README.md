# Nonlinear V1 binary environment: macOS ARM64 / CPython 3.12

Resolved with `/opt/homebrew/bin/python3.12` (Python 3.12.9), separately from the
historical `.venv` and `requirements.lock.txt`. `requirements.lock.txt` here pins
24 third-party distributions to their exact downloaded wheel hashes.
`wheel-manifest.json` records URLs, tags, sizes and SHA-256 values; downloaded
bytes were compared with the original pip installation reports. The wheel set
is 195,259,014 bytes and currently resides in `runs/nonlinear_v1/wheelhouse/`;
the final portable export must actually include or explicitly supply these
artifacts. This ignored local directory is not publication.

PyTorch 2.15.0 is the installed ARM64 binary, not a proposed version pin based on
a documentation example. No CUDA wheels, external weights or data were acquired.
Source: [official local installation guide](https://pytorch.org/get-started/locally/).
The stable documentation links redirected to version2.15; the actual wheel and
installed backend identity are authoritative for this environment.

Replay installs the exact supplied artifacts, then the archived repository code
without dependency re-resolution:

```sh
python3.12 -m venv .venv-nonlinear
.venv-nonlinear/bin/python -m pip install --no-index --find-links WHEELHOUSE --require-hashes -r locks/nonlinear_v1/darwin-arm64-cp312/requirements.lock.txt
.venv-nonlinear/bin/python -m pip install --no-deps --no-build-isolation -e .
.venv-nonlinear/bin/python -m pip check
```

`WHEELHOUSE` is the actual extracted bundle wheelhouse directory, resolved by the
replay manifest. Original pip report `file:` paths are immutable provenance, not
portable execution references. `pip-freeze.txt` retains the executed editable
installation record; the hash lock excludes the project, which is bound by its
scientific source manifest/commit instead.

`licenses.json` contains actual installed license metadata and hashes of copied
wheel notices in `licenses/`. Third-party licenses retain their terms. Original
new project code/config/tests remain AGPL-3.0-only; original writing and result
compilations remain CC BY 4.0, credited to Artem Legotin.

`numerical-backends.txt` records the installed NumPy, SciPy and Torch builds.
Their config printers suggested optional PyYAML for formatting; no numerical
dependency was missing. Primary execution is deterministic CPU float64 with
intra-op4/inter-op1; accelerator availability is measured by doctor, not assumed.
