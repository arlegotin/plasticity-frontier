# Nonlinear recorded-runtime continuation amendment

The indexed-source HPO completed784054 updates and the fresh pilot completed24
preparations,432000 updates and33792 loss rows without failed pilot outcomes.
All raw records, checkpoints, selection and independent audits remain retained.
There is no protected root or protected target data for that indexed study.

Planning failed before writing a design because pilot extension recomputed a
default RAM ceiling from current available memory. The pilot recorded4119871488
bytes; a later discovery resolved3584614400 bytes. Its measured peak RSS was
406601728 bytes and approximately7GiB remained available. This is an operational
identity defect, not evidence of insufficient learning, memory exhaustion or a
negative scientific result. Tuning and pilot resume share the same defect.

Retain the originally recorded operational envelope when resuming HPO, resuming
a pilot or extending that same pilot. Discover the current runtime, verify CPU
float64 capability, admit framework overhead against the recorded RAM limit and
configure the recorded threads/microbatch. Actual destination-space and live RSS
guards remain active. A new stage initially resolves its envelope using the
published defaults. No artificial storage quota or walltime limit is added.

Alternatives were to wait for available memory to match an old byte count
(unreliable and scientifically irrelevant), bypass the recorded identities
(unacceptable provenance), or repair explicit recorded-envelope reuse. The third
is the agent's routine operational choice under the user's fix-and-continue
instruction. Regressions must cover HPO resume, pilot resume and pilot extension
under changed RAM telemetry, plus retained rejection of excessive framework RSS.

The new source identity requires matching acceptance, HPO selection and a fresh
selection-scoped pilot in `runs/nonlinear_v1/stable-runtime-20261104`, study
`nonlinear_v1_stable_runtime_20261104`. Preserve earlier campaigns and do not
relabel their gates. Commit source before freezing a new128-bit protected root
at `protocol/nonlinear_v1/stable-runtime-20261104/confirmation.json`. Continue the
full protected design, analysis, independent verification, replay and publication.

All scientific definitions remain the full V1 contract: d8/m32/n16/P320/K5,
eleven methods, nine trained methods, ten contrasts, unchanged task law/source
access, source-only HPO,2% margin, precision planning and preparation-level
Bonferroni Student inference. This amendment does not authorize reducing J/T,
changing methods or claiming completed primary evidence from development data.
