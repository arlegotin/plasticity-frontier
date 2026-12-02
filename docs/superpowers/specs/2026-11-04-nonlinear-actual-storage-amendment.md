# Nonlinear V1 actual-storage continuation amendment

Authorized by the user's4November2026 instruction: remove artificial storage caps
from blueprint/spec/plan, fix execution and continue to real results. Existing
full scientific contract: `2026-11-03-nonlinear-iteration-v1-design.md`, including
its complete model/data/method/tuning/statistics/evidence requirements.

## Intent and approach

Deliver the declared full experiment. Remove the automatic byte ceiling and
fraction-of-free-space budget, rather than replacing them with another invented
number or weakening the science. `OperationalEnvelope.disk_bytes` becomes nullable;
null is the production default. Finite limits remain valid only as explicitly
supplied real external quotas/user limits, including synthetic test fixtures.
The actual destination filesystem determines usable capacity.

Planning records a real free-space snapshot. Existing retained bytes are already
accounted for in that snapshot; compare additional required bytes, not total
already-written bytes, against free space. Preserve measured reservations for
future raw records/checkpoints/diagnostics/replay/export; those are cost forecasts,
not caps. Freeze reconstructs the plan with its saved snapshot and separately
checks current available space. Runtime checks actual exhaustion/quota and optional
explicit external limits. ENOSPC is LOCAL_RESOURCE_LIMIT and resumable, never an
algorithm-divergence record. No arbitrary low-free-space percentage is introduced.

This was a precise user-directed amendment; no new preference/approval gate is
needed. The previously completed pilot and immutable705MB archive remain attributed
to their original source. The resumed study gets a fresh identity and code-matched
gates, HPO, fresh pilot and protected root; no old result is silently relabelled.

## Acceptance

- Blueprint, full spec and both implementation plans prescribe no artificial cap.
- A forecast above the former default can be admitted with adequate actual space.
- Retained data are not charged twice; genuine insufficient remaining space fails
  with measured required/available bytes and an equivalent-work remedy.
- Same recorded planning snapshot reproduces design arithmetic at freeze; current
  free-space changes do not mutate the frozen scientific design.
- All mandatory CPU tests run with zero skips, portable regressions pass, and
  dependency/source/protocol identity checks remain strict.
- Execute complete calibration/HPO/pilot/precision-extension/freeze/confirmation,
  preparation-level C10 inference, all-comparator report, independent raw verifier,
  declared fresh-training replay and portable export. No smoke-only completion.
- Any remaining stop must identify an actual unresolved validity/physical/provider
  restriction, not the removed policy. Continue independent work/resume where
  possible; no stopping solely for ordinary CPU duration.

Only owned redundant temporary copies may be retired after verification. User data,
old evidence, all finite outliers and failed candidates remain. Existing RAM/thread
policies and scientific numerical/reference settings are unchanged.

Execution batching uses the existing functional implementation. Before HPO, compare
all nine methods at primary dimensions over20source updates, initial gradients,
all latest model/optimizer tensors, exact episode IDs and every noisy source-
validation task loss for microbatch1 versus16. Require CPUfloat64 rtol1e-9/atol1e-11
and measured complete-family cost improvement. The logical batch remains16; each
logical update performs exactly one Adam update. This operational choice is fixed
before the new campaign, provides no extra method/rate selection opportunities,
and uses no target observations. Smoke uses its logical batch2.

Destination admission follows the actual stage/output filesystem, including a
separately declared confirmation destination. The planner's optional
`--confirmation-output` records that original location as provenance. Freeze
checks its actual capacity, and confirmation checks the actual requested output
before any source/target generation; validated resumed bytes are deducted once.
Changing output location does not change frozen units or keys. SQLiteFULL and
wrapped ENOSPC/EDQUOT remain operational interruptions, including durable invocation
receipts, rather than corruption or failed scientific outcomes.
