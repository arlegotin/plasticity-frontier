# Nonlinear storage-index recovery amendment

The scientific contract remains the full nonlinear V1 design. This amendment
repairs a measured campaign-storage defect while continuing to actual results.
It introduces no storage cap and no smaller scientific design.

The frozen actual-storage campaign (`827d6a82…`, source `cf9367c`) was interrupted
after 18 complete preparations, 101376 loss rows and zero failed method terminals.
Its remaining 2258432 scheduled loss outcomes are explicitly NOT_RUN. Its frozen
protocol, protected root, source, checkpoints, raw records and paid cost receipts
are retained. No protected risk values, rankings or intervals were inspected.
It receives no complete-family inference.

Evidence: a read/index probe over sealed hard-link snapshots measured 2.516s for
5675 records from one preparation and 42.240s for 85125 records from fifteen.
The runner rebuilds a temporary SQLite index and revalidates all prior records
repeatedly for each preparation. Pilot evaluation used separate stores and did
not expose that quadratic campaign cost. Logical storage scans also repeat even
when no external storage quota exists; their clock starts before the walk.

The chosen repair uses the existing SQLite session convention across the complete
campaign, adds an ephemeral preparation-to-block index, and lets
`EvidenceStore.iter_rows(preparation=j)` validate and yield only that preparation.
The unfiltered reader remains the complete evidence reader. All journals are
validated when a session opens, new units are checked on commit, and complete
analysis/independent verification still validates the entire frozen family.
The temporary index is rebuilt from immutable records on resume; it is never an
alternative source of scientific truth.

Live peak-RSS and actual destination free-space checks continue on every guard.
With disk_bytes=null, logical byte totals are measured initially and when forced
for phase/final accounting, rather than by repeated whole-tree walks. Explicit
external quotas keep periodic logical scans, scheduled from the end of a scan.
The returned telemetry records the measurement cadence honestly.

Alternatives considered: retain the current quadratic executor (avoidable days of
verification overhead); silently patch the frozen run (breaks source identity and
provenance); or repair and freeze a distinct campaign. The last approach is the
agent's operational choice under the user's instruction to fix and continue.

The new study is `nonlinear_v1_indexed_20261104`, in separate indexed-20261104 run
and protocol namespaces. Commit the repaired scientific code, rerun matching CPU,
historical, mechanism, smoke, batching, calibration, HPO and diagnostic gates, then
run a new scoped variance pilot and compute J/T under the unchanged rules. Freeze
a fresh system-random protected root. No protected unit from the interrupted
campaign is reused or selected for the new primary analysis.

Models, noisy source/validation access, task law, d8/m32/n16/P320/K5, eleven methods,
ten contrasts, 2% margin, preparation-level Bonferroni Student inference, precision
rules and all baselines retain their definitions. Development roots remain the
published source-only roots; a new selection hash/study scopes a fresh pilot.

Acceptance adds bounded preparation reads, mixed-preparation blocks, full-reader
corruption/duplicate checks, index rebuild/resume/atomic interruption, a single
campaign session, no repeated nullable-policy tree scan, and slow-scan scheduling
tests. Demonstrate source-state/prediction equivalence and actual index/read costs
at multiple campaign prefixes before the next protection. All mandatory CPU tests
must run with zero skips. Required primary execution, analysis, replay and portable
publication remain the completion goal; this repair is not a final handoff.
