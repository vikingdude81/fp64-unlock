# Tier-0 card: entropy-lane integrity (qr-llm-evals)

The whole quantum-vs-classic sampling comparison rests on one quiet
assumption: **the QR arm's stream is actually alive, fresh, and independent
of everything else in the rig.** qr-llm-evals currently verifies stream
*presence* and hash-chains at job level. It does not verify what the
cohort's draws actually contain. A dead, repeating, or shared-fate stream
turns "quantum randomness changes generation metrics" into an artifact —
silently.

We have the detection machinery, validated on a real failure: a
CipherStone QBERT-family source in our archive was caught dead two
independent ways — all-pairs Gram cross-correlation (z = 15.4 after
multiplicity control) and within-stream serial structure (lag-1 z = 6.9,
spectral flatness 0.49 vs white-theory 0.5615).

## What we propose

A new Tier-0 card, `tier0_entropy_lane_integrity`, scored from the entropy
stream recorded per job (the same bytes the sampler consumed):

- **L1** autocorrelation z battery over all lags to 512, Bonferroni over the
  full cohort — catches refresh periodicity and cadence artifacts
- **L2** spectral flatness vs the white-theory constant exp(−γ) ≈ 0.5615
- **L3** all-pairs Gram across cohort draws + reference captures, with
  multiplicity control — catches shared-fate between "independent" sources
- **L4** (optional) delay-embedded geometry for long draws

Primary endpoint: `entropy_lane_pass` (all three sub-tests pass at
pre-registered thresholds). No SESOI needed — this is a validity gate, not
a comparison. `status: planned`, `selectable: false` until the PR lands.

## Why it fits the harness as designed

- Pure Tier 0: consumes the job's own recorded entropy bytes; no extra
  endpoint budget (est_tokens_per_sample = 0).
- Deterministic and cheap: numpy-only reference implementation; the
  FP64-verified GPU path (see ../..) makes the cohort-wide Gram lane
  ~4-8× cheaper on consumer GPUs — a Tier-1+ option, not a dependency.
- Thresholds pre-registered with multiplicity control (Bonferroni over the
  cohort), matching the project's no-post-hoc rule.

## Artifacts ready now

- `tier0_entropy_lane_integrity.yaml` — the card, in the repo's schema
- `task_entropy_lane_integrity.py` — reference task (numpy), passes the
  self-check on a synthetic dump (dead + periodic segments detected,
  clean segments pass)
- `../..` (fp64-unlock repo) — measurement evidence and the emulation
  certificate

Next step: open as an issue with this rationale; PR card + task once an
admin confirms placement (task under `tasks/tier0/`, card under
`cards/`).
