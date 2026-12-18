# What the FP64 unlock does (and does not) update: Gabriel's Horn / bearer frame, and the submitted LGI work

2026-12-18 · cross-lane memo

> **Naming disambiguation:** this memo is about the *bearer-theory* use of
> Gabriel's Horn (the horn as bearer metaphor, Bearer Theory 2.0 draft).
> The entropic.science project page "Gabriel's Horn"
> (https://entropic.science/labs/projects/gabriels-horn) is a *different*
> artifact: an entropy-scheduled sampling logits processor, code at
> `E:\horn-experiment` (vikingdude81/horn-experiment). Both are updated by
> this line of work; see the addendum for the sampler-side numbers.

## 1. Gabriel's Horn / bearer theory — YES, this is the cleanest witness we have

The L4/L3 wall claim: **the bearer is not the thing changed.** Until now our
strongest supports were philosophical plus the FTTF probe split (P2 PASS:
function-level claims survived; P1 FAIL: *provenance* did not migrate
across substrates). The FP64 unlock adds a hard empirical case with the
rarest property — **zero tax in output space**:

- Two physically distinct bearer configurations — hardware FP64 CUDA-core
  datapath vs int8 tensor cores + Ozaki limb recombination — produce
  **bit-identical** Gram records across four GPUs (E_F = E_S = 0.0 exactly
  on binary operands). The computation is the same *record*; the bearer
  underneath is a different machine in every physical sense (different
  kernels, different arithmetic primitives, different cost curves).
- The presence/existence tax is exactly zero **where the invariant is
  preserved** (exact integer limb algebra). That is the regulation
  statement, now with a measured zero: bearer swap taxes a computation only
  to the extent the identity-preserving structure fails to migrate.
- Provenance still does not migrate: kernel-family, limb geometry, and cost
  profile differ between the two bearers while the record is identical.
  This is the *same split* as Bearer×FTTF P2 PASS / P1 FAIL — record-
  portable, provenance-portable-nowhere — and it is why our evidence files
  log cuBLAS version + kernel names alongside every number. State-matched
  (records equal), history-bearing (provenances unequal): the two analyses
  separate cleanly on a real artifact instead of a thought experiment.
- The horn's edge, measured: past the limb-range guard, **accuracy never
  broke** (E_F ~1e-16 even at ±30-decade spread) — what collapsed was
  *speed* (0.90–0.99×). The substrate-substitution boundary we found is
  economic, not semantic. The bearer can be forced to yield the truth it
  was not built for, at native cost; it never yields a different truth
  inside the measured regimes. DIY lane's loud `digit out of int8 range`
  refusal is the bearer's own guard announcing the boundary — a feature we
  kept for exactly this reason.

So: no retraction, no amendment needed in the bearer theory draft — this
is a positive witness to cite (bit-identity certificate + guard
asymmetry), ideally as a short "measured zero-tax case" subsection.

## 2. LGI (motion-lgi, submitted/public) — NO claim changes; YES scale and a citation

What the submitted lane shows (15-seed pre-reg, AUDIT, REPLICATION_REPORT):
M3 grown-flow ΔNLL +0.05 load-bearing 15/15; retrofit M2b ≈ 1/7 magnitude,
inverted; ξ thermostat-friction surviving pad-free; C-series tax→crutch→
internalized; weight rel-dist ~5.8%/24L vs function rel-dist 0.27–0.86
peak L10–13; state-matched null control as standing gate.

What the FP64 unlock changes for it:

- **Nothing in the claim set.** The reported numbers came from the same
  float64 linalg; bit-identity means re-running the analysis lanes on any
  of the five fleet boards (or under emulation) reproduces them exactly.
  Host-invariance of the *analysis* linalg is now a certified property,
  not an assumption — same lesson as the X99 hub/4070Ti replication
  (176,000 comparisons, 0 mismatches).
- **What it scales up:** the measurement side of "measuring space" — Gram
  and eigendecomposition of metric/delay-embedded tensors — is 3.7–8.8×
  faster at p≥2048 and practical where it wasn't (p=4096 spectra in
  sub-100 ms GEMM territory on consumer Blackwell; only practical lane on
  FP64-crippled A2). Cone-scale tensors and fleet-wide source geometry
  sweeps become cheap. QRNG delay-embedding (p=256→4096) is the same
  measurement family run on entropy sources instead of return streams.
- **Explicit non-applicability boundary:** LGI's *training* lanes are
  bf16 — the unlock is FP64-cuBLAS only and must not be presented as
  touching trained-flow results. The dtype-invariance control we already
  ran (FourD engine, fp32→fp64 bit-identical observables) is the standing
  evidence that those lanes are not numerics-bottlenecked anyway.

Suggested action (pending user go-ahead, since the repo is submitted):
one methodology footnote in motion-lgi README/notes — "all float64
analysis linalg verified bit-identical across hosts and under cuBLAS FP64
emulation (fp64-unlock certificate, 2026-12-18)" — plus the cite in the
bearer theory 2.0 draft. No edits made yet.

## Addendum (same day) — formal horn substrate battery results

The pre-registered battery (`horn_substrate_battery.py` +
`RESULTS_horn_battery_2026-12-18.md`) sharpens §1 into a three-tier
**record law by mantissa width**, 4 GPUs × 2 cuBLAS modes × DIY int8:

- **binary (1-bit significands): ONE record everywhere.** 9 physically
  distinct execution channels, one bit-identical Gram sha. The zero-tax
  witness, formally confirmed (P1 PASS, 12/12 pairs).
- **randn (full 53-bit significands): TWO records, partitioned by kernel
  strategy, host-invariant.** Every GPU emits the same sha pair
  {native-default, emulated-eager}. Provenance is invisible at bit level
  once payload significands exceed limb exactness — bearer-neutral ulp law.
- **wide (±30 decades): FIVE records.** Native default still collapses to
  one global record, but emulated mode's limb geometry is board-dependent:
  the record *identifies the GPU*. For wide-range scientific payloads,
  pin the emulation strategy (or log the kernel) — bit-level
  host-invariance is not free.

§1's "presence tax zero" claim now has its exact domain: mantissa-exact
payloads. §1's "economic not semantic boundary" claim survives with a
correction: against consumer-default cuBLAS (which already emulates), the
eager strategy never lost (5.2–11.3× speedups on binary Gram, wide ratios
0.20–1.00); the inversion finding applies to true HW-FP64 datacenter paths.

Sampler-side (site project) numbers, same numerics frame
(`E:\horn-experiment\probes\numerics_entropy_probe.py`): the Horn
controller's own fp32 entropy measurement is safe (|dH| ≤ 3.3e-6 nats,
0/200 sampled-token flips vs fp64), but **fp16 logit storage flips the
sampled token at 15.5% of steps vs an fp64 reference at identical random
draws** (V=151,932) — precision noise alone rewrites a 4096-token
trajectory. That constant is the mechanical-gate anchor for the blinded
QRNG/PRNG user study.

## 3. One-line synthesis for the presentation

The same fact — a computation carried by two different machines producing
one bit-identical record — is simultaneously: the bearer theory's
cleanest zero-tax witness, the certification guarantee the QRNG fleet
needs, and the gauge invariance LGI implicitly assumed. Markets, entropy
sources, LLM sampling: three substrates, one arithmetic layer whose
verdicts do not move when the hardware does.
