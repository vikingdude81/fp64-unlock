# The Blackwell speed unlock: what it is, what it computes, what it unlocks for Entropic Science

2026-12-18 · companion to README.md and PRESENTATION_entropic_2026-12-18.md
All numbers are measured on our own fleet (evidence/*.jsonl, reproduce commands in README).

---

## 1. What the unlock actually is

Consumer and workstation Blackwell cards (RTX 5090, 5070 Ti) ship with FP64
hardware crippled relative to FP32 — a float64 matmul traditionally runs at a
small fraction of the card's real throughput, so serious FP64 linear algebra
was considered datacenter-only territory.

cuBLAS 13.1/13.4 changes that from the software side: it dispatches
**Ozaki-style fixed-point FP64 emulation over int8 tensor cores**
(kernels `cutlass_80_tensorop_d884gemm_*`, newer fused family
`cublasLt_fused_imma_dgemm_kernel_sm80` under the eager env vars).
The card's massive int8 tensor-core throughput does the multiply work; FP64
exactness is reassembled from the limb products. Two facts we verified by
kernel-name trace, not by docs:

- **It is already on by default on every board we tested.** The default
  strategy is "PERFORMANT" — cuBLAS itself chooses emulation when it
  predicts a win. The env-var switch is a kernel-family change, not a
  toggle. A "native baseline" must therefore be verified by kernel name.
- **The result is exact, not approximate.** For binary (±1) operands the
  Gram products are **bit-identical** between native FP64 and emulated
  FP64 on four different GPUs (5090, 3060, A2000, A2). Error contract
  E_F = E_S = 0.0 exactly on the binary lane; ~1e-16 on Gaussian data —
  at FP64's own rounding floor.

Measured at 4096³ matmul, same-session interleaved medians:

| GPU | hardware FP64 | emulated | speedup |
|---|---|---|---|
| RTX 5090 (Blackwell) | 83 ms | 23 ms | 3.7× |
| RTX 5070 Ti (Blackwell) | 188 ms | 31 ms | 6.1× |
| RTX 3060 / 3050 (Ampere) | 721 / 1022 ms | 95 / 135 ms | 7.6× |
| NVIDIA A2 (FP64-crippled pro card) | 2263 ms | 257 ms | 8.8× |

On the 5090's emulated binary Gram the effective throughput is **~62
TFLOP/s** — tensor-core territory on a $200-class card, versus 1.6 TF/s
from its hardware FP64 path.

## 2. The law that decides when it fires (fleet-verified, unpublished elsewhere)

Emulation cost is a function of **your data's exponent spread**, not just
GPU and shape:

- **Narrow exponents** (binary ±1 Rademacher bits, normalized features):
  Ozaki limb pruning collapses most limb-pairs to zero → win 3.7–8.8×.
- **Wide dynamic range** (values spanning ±30 decades): limb explosion →
  emulation *loses* to hardware FP64 on Blackwell and Ampere alike
  (0.90–0.99×). Accuracy stays clean (~1e-16) — the emulation stops being
  fast, not correct.

Practical rule: normalize operands into a narrow exponent band before
relying on the unlock. And the punchline for this community:
**entropy data is the ideal workload.** QRNG bits are exactly the
narrow-exponent, tensor-core-friendly regime where the unlock is strongest.
Certification math and the speed unlock meet at the same point.

## 3. What can now be computed on consumer cards (and wasn't practically)

All FP64-exact, all measured working on our five-card fleet:

1. **Whole-archive all-pairs independence audits.** Gram cross-correlation
   across every block of a QRNG archive with multiplicity control — the
   math that certifies two sources are independent. Our audit over the
   488-stream archive (645,632 floats) runs in milliseconds and caught a
   real dead channel: CipherStone QBERT-family pair corr=0.241, z=15.4
   Bonferroni-significant, matching an independent min-entropy flag.
2. **Full-lag spacing/structure batteries.** Autocorrelation z-scores to
   lag 2048 via Wiener–Khinchin FFT, periodogram spectral flatness against
   the white-theory constant exp(−γ)≈0.5615, per-stream. This is a
   *detector* for capture-hardware structure (refresh periodicity, clock
   harmonics, stuck bits) that byte-mean + lag-1..16 autocorr batteries
   cannot see. Across our whole archive the only autocorr failures are the
   4 dead-family files — the rest sits at white theory to 0.1%
   (median SF 0.562).
3. **Delay-embedded source geometry.** Sliding-window embedding (p up to
   4096 where shapes pay), eigen-decomposition of the state Gram,
   participation ratio and top-eigenvalue share — an "is there hidden
   state in this source?" test distinct from any mean/entropy statistic.
   Ran across the archive; streams consistent with white iid.
4. **p=4096 spectra and covariance geometry** for the metric lane (market
   delay-embedded spectra, cone-scale Ricci) — shapes that were seconds-
   per-call on previous drivers are now sub-100ms GEMM territory, and on
   FP64-starved cards (A2) the emulated path is the only practical one.
5. **Cohort-scale entropy-lane integrity checks for LLM sampling studies**
   — the Tier-0 validity gate for quantum-vs-classic sampling experiments:
   at study scale (thousands of 25KB draws), audit every draw's stream
   for life, freshness, and cross-source contamination before any
   inference claim is allowed.

## 4. What it unlocks for Entropic Science specifically

- **Certification becomes fleet-portable.** The same FP64-exact audit
  math, bit-identical verdict on every member node — no datacenter GPU
  requirement anywhere in the stack. A member with a consumer card runs
  the same certification battery and gets the *same number*.
- **Two failure modes get detectors.** Byte-mean batteries miss
  (a) *periodicity* — a source with a cadence artifact, caught by the
  full-lag z battery; (b) *shared fate* — two "independent" sources
  driven by one underlying process, caught by the all-pairs Gram audit.
  The CipherStone case shows both detectors firing independently on the
  same truth. Qbert0G's instrument checks lags 1–16 as a scale factor;
  a lag-600 refresh artifact has no detector there today. Our proposed
  `fleet_audit.py` consumes their own record_dump manifests and gates
  exit-code style for CI/pre-study use.
- **The quantum arm of qr-llm-evals gets a validity gate.** The whole
  quantum-vs-classic sampling thesis rests on stream purity; nobody
  currently audits what the cohort's draws contain. The Tier-0 card
  (drafted) closes that with pre-registered thresholds and no extra
  endpoint budget.
- **One arithmetic substrate across the three EaaS domains.** Markets
  (GEX/VEX geometry, delay-embedded return spectra), entropy sources
  (certification batteries), and LLM sampling (entropy-lane integrity)
  all run on the same FP64-exact linalg — measured bit-identical across
  five consumer/pro cards. That is the EaaS-Core claim made concrete:
  order-forging in three substrates, one trustworthy arithmetic layer,
  cheap everywhere.
- **GPU-accelerated certification beats CPU-only scale.** Their current
  stack's statistical layer is numpy/CPU; the archive-wide Gram and
  full-lag FFT batteries scale to fleet-sized archives (continuous
  Qbert0G dumps) on the emulated path.

## 5. Honest limits (say these out loud in the presentation)

- The win is GEMM/Gram-shaped. Skinny memory-bound matmuls and small
  matrices don't benefit; cuSOLVER eig/solve paths are only helped at
  large p, and on current Blackwell drivers native eig already improved —
  quote driver versions, never port our speedups by memory.
- Wide-dynamic-range float64 data must be range-normalized first or the
  unlock reverses (measured 0.90–0.99× on four boards).
- Native baselines must be verified by kernel name (`--trace`) because
  default dispatch already emulates; "no env vars" no longer means
  "hardware FP64".
- We name the kernels from trace names and timings; the kernels are
  closed-source, so the internal strategy mapping is inferred.

## Reproduce

    python bench.py --out r.jsonl --iters 20 --trace      # speed + dispatch + accuracy
    python qrng_gram_audit.py                             # bit-exactness certificate
    python qrng_spacing_battery.py                        # periodicity/flatness/geometry
    python run_fp64_battery.py                            # toolkit: full archive + fleet health
