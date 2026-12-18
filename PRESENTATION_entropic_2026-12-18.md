# FP64 Unlock × QRNG × Entropic Science — presentation brief
2026-12-18 · for Alcy / Entropic-Science Discord

## One-paragraph story

We benchmarked and validated cuBLAS tensor-core FP64 emulation (Ozaki-style
int8) on five consumer GPUs, found the variable nobody publishes — the win
is a function of your data's exponent distribution — then turned the same
linalg into a **certification** tool for QRNG fleets: stream-independence
Gram products are bit-identical native vs emulated across four GPUs, and
the audit caught a real dead channel. Everything is public with reproduce
commands.

## 1. The repo (published)

**github.com/vikingdude81/fp64-unlock** — "The FP64 Unlock: Benchmarking
and Validating Tensor-Core FP64 Emulation on Consumer GPUs"

- Headline finding: default cuBLAS 13.1/13.4 **already dispatches**
  `cutlass_80_tensorop_d884gemm` emulation on every board tested; the
  env-var switch is a kernel-family change, not an on/off toggle.
- Speed: 3.7–8.8× emulation wins at 4096³ (5090: 83→23 ms; A2: 2263→257 ms).
- **The third variable (fleet-verified, unpublished anywhere else):**
  binary ±1 / narrow-exponent data → Ozaki limb pruning → big win.
  Wide ±30-decade data → limb explosion → emulation loses to hardware
  FP64 on Ampere *and* Blackwell (0.90–0.99×). Accuracy ~1e-16 either way.
  Practical rule: normalize operands into a narrow exponent band first.
- Survived an adversarial external review; all P0 items remediated
  (runtime cuBLAS verification, regression counterexample test, citation
  corrections, honest kernel-name caveats).

## 2. QRNG certification case study (in-repo evidence)

- **Bit-exactness certificate:** Gram products over Rademacher QRNG bits
  are bit-identical native vs emulated FP64 on RTX 5090, 3060, A2000, A2.
  Certification math no longer depends on which GPU a fleet node owns.
- **True positive, two independent detectors:**
  - all-pairs Gram audit: CipherStone QBERT-family pair corr=0.241, z=15.4
    (Bonferroni-corrected) — matches the dead channel flagged earlier by
    the Mobius min-entropy anchor
  - spacing battery: same family, lag-1 z=6.9, SF=0.49 vs white-theory
    constant exp(−γ)≈0.5615
- Archive-wide spacing (488 streams): the **only** autocorrelation
  failures in the whole archive are the 4 cipherstone_qbert_raw files;
  median spectral flatness 0.562 = white theory to 0.1%.

## 3. Toolkit integration (pushed to qrng-analysis-toolkit)

New lane: `run_fp64_battery.py` + `measures/fp64_cert.py`
- spacing battery + Gram cross-audit + `qrng-fleet` health_score schema
- GPU-optional; emulation switch verified **bit-identical** on the full
  archive (max per-stream drift native vs emulated = 0.0)
- fleet_health output: cipherstone_qbert_raw scores 0.54 (4/5 autocorr
  fails), every other source family 1.0 — transparent deductions, CI-ready

## 4. Concrete builds for the org (drafted, awaiting go-ahead — org repos are read-only until yes)

- **A) Qbert0G `fleet_audit.py`** (`contrib/qbert0g_fleet_audit/`):
  offline audit consuming their own `record_dump.py` manifests —
  full-lag autocorr battery (their instrument only checks lags 1–16),
  spectral flatness vs white theory, all-pairs Gram with multiplicity
  control (offline analogue of the live CoherenceMonitor), delay-embedded
  geometry. Self-checked on a synthetic dump: dead + periodic segments
  detected, exit-code gate fits CI/pre-study.
- **C) qr-llm-evals Tier-0 card `tier0_entropy_lane_integrity`**
  (`contrib/qr-llm-evals/`): validity gate on the entropy bytes each job
  consumed — the QR arm's whole thesis rests on stream purity; card in
  their schema (status: planned, selectable: false, est_tokens=0).
- **D) Site entries** (`contrib/site/`): fp64-unlock project entry +
  blog post "Certification, not benchmarks" tying QRNG cert math to the
  EaaS three-substrates frame (markets / entropy sources / LLM sampling
  on one FP64-exact linalg substrate).

## 5. The pitch in one line

Certification math that is the same number on every machine — including
$200 consumer cards — plus the two detectors (periodicity, shared fate)
that byte-mean batteries can't see.

## Reproduce

```
git clone https://github.com/vikingdude81/fp64-unlock
python bench.py                      # speed + kernel dispatch + accuracy
python qrng_gram_audit.py            # bit-exactness certificate
python qrng_spacing_battery.py       # periodicity/flatness/geometry
# toolkit lane:
python run_fp64_battery.py           # full archive battery + fleet health
```
