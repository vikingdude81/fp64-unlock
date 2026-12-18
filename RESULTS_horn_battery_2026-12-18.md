# Horn substrate battery — results (2026-12-18)

Runner: `horn_substrate_battery.py` · evaluated by `merge_horn_battery.py`
Hosts: hub WSL (RTX 5090, RTX 5070 Ti) + X99 (RTX A2000 12GB, NVIDIA A2)
Bearers per host×GPU: native cuBLAS (default dispatch), emulated cuBLAS
(`CUBLAS_EMULATE_DOUBLE_PRECISION=1` + eager strategy), DIY Ozaki Scheme I
(t=7, b=8, `torch._int_mm`). Payloads: `binary` (±1 Rademacher, QRNG-bit
expanded), `randn` (O(1), full 53-bit significands), `wide` (QRNG mantissas
× 10^U(−30,30)). Gram G = YᵀY, Y 4096×4096, fp64; record = sha256 of
bytes + derived scalars.

## The record law (mantissa width decides)

| payload | distinct records across 4 GPUs × 2 cuBLAS modes |
|---|---|
| binary (1-bit significand) | **ONE** — identical sha for native, emulated AND DIY int8 on all four GPUs (9 distinct execution channels, one record) |
| randn (53-bit significand) | **TWO**, partitioned by *kernel strategy, not silicon*: every host emits `e7ccab…` in one mode and `2aac1a…` in the other |
| wide (±30 decades) | **FIVE** — native default collapses to one global record (`51f0b3…`) on all hosts, but emulated mode splits per board (`e4b4…` 5090, `e861…` A2000, `f092…` A2, `2750…` 5070 Ti) |

Reading:
1. **Zero-tax witness survives exactly where it should.** Bit-identity
   across physically distinct bearers is a property of the payload's
   significand (binary = exactly representable in every limb scheme), not
   of the bearer. When bit-identity is *possible*, three bearer families
   (HW datapath, cuBLAS Ozaki emulation, hand-rolled int8) agree to the
   bit on four GPUs.
2. **randn: provenance invisible at bit level.** The ulp-level record
   split is strategy-determined and host-invariant — the same sha pair on
   Ampere and Blackwell. Bearer changes nothing beyond the kernel law.
3. **wide: provenance leaks into the record.** Emulated mode's limb
   splitting is board-dependent (cuBLAS heuristics), so a fp64 Gram of a
   wide-range payload *identifies which GPU made it*. Certification
   consequence: for wide-range scientific data, "run it anywhere and get
   the same record" is false at the bit level — pin the strategy env or
   record the kernel, not just the host.

## Timing (median ms, 4096 Gram GEMM)

| GPU | binary native → emulated | speedup | wide emu/nat ratio |
|---|---|---|---|
| RTX 5090 | 192.0 → 37.0 | 5.2× | 0.76 |
| RTX 5070 Ti | 183.9 → 33.1 | 5.6× | 0.20 |
| RTX A2000 12GB | 814.3 → 85.9 | 9.5× | 1.00 |
| NVIDIA A2 | 2262.7 → 199.9 | 11.3× | 0.99 |

Caveat kept honest: on these boards the *default* cuBLAS path already
dispatches Ozaki-style emulation on most shapes (see README), so "native"
here means "default heuristic", not "hardware FP64". The emulated eager
strategy never loses to the default in this battery; the earlier
"emulation loses on wide inputs" result stands as a statement vs true
HW-FP64 paths on datacenter parts, not vs the consumer defaults.

## Guards
DIY Ozaki wide guard fired 8/8 (digit out of int8 range) — zero silent
corruptions. DIY-vs-cuBLAS binary sha identity 4/4.

## Verdict vs pre-registered predictions
- P1 (binary identity all bearers×hosts): **PASS** (12/12 pairs identical)
- P1 strict for randn/wide: **FAIL as strict, PASS as tolerance** —
  splits are ulp-level; scalars (trace/frob/top-8 eig) agree to ~1e-13 rel
- P2 (economic boundary): **refined** — no inversion vs default dispatch;
  speedups 5–11× everywhere, wide ratios 0.20–1.00
- P3 (provenance divergence): **PASS with the three-tier law above**
- P4 (DIY loud refusal): **PASS**
