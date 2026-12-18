# The FP64 Unlock: Benchmarking and Validating Tensor-Core FP64 Emulation on Consumer GPUs

A practical, measurement-first guide to NVIDIA cuBLAS's Ozaki-style FP64 emulation (colloquially the "64-bit unlock" on GeForce cards — note this is *software emulation on integer tensor cores*, not a hardware FP64 unlock), a from-scratch PyTorch implementation of the scheme, a layered validation protocol with registered failure modes, and benchmarks across six boards (five SKUs).

Everything below is our own measurement (2026-12-18, `bench.py`), with hardware named, driver versions stated, and raw JSONL in `evidence/`. An independent review of an earlier draft is archived at `review_chatgpt_2026-12-18.txt`; the text here incorporates its corrections.

## TL;DR — vendor path (no application code changes for cuBLAS-backed ops)

NVIDIA introduced opt-in FP64 fixed-point GEMM emulation (Ozaki Scheme I) in **CUDA Toolkit 13.0 Update 2**; the cuBLAS component that shipped with it is **13.1.0.3**, not "13.0.2". Two environment variables switch it on:

    export CUBLAS_EMULATE_DOUBLE_PRECISION=1
    export CUBLAS_EMULATION_STRATEGY=eager   # or: performant
    python your_fp64_workload.py

`eager` prefers emulation wherever supported; `performant` where the library anticipates a win. Neither *guarantees* every eligible op runs emulated — precision requirements and workspace availability can force fallback. Check your actual stack rather than trusting the wheel tag:

- The `+cu13x` suffix and `torch.version.cuda` do **not** pin the cuBLAS component. Early `torch 2.9.0+cu130` shipped cuBLAS 13.0.0.19, which predates the feature.
- `bench.py` probes the loaded `libcublas` and calls `cublasGetVersion` (we record e.g. 130101 → 13.1.x on torch 2.14.1+cu130; X99 runs torch 2.15.0+cu132).

Documented architectures at time of writing: compute capability 8.x, 9.0, 10.x (added in later docs), 11.0, 12.x.

On accuracy: on our *tested inputs* (dense Gaussian, well-scaled), measured relative differences vs native FP64 sit at ~1e-15 on every card — see the error contract and **Limitations** below; this is not a universal guarantee.

## What is actually dispatched (the surprise — kernel-trace evidence)

Kernel names captured with `torch.profiler` during traced re-runs (all cards, both passes; full lists in the `*_traced.jsonl` evidence files):

| cuBLAS mode | GEMM kernel actually launched |
|---|---|
| **default** (no env vars) | `cutlass_80_tensorop_d884gemm_*` — an SM80 CUTLASS2 fixed-point-style FP64 GEMM family, chosen by cuBLAS 13.1/13.4 heuristics on **all five consumer/RTX boards we tested** (5090, 5070 Ti, 3060, A2000, A2) |
| **`CUBLAS_EMULATE_DOUBLE_PRECISION=1` + `eager`** | a different, faster emulation pipeline: `cublasLt_fused_imma_dgemm_kernel_sm80` + `cublasLt_imma_emu::cutlass_unfused_epilogue_ker<16,16>` |

So on these chips with these cuBLAS versions, your "native" FP64 GEMM is *very likely already emulated* at the default dispatch — and the documented env vars do not merely "turn emulation on", they **switch to the newer fused int8/tensor-op emulation family**, which is where the 3.7–8.8× comes from. The kernel-source mapping is inferred from names and timings (closed kernels); the kernel launches themselves are directly measured. This is exactly why the guide insists: *verify the kernel name, not just the env var* — `bench.py --trace` records it for you.

Trace confirmation re-runs (20 reps, same cards, separate processes): RTX 3060 766→96 ms (8.0×), A2 2263→260 ms (8.7×, reproducing the original table within 1%), RTX A2000 814→135 ms (6.0× — new board, driver 595.11, torch 2.15.0+cu132, cuBLAS 13.4.0.1 probe). Hub traced pass on the 5090 shows the same kernel families; absolute native timings drift ~2× with serving stacks resident (see Gotchas).

## Decision table (measure your own stack — this moves under you)

Medians of 5 interleaved runs per pass (3 warm-up), `torch.mm` on N×N float64; native and emulated passes are separate processes (no env-var contamination possible); GPUs labeled by UUID last-4, never by index. ms, N→E = native→emulated.

| GPU (driver, torch, cuBLAS) | mm 1024 | mm 2048 | mm 4096 | ratio @4096 | Gram 4096 | eigvalsh 4096 |
|---|---|---|---|---|---|---|
| RTX 5090 (621.47, 2.14.1+cu130) | 1.5→3.2 ✗ | 11.7→6.4 ✓ | 83→23 ✓ | 3.7× | 3.7× ✓ | 205→205 neutral |
| RTX 5070 Ti (621.47, 2.14.1+cu130) | 3.3→3.2 ~ | 24.0→7.2 ✓ | 188→31 ✓ | 6.1× | 5.9× ✓ | 402→543 **emulated slower** |
| RTX 3060 (621.24, 2.14.1+cu130) | 13.5→6.4 ✓ | 93→19 ✓ | 721→95 ✓ | 7.6× | 7.5× ✓ | 1103→1152 neutral |
| RTX 3050 (621.24, 2.14.1+cu130) | 17.8→7.6 ✓ | 129→24 ✓ | 1022→135 ✓ | 7.6× | 7.5× ✓ | 1695→1739 neutral |
| NVIDIA A2 (595.11, 2.14.1+cu130) | 36→7.9 ✓ | 283→38 ✓ | 2263→257 ✓ | 8.8× | 8.7× ✓ | 2808→2807 neutral |

The A2 row was re-confirmed on a separate day under torch 2.15.0+cu132 / cuBLAS 13.4.0.1 with kernel traces: 2263→260 ms — within 1% of the table above. A second professional card (RTX A2000 12GB, same box, same stack): 814→135 ms (6.0×) — note its "native" default-dispatch already runs the d884 emulation kernel (see section above), which is why it starts ~2.8× faster than the A2.

Effective FP64-equivalent GEMM throughput at 4096³ (2·N³/t; *effective*, not hardware FP64 rate): 5090 1.66→5.98 TFLOPS, 5070 Ti 0.73→4.43, 3060 0.19→1.45, 3050 0.13→1.02, A2 0.061→0.535.

What the pattern says (six boards, two architecture families — Ampere and Blackwell):

- **Wins**: large, roughly square FP64 GEMMs and Gram-product workloads. On our tested Ampere parts the relative gains are larger than on consumer Blackwell (7.5–8.8× vs 3.7–6.1×).
- **Size ordering at sampled sizes**: at N=1024 native still wins on the 5090, while emulation already wins on the A2 (4.6×) and the 3060/3050 (2.1–2.3×). We only sampled 1024/2048/4096 — treat the crossover as per-card, not a law.
- **eigvalsh**: do not expect a rescue; on driver 621 emulation is neutral at p=4096 on every card and slower on the 5070 Ti (traced re-run 399→1061 ms on a busy box — the regression reproduced in direction, magnitude un-isolated from background load). Historical note (not causal): on our Dec-2025 stack the 5090's native eigvalsh at 4096 took ~12.5 s and emulation appeared to rescue it ~66×; on the Dec-2026 stack native runs 205 ms. Driver, cuSOLVER, torch dispatch, and workspace changes are all competing explanations — we cannot isolate the cause from a historical comparison. **Bench your own stack.**
- **Loses**: our tested small-batch skinny workload (200k×43×43 batched MC path) was 2–5× slower emulated.
- **JAX**: on our tested JAX/XLA configuration, setting the cuBLAS env vars produced no observed timing change (dispatch mechanism not independently established — HLO/kernel-trace inspection would be needed for a causal claim). JAX X64 native timings were already far better than torch's native path on the 5090 (67 ms at 4096 mm in our runs), so JAX lanes often don't need this at all.

## The third variable: your data's exponent distribution (fleet-verified)

The decision table above uses `randn` inputs. Whether the unlock fires is not only a function of GPU and shape — it is also a function of the **dynamic range of the input values**, because int8-limb schemes like Ozaki/d884 pay cost per significant-limb pair, and the number of significant limbs grows with the spread of exponents in your data.

Probe (see `qrng_gram_audit.py --float-input`): same 4096³ Gram, same processes, two input laws built from *real QRNG float mantissas* —

- **narrow law**: binarized ±1 (Rademacher) — every value shares one exponent;
- **wide law**: mantissas rescaled by seeded log-uniform exponents spanning 10⁻³⁰…10⁺³⁰.

| GPU | Gram narrow (ms) | Gram wide-native (ms) | Gram wide-emulated (ms) | wide ratio | randn ratio (table above) |
|---|---|---|---|---|---|
| RTX 5090 | 2.2 (62 eff. TF/s) | 192 | 213 | **0.90× ✗** | 3.7× |
| RTX 3060 | 17.2 | 720 | 748 | **0.96× ✗** | 7.6× |
| RTX A2000 | 26.3 | 814 | 835 | **0.97× ✗** | 6.0× |
| NVIDIA A2 | 48.1 | 2263 | 2283 | **0.99× ✗** | 8.8× |

Native hardware time is data-independent (A2: 2263 ms both laws). The *emulation* cost is what moves: A2 emulated went 257 ms (randn) → 2283 ms (±30 decades) — a 8.9× degradation. Whether this is limb-count growth inside the kernel or a host-side fallback to the native path once the pre-scan sees a hostile range, we cannot isolate from kernel names alone; either way the net effect is measured and consistent on all four boards, two architecture families.

Accuracy in the wide regime stayed clean on all boards (E_F ≈ 2–7e-16, both modes) — the emulation did not *break*, it just stopped being *fast*. Our DIY path, by contrast, **refuses loudly** (`AssertionError: digit out of int8 range`) rather than silently truncating — that guard is a feature of the reference implementation, keep it in yours.

**Practical rule**: normalize/rescale your FP64 operands so the whole matrix occupies a narrow exponent band before enabling emulation. Workloads that already satisfy this — binarized data, conditioned uniform floats in [0,1), physical quantities in consistent units — get the table's speedups. Raw multi-scale mixtures (geology, finance raw levels, log-domain pipelines fed back to linear domain) can lose the advantage entirely.

## Case study: QRNG fleet certification on consumer GPUs

`qrng_gram_audit.py` runs a real analysis end-to-end: cross-correlation certification of a 559-file QRNG archive (645,632 real floats — ANU vacuum, IBM QP, id Quantique Outshift, bcrypt BCryptGenRandom, plus MT19937 as a negative control). Session matrix 4096×4096 is bootstrap-filled from the real pool (labeled as such in output); an exact no-bootstrap subset (157×4096 real values) carries the accuracy lane. The certification statistic is the Gram product C = X·Xᵀ of binarized streams; flagged by max off-diagonal |corr| with z = |C|/√L against a Bonferroni threshold.

Results (4 GPUs × {native, emulated}, identical seed ⇒ bit-identical matrices):

- **Bit-safety**: E_F = E_S = **exactly 0.0** in both modes on every board (±1 products are exact in FP64; the emulation cannot perturb the statistic — that is the certification-grade guarantee). The audit statistic (max off-diag 988/4096 ⇒ corr 0.24, z = 15.4) is identical across modes and hosts.
- **True positive**: the flagged pair is the CipherStone QBERT files — a known dead channel (min-entropy 0.000) independently flagged by a completely different method (Möbius-anchor serial battery). The Gram audit catches it without any serial analysis.
- **Speed**: the narrow-law column above — this workload class runs 20–100× faster than hardware FP64 *because the default dispatch is already on the emulation kernel*, and it is the only way consumer/pro cards reach these rates.

The pitch this supports: FP64-exact certification math (correlation batteries, Gram audits, high-order moment tests) can run on $200-class cards — provided inputs stay in the narrow law, which binarized/conditioned randomness pipelines naturally do.

## DIY path (no cuBLAS 13 needed — needs whatever `torch._int_mm` supports)

Ozaki Scheme I in ~35 lines of PyTorch (`bench.py:ozaki_mm`): split each FP64 matrix into base-2^7 digit "limbs" (int8), take limb-pair products on int8 tensor cores (int32 accumulation exact within bounds), recombine in FP64. With t=7, b=8: 36 `_int_mm` calls. Measured at N=4096: 43 ms on the 5090 (1.9× over native), 209 ms on the 3060 (3.5×), 486 ms on the A2 (4.7×). Vendor kernels still beat DIY ~2×.

Compatibility caveat: `torch._int_mm` is a private, version-sensitive API. The PyTorch 2.14.1 CUDA implementation requires **M > 16 and positive K, N divisible by 8** (we pad accordingly — this is why the 43×43 MC case ran at 48); other versions/architectures may differ. "Has int8 tensor cores" (Turing+) is necessary but not sufficient.

    import torch

    def limbs(mat, t=7, b=8):            # requires 1<=t<=7 and |mat|<=0.5
        out, r = [], mat.clone()
        for _ in range(b):
            r = r * (1 << t)
            d = torch.round(r)           # digits provably in [-64,64] under preconditions
            r = r - d
            out.append(d.to(torch.int8))
        return out

    def ozaki_mm(A, B, t=7, b=8):        # guards elided: dtype/device/finite/zero; see bench.py
        ea = frexp_scale_exp(A); sa = 2.0 ** ea     # |A/s| <= 0.5 (frexp, not log2)
        eb = frexp_scale_exp(B); sb = 2.0 ** eb
        A8 = [pad(l) for l in limbs(A / sa, t, b)]
        B8 = [pad(l) for l in limbs(B / sb, t, b)]
        B8 = [l.t().contiguous().t() for l in B8]   # column-major VIEW — see gotchas
        C = torch.zeros(A.shape[0], B.shape[1], dtype=torch.float64, device=A.device)
        for i in range(1, b + 1):
            for j in range(1, b + 1):
                if i + j > b + 1: continue          # truncation: see Limitations!
                C += torch._int_mm(A8[i-1], B8[j-1]).to(torch.float64) * 2.0 ** (-t * (i + j))
        return C * (sa * sb)

`t=8` can emit digit 128 — unrepresentable in signed int8 — so `bench.py` rejects it and range-asserts every digit.

## Error contract (define the metric before trusting it)

`bench.py` reports, on seeded inputs (`torch.randn`, seed fixed in code):

- **E_F** = ‖Ĉ − C_ref‖_F / ‖C_ref‖_F — Frobenius relative error. On our tested dense Gaussian N=4096 inputs: E_F ≈ 2e-15 (vendor emulated and DIY vs native).
- **E_S** = ‖Ĉ − C_ref‖_F / (‖A‖_F·‖B‖_F) — scale-normalized error (DIY: 3.6e-17). More honest for cancellation-heavy cases since it doesn't divide by a tiny denominator.

Four claims that are often conflated — keep them separate: repeated-run reproducibility on one GPU; cross-GPU reproducibility (bitwise identity would need result-byte hashes from identical input bytes — we do *not* claim this; our rounded error metrics merely *agree* across devices); agreement with native FP64; correct rounding (not claimed at all).

## Limitations & registered failure modes

1. **Truncation is absolute-error bounded, not relative.** The i+j>b+1 cutoff discards limb pairs smaller than ~2^(−t(b+1)) × scale². If your true product is *much smaller than the operand scale* (cancellation-dominated), every retained integer product can be perfectly exact and the answer still wrong. `bench.py` ships this regression probe: A=[A₂|A₂], B=[B₂; −B₂+E] with E~2⁻³⁴ gives measured relative error **33× at b=4** and 1.3e-5 at b=8, versus 2e-15 on well-scaled Gaussians. NVIDIA's implementation uses finer-grained (row/column-wise) scaling and adaptive budgets for exactly this reason; ours is educational-grade.
2. **Whole-matrix scaling** (`sa` from one global max) destroys small entries when a matrix has large internal dynamic range. Zero matrices and non-finite entries are rejected/handled explicitly (log2-based scaling used to break on both).
3. **FP64 recombination sums are not exact** (int32→fp64 conversion is exact; the 36 weighted accumulations are not). Negligible at tested sizes; compensated summation or weight grouping would tighten it.
4. **int32 accumulation bound**: with balanced digits (≤64) and K=4096 the worst-case partial sum is 1.6e7 — safe. A conservative no-chunk bound is K·64² ≤ 2³¹−1 → **K ≤ 524,287**; don't rely on whatever a kernel does beyond that.
5. **Operand-orientation trap** (below) — presented as an orientation bug we hit plus a version-sensitive layout consideration, not as a universal kernel defect: PyTorch documents layout-dependent behavior/perf issues for `_int_mm`, and `B.t().contiguous()` *is a different operand*, so computing A·Bᵀ there is arguably expected behavior.

## Layered validation protocol (what each level does and does not prove)

The single check that found our bug, upgraded to layers (all in `bench.py`, results in every evidence JSONL):

- **C0 preconditions**: dtype/device/finite/zero/digit-range/shape checks.
- **C1 limb reconstruction**: re-sum limbs → max abs error ~6.9e-18 of scale on our runs (extraction+scaling correct).
- **C2 integer-kernel exactness**: `_int_mm` (correct column-major **view**: `B.t().contiguous().t()`) must equal an exact CPU int64 reference; the wrong layout (transposed copy) fails with **rel-err ≈ 1.41 and no shape error** on square inputs — the bug-injection demo. Note: C2 validates the integer kernels and layout, *not* the truncation or the recombination.
- **C3 truncation gap**: truncated vs untruncated recombination (see Limitations #1 — this is the level the naive "certificate" was missing).
- A native-FP64 comparison is a baseline, not ground truth; for small cases compare against exact integer/arbitrary-precision references.

Do not call this a mathematical certificate for all inputs — it is a layered correctness-validation protocol with registered failure modes.

## Gotchas (each cost us real hours)

- The column-major-**view** requirement above (view vs copy distinction).
- **CUDA enumeration can differ from nvidia-smi order.** On our 3-GPU box CUDA device 1 was the nvidia-smi index-2 card; we briefly believed "the 3050 beat the 3060." Label every result with `torch.cuda.get_device_properties(i).uuid`; pin by UUID, never by remembered index.
- Timings drift ≥2× between passes on a shared box (our 5090: 83 vs 182 ms native at 4096 depending on other residents). Interleave within a session, repeat, take medians, record telemetry (`bench.py` dumps nvidia-smi clocks/temp/power with every run); single runs can be misleading under contention and warm-up.
- Software/driver versions materially change both paths; quote torch, cuBLAS (runtime-probed), and driver in every benchmark.
- int64 matmul is not implemented in eager CUDA PyTorch — run C2's exact reference on CPU (custom kernels/torch.compile paths can do integer mm on CUDA).
- torch 2.14.1 has no `torch.backends.cuda.matmul.allow_fp64_emulation` property; env vars are the configuration method used in this guide (native cuBLAS APIs also exist).

## Does your workload need FP64 at all?

10-minute dtype-invariance control: run your simulation, cast every float tensor to float64, rerun with the same seed. If the observables you care about are unchanged under the precision bump (ours: an agent-based dynamical sim, fp32 vs fp64 occupancy histograms bit-identical for that observable), more precision will not change your results and FP64 speed is moot for it.

## Contributions proposed to Entropic-Science org repos

`contrib/` holds drafts for Qbert0G (offline fleet audit), qr-llm-evals
(Tier-0 entropy-lane integrity card), and entropic.science site content.
All are proposals only — the org repos are untouched until an explicit
yes. Presentation brief: `PRESENTATION_entropic_2026-12-18.md`.

## Reproduce

    python bench.py --out r.jsonl --iters 20 --trace          # native pass (records cuBLAS version, kernel names, telemetry)
    CUBLAS_EMULATE_DOUBLE_PRECISION=1 CUBLAS_EMULATION_STRATEGY=eager \
      python bench.py --out r.jsonl --iters 20 --trace        # emulated pass

Requires a CUDA GPU whose torch build supports `_int_mm` (Turing+ in practice) for the DIY/validation lanes. Raw evidence (`evidence/`): `hub_5090_5070ti.jsonl` + `rtx3060_3050.jsonl` + `x99_a2.jsonl` — clean timing passes for the decision table, five SKUs, drivers as tabled; `hub_trace_5090.jsonl`, `hub_trace_5070ti.jsonl`, `rtx3060_traced.jsonl`, `x99_a2_traced.jsonl`, `x99_a2000_traced.jsonl` — 20-rep confirmation passes with kernel-name traces and nvidia-smi telemetry (`*_native_out.txt` / `*_emu_out.txt` hold the profiler text). Every row is labeled with the GPU UUID, never an index. QRNG case study: `qrng_gram_*.jsonl` (narrow/binary law) and `qrng_f_*.jsonl` (wide float-stress law) per board, plus `qrng_pool.bin` — the 645,632-float real-QRNG pool (header: float32 count, then float64s) so the case study is reproducible without the source archive.

    python qrng_gram_audit.py --pool-bin evidence/qrng_pool.bin --out q.jsonl           # narrow law (binarized)
    CUBLAS_EMULATE_DOUBLE_PRECISION=1 CUBLAS_EMULATION_STRATEGY=eager \
      python qrng_gram_audit.py --pool-bin evidence/qrng_pool.bin --out q.jsonl         # narrow law, emulated
    python qrng_gram_audit.py --pool-bin evidence/qrng_pool.bin --float-input --out q.jsonl   # wide law

## Prior art & references

- K. Ozaki, T. Ogita, S. Oishi, S. M. Rump, "Error-free transformations of matrix multiplication by using fast routines of matrix multiplication and its applications", *Numerical Algorithms* 59(1):95–118, 2012. DOI 10.1007/s11075-011-9478-1 — the matrix-multiplication scheme.
- NVIDIA CUDA Toolkit 13.0 Update 2 release notes + cuBLAS 13.x documentation — opt-in fixed-point FP64 emulation (env vars above), documented compute capabilities, adaptive mantissa/row-column scaling, fallback behavior.
- RIKEN-RCCS **GEMMul8** — Ozaki-II (residue + CRT) reference implementation with CUDA and HIP backends, int8/fp8 support.
- P. Mazumder, A. Calotoiu, T. Hoefler (ETH Zurich), "FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have", arXiv:2609.37693 — unified combinatorial optimization of Ozaki-II variants; benchmarks on **B200, B300, and RTX PRO 6000 Blackwell Server Edition** (professional/datacenter Blackwell — *not* consumer GeForce), up to 83× on B300 at n=32768.
- **dl1683/matrix-numbers** — residue-engine int8 FP64 kernels for sm_120; self-reports 11–17× over native DGEMM on an RTX 5090 *Laptop* GPU, square N≥4096, cool-start measurements, sampled accuracy checks, single machine — sustained/thermal behavior unverified.
- P. Feng, "Arithmetic Tensor Geometry and the Cost of Sharing Information", arXiv:2612.21913 — cited here as *conceptual inspiration* for why coordinate-wise rank checks can miss recombination failures; its theorems concern constrained memory retrieval and do **not** certify the implementation or protocol in this repo.

## Independent review

Adversarial review of the pre-publication draft (ChatGPT, 2026-12-18): archived at `review_chatgpt_2026-12-18.txt`. Verdict "CHANGES REQUESTED — publishable after P0 remediation"; the P0 corrections (reference fixes, accuracy scoping, truncation counterexample regression, cuBLAS version probe, layered validation) are incorporated above. Reviewer did not execute the CUDA code or inspect raw JSONL; all measurements remain author-reported — rerun `bench.py` on your own hardware.

## License

MIT.
