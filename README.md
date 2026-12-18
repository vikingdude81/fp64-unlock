# The FP64 Unlock: float64 linear algebra on consumer GPUs

A practical guide to NVIDIA's Ozaki-style FP64 emulation (the "64-bit unlock"
on GeForce cards), a from-scratch implementation that runs on any GPU with int8
tensor cores, and the one verification protocol that actually certifies it
works.

All numbers below were measured by us on 2026-12-18 with `bench.py` on five
cards across four architectures. Reproduction instructions at the bottom; raw
JSONL evidence in `evidence/`.

## TL;DR — vendor path (zero code changes)

NVIDIA cuBLAS 13.0u2+ ships Ozaki-based fixed-point FP64 emulation. If your
stack links cuBLAS 13 (e.g. torch ≥ 2.9 with cu13x wheels — we used torch
2.14.1+cu130), two env vars switch it on:

```bash
export CUBLAS_EMULATE_DOUBLE_PRECISION=1
export CUBLAS_EMULATION_STRATEGY=eager
python your_fp64_workload.py
```

Accuracy is *not* a tradeoff: measured relative error vs native FP64 is ~1e-15
on every card — bit-for-bit reproducible (2.3e-15 / 8.1e-16 identical across
five different GPUs), because the emulation is exact integer arithmetic
recombined in FP64.

## But read the decision table first

Emulation wins on **large square GEMMs** and loses or is neutral elsewhere.
Medians of 5 interleaved runs (3 warm-up), `torch.mm` on N×N (ms,
N→E = native→emulated; Gram = `Xᵀ@X` at 4096×4096):

| GPU (driver) | mm 1024² N→E | mm 2048² N→E | mm 4096² N→E | ratio @4096 | Gram 4096 | eigvalsh 4096 |
|---|---|---|---|---|---|---|
| RTX 5090 (621.47) | 1.5→3.2 ✗ | 11.7→6.4 ✓ | 83→23 ✓ | 3.7× | 3.7× ✓ | 205→205 neutral |
| RTX 5070 Ti (621.47) | 3.3→3.2 ≈ | 24.0→7.2 ✓ | 188→31 ✓ | 6.1× | 5.9× ✓ | 402→543 **emulated slower** |
| RTX 3060 (621.24) | 13.5→6.4 ✓ | 93→19 ✓ | 721→95 ✓ | 7.6× | 7.5× ✓ | 1103→1152 neutral |
| RTX 3050 (621.24) | 17.8→7.6 ✓ | 129→24 ✓ | 1022→135 ✓ | 7.6× | 7.5× ✓ | 1695→1739 neutral |
| NVIDIA A2 (595.11) | 36→7.9 ✓ | 283→38 ✓ | 2263→257 ✓ | 8.8× | 8.7× ✓ | 2808→2807 neutral |

Rules of thumb from repeated measurement:

- **Wins**: square-ish FP64 GEMMs and Gram/covariance builds — the bigger and
  more FP64-crippled the card, the bigger the win (Ampere consumer and
  A2-class pro cards: 7.5–8.8×; consumer Blackwell: 3.7–6.1×).
- **Size crossover is card-dependent**: the more crippled the native path, the
  smaller N where emulation pays. On the 5090, native still wins at N=1024; on
  the A2/3060/3050 emulation already wins ~2.2× at N=1024.
- **`eigvalsh`/`solve`**: don't expect a rescue. On driver 621 (Dec 2026) the
  env vars are neutral on every card at p=4096 and actively **slower** on the
  5070 Ti. Caveat with history: in the Dec-2025 driver state the 5090's native
  `eigvalsh` at p=4096 took ~12.5 s and emulation rescued it 66×; modern
  drivers fixed the native path (205 ms now). **Bench your own driver stack —
  the vendor's native FP64 path moves under you.**
- **Loses**: skinny/memory-bound GEMMs (Monte-Carlo path batches like
  200k×43×43 measured 2–5× *slower*).
- **JAX**: the env vars do not reach XLA — JAX timings are identical. JAX's
  native X64 sidesteps the crippled cuBLAS path anyway (67 ms at 4096² mm on
  the 5090 in our tests), so JAX lanes usually don't need the unlock at all.

## DIY path (any GPU with int8 tensor cores, no cuBLAS 13 needed)

Ozaki Scheme I in ~35 lines of PyTorch (`bench.py`, function `ozaki_mm`):
split each FP64 matrix into base-2⁷ digit "limbs" (int8), take the limb-pair
products on int8 tensor cores (int32 accumulation is *exact*), and recombine in
FP64. With t=7, b=8: 36 `_int_mm` calls. Measured at N=4096: 43 ms on the 5090
(native 83 ms, 1.9×), 209 ms on the 3060 (native 721 ms, 3.5×), 486 ms on the
A2 (native 2263 ms, 4.7×). Vendor kernels still beat DIY ~2×; use the DIY path
when you can't get cuBLAS 13, when you need the exact intermediates, or to
understand what the vendor path actually does.

```python
import torch

def limbs(mat, t=7, b=8):
    out, r, B = [], mat.clone(), 1 << t
    for _ in range(b):
        r = r * B
        d = torch.round(r)
        r = r - d
        out.append(d.to(torch.int8))
    return out

def ozaki_mm(A, B, t=7, b=8):
    ea = max(int(A.abs().max().log2().ceil().item()), 1) + 1; sa = 2.0 ** ea
    eb = max(int(B.abs().max().log2().ceil().item()), 1) + 1; sb = 2.0 ** eb
    A8 = [l.cuda() for l in limbs(A / sa, t, b)]
    B8 = [l.cuda() for l in limbs(B / sb, t, b)]
    B8 = [l.t().contiguous().t() for l in B8]   # column-major VIEW (see below)
    C = torch.zeros(A.shape[0], B.shape[1], dtype=torch.float64, device=A.device)
    for i in range(1, b + 1):
        for j in range(1, b + 1):
            if i + j > b + 1: continue          # truncate low-order pairs
            C += torch._int_mm(A8[i-1], B8[j-1]).to(torch.float64) * 2.0 ** (-t * (i + j))
    return C * (sa * sb)
```

Accuracy: relative error ~2e-15 vs native FP64 — FP64-exact for practical
purposes, on every card we ran.

## The certificate protocol (the part everyone skips)

Here is the failure mode that costs hours, and why naive checking misses it.

`torch._int_mm(A, B)` expects B as a **column-major view**:
`B.t().contiguous().t()`. If you pass a transposed *copy*
(`B.t().contiguous()`) the kernel silently computes A@Bᵀ. For square matrices
there is **no shape error, no rank error, no NaN** — just a relative error of
~1.4 buried inside an otherwise plausible result. We hit this; it cost hours.

Why no coordinate-wise test can catch this: recoverability theory for
digit-sliced arithmetic (Feng, arXiv:2612.21913) shows accuracy is governed by
*geometric* conditions on the limb widths — recovery can break **even where
every per-coordinate rank test passes**. The operational form of that theorem
for this bug: **check one limb pair exactly**.

```python
exact = (a8.cpu().long() @ b8.cpu().long()).cuda()  # exact int (int64 mm unsupported on CUDA)
assert torch.equal(torch._int_mm(a8, b8.t().contiguous().t()), exact)  # must be True
```

`bench.py` runs this certificate on every pass and ships the deliberate
bug-injection demo, so you can watch a green shape check sit on top of a
broken product (`wrong_layout_rel_err ≈ 1.4`, `wrong_layout_shape_error: False`).

Full pass criterion: limb-pair int8→int32 exactness, then recombined
`ozaki_mm(A,B)` vs `torch.mm(A,B)` relative error ≤ ~1e-14.

## Gotchas (each cost us real hours)

- The `_int_mm` column-major-view trap above.
- **Multi-GPU index order is not stable, and CUDA order can differ from
  `nvidia-smi` order.** On one of our boxes CUDA device 1 was the nvidia-smi
  index-2 card. We were briefly convinced "the 3050 beat the 3060" until we
  started labelling results with `torch.cuda.get_device_properties(0).uuid` —
  do that, always. Pin by UUID/free-memory, never by remembered index.
- Timings drift **2×+ between runs** on a busy box (our 5090: 83 vs 182 ms
  native at 4096² depending on other residents). Interleave native and
  emulated passes in the same session, repeat, take medians — single runs
  fabricate fictional speedups (warm-up artifacts faked a "5.5× MC win" for us
  once; the real answer was zero).
- Driver versions materially change both native *and* emulated paths (see the
  eigvalsh history above). Quote driver versions in your benchmarks.
- int64 matmul is not implemented on CUDA — run the certificate's exact
  reference on CPU.
- `torch.backends.cuda.matmul.allow_fp64_emulation` does not exist in torch
  2.14; env vars only.

## Does your workload need this at all?

10-minute dtype-invariance control: run your simulation once, then cast every
floating tensor to float64 and rerun with the same seed. If outputs are
bit-identical (ours: an agent-based dynamical sim, fp32 == fp64 occupancy
histograms), more precision will not change your results and FP64 speed is
moot. Only after that test fails does the unlock matter.

## Reproduce

```bash
python bench.py --out r.jsonl                                # native pass
CUBLAS_EMULATE_DOUBLE_PRECISION=1 CUBLAS_EMULATION_STRATEGY=eager \
  python bench.py --out r.jsonl                              # emulated pass
```

Requires a CUDA GPU with int8 tensor cores (Turing or newer) and a torch cu13x
wheel for the vendor path (DIY path works on any cu12x+ torch). Raw evidence
from our five cards: `evidence/*.jsonl` (torch 2.14.1+cu130, drivers above,
2026-12-18).

## Prior art & references

- Ozaki, K. "An O(n^{5/3}) algorithm for multiplication of large integers..."
  RIMS Kôkyûroku 2012 — the scheme.
- NVIDIA cuBLAS 13.x release docs — fixed-point FP64 emulation
  (`CUBLAS_EMULATE_DOUBLE_PRECISION`), supported sm_8x–sm_12x.
- RIKEN-RCCS **GEMMul8** (Ozaki-II on cuBLASLt) — reference HPC implementation.
- ETH Zürich Ozaki-II unified-optimization work (arXiv) — published consumer
  Blackwell benchmarks; the wave this guide rode.
- `dl1683/matrix-numbers` — residue-engine int8 FP64 kernels for sm_120
  (11–17× reported).
- Feng, "Arithmetic Tensor Geometry" companion, arXiv:2612.21913 —
  recoverability bound for digit-sliced arithmetic; the theory form of why
  coordinate-rank checks cannot certify limb recombination.

## License

MIT.
