# demos/

## jax_hlo_fp64_probe.py — do higher-level stacks inherit cuBLAS FP64 emulation?

Answers the question with a same-process A/B plus a hash. Run twice
(native vs `CUBLAS_EMULATE_DOUBLE_PRECISION=1 CUBLAS_EMULATION_STRATEGY=eager`)
and compare JSON output; results for our boards are in
`../evidence/jax_probe_2026-12-22/`.

Findings (2026-12-22, jax 0.7.2 `jax[cuda13]`, `JAX_ENABLE_X64=1`):

- **RTX 5090 (hub, WSL2):** f64 4096³ goes 80.0 ms → 46.8 ms (**1.71×**)
  with the env vars set — while the lowered HLO is **byte-identical**
  across both runs (`hlo_sha256` prefix `09f0db5cd9760079` on the
  461-char HLO):
  one `dot`, `f64`, zero conversions. JAX hands the matmul to cuBLAS, so
  the emulation is entirely below the trace layer: invisible whether it
  is active or not. Slice max-rel err 1.06e-15 under emulation (native
  run bit-identical to host reference). The 1.71× vs 3.7× for `torch.mm`
  on the same board is cublasLt heuristics choosing different algorithms
  for the two call shapes — the win is real but stack-dependent.
- **RTX A2000 12GB (X99, native Linux, driver 595.112.07):** honest
  negative — the env vars change nothing (0.4385 s → 0.4379 s,
  bit-identical results). The emulation request is ignored on this
  board, even though this study's NVIDIA A2 (Ada) on the same driver
  branch wins 8.8×. Emulation support is a per-board × per-cuBLAS
  matrix, not "CUDA 13.1 = free FP64".

Gotcha worth flagging one level up: jax ≥ 0.7 disables x64 by default —
without `JAX_ENABLE_X64=1` this probe silently computes in f32 and only
warns once. Same visibility problem class as the emulation itself.
