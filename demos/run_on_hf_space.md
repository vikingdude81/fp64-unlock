# Running the probe on a Hugging Face Space GPU (one-shot)

Purpose: add a 6000-class row (RTX 6000 Ada / RTX PRO 6000 Blackwell) to
the per-board support matrix without installing anything permanently on
the Space. Tested shape of the procedure on the `gcpu-qwen4` Space lane
(RTX PRO 6000 Blackwell, 96 GB); run when the Space is up and the
serving job is idle, then pause the Space again ($/hr metered).

Caveats before claiming a row:

- cuBLAS FP64 emulation is a CUDA feature. AMD (ROCm) has no equivalent
  switch — an RX 6000-class card cannot carry this claim at all, only a
  negative "N/A (no cuBLAS)" note.
- The Space image's CUDA/driver combination is whatever the base image
  ships; record the runtime-probed cuBLAS version like everywhere else
  (`ctypes` load + `cublasGetVersion`, or the version printed by the
  probe) — wheel tags lie.
- Don't disturb a Space's production venv: use a throwaway venv under
  `/tmp` and delete it after.

From the Space's terminal (or `huggingface_hub` `space_run` exec if
enabled):

```bash
mkdir -p /tmp/jaxprobe && cd /tmp/jaxprobe
# fetch the probe (repo is public)
curl -sOL https://raw.githubusercontent.com/vikingdude81/fp64-unlock/master/demos/jax_hlo_fp64_probe.py
python3 -m venv .venv
.venv/bin/pip install -q "jax[cuda12]==0.7.*" numpy   # or cuda13 if the image ships CUDA 13
nvidia-smi -L
JAX_ENABLE_X64=1 .venv/bin/python jax_hlo_fp64_probe.py --tag space_native > native.json
JAX_ENABLE_X64=1 CUBLAS_EMULATE_DOUBLE_PRECISION=1 CUBLAS_EMULATION_STRATEGY=eager \
  .venv/bin/python jax_hlo_fp64_probe.py --tag space_emulated > emulated.json
# then: copy native.json + emulated.json to the Space's persistent storage
# (/data survives rebuilds; /workspace does not) or fetch via the HF Hub
# API, diff the hlo_sha256 fields, and rm -rf /tmp/jaxprobe
```

Expected readings to sanity-check before believing the row:

- `hlo_sha256` must match between the two runs (proves both went through
  the same JAX path).
- Without `JAX_ENABLE_X64=1` the probe silently computes f32 — if the
  f64/f32 ratio is ~1, that is the cause, not the board.
- A2 (Ada, driver 595.11) already wins 8.8x via torch, so a positive Ada
  row would corroborate "Ada and newer pro cards benefit"; Blackwell
  GeForce already confirmed through JAX (1.71x on 5090).
