"""JAX-side FP64 probe: what does JAX actually lower float64 matmul to?

Companion demo for the fp64-unlock study (Entropic-Science/knowledge-base
issue on emulated-FP64 visibility in higher-level stacks). Run twice —
native and with cuBLAS emulation env vars set — and diff the numbers:
the HLO is identical because the emulation lives below JAX, in cuBLAS.

Usage:
    python jax_hlo_fp64_probe.py [--tag native] [--n 4096] [--reps 5]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


def timeit(fn, reps: int) -> float:
    fn()  # warmup / compile
    jax.block_until_ready(fn())
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        jax.block_until_ready(out)
        times.append(time.perf_counter() - t0)
    times.sort()
    return times[len(times) // 2]


def hlo_facts(lowered) -> dict[str, Any]:
    text = lowered.as_text()
    return {
        "dot_general_ops": text.count("dot-general"),
        "f64_present": "f64" in text,
        "f32_present": "f32" in text,
        "convert_ops": text.count("convert"),
        "reduce_precision_ops": text.count("reduce-precision"),
        "any_sbf16_or_tf32": ("sbf16" in text) or ("tf32" in text),
        "hlo_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        "hlo_chars": len(text),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="native")
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()

    print("backend devices:", jax.devices())
    rng = np.random.default_rng(20261222)
    a64 = jax.device_put(jnp.asarray(rng.standard_normal((args.n, args.n)), dtype=jnp.float64))
    b64 = jax.device_put(jnp.asarray(rng.standard_normal((args.n, args.n)), dtype=jnp.float64))

    mm64 = jax.jit(lambda a, b: a @ b)
    t64 = timeit(lambda: mm64(a64, b64), args.reps)

    lowered_hlo = mm64.lower(a64, b64)
    facts64 = hlo_facts(lowered_hlo)

    a32 = jax.device_put(jnp.asarray(np.float32(a64)))
    b32 = jax.device_put(jnp.asarray(np.float32(b64)))
    t32 = timeit(lambda: mm64(a32, b32), args.reps)

    # accuracy vs a float64 host reference on a small slice
    ref = np.asarray(a64[:64, :256]) @ np.asarray(b64[:256, :64])
    got = np.asarray(mm64(a64[:64, :256], b64[:256, :64]))
    rel = np.max(np.abs(got - ref)) / np.max(np.abs(ref))

    out = {
        "tag": args.tag,
        "env": {
            k: os.environ.get(k)
            for k in ("CUBLAS_EMULATE_DOUBLE_PRECISION", "CUBLAS_EMULATION_STRATEGY")
        },
        "jax_version": jax.__version__,
        "n": args.n,
        "f64_median_s": t64,
        "f32_median_s": t32,
        "f64_over_f32": t64 / t32,
        "f64_hlo": facts64,
        "max_rel_err_slice": float(rel),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
