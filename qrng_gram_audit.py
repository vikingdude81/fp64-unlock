#!/usr/bin/env python3
"""QRNG fleet cross-correlation audit as a Gram product, native vs emulated FP64.

Story: pairwise independence certification across a QRNG fleet (the
distributed-beacon direction) is C = X X^T where rows of X are binarized
streams. At session scale this is a large FP64 GEMM; the cuBLAS emulation
switch is the speed lever. Error contract identical to bench.py.

Real data: qrng-analysis-toolkit streams (binarized >=0.5 -> +/-1 Rademacher).
Audit scale: streams shorter than L are bootstrap-resampled WITH REPLACEMENT
from the pooled real values to fill an N x L session matrix (labeled in output
as bootstrap; the 157x4096 exact-subset pass carries no bootstrap at all).

Run twice (separate processes): plain, then
CUBLAS_EMULATE_DOUBLE_PRECISION=1 CUBLAS_EMULATION_STRATEGY=eager
"""
import argparse, glob, json, os, sys, time

import torch


def load_pool(streams_dir, pool_bin=None):
    if pool_bin:
        import struct
        with open(pool_bin, "rb") as fh:
            n = struct.unpack("<I", fh.read(4))[0]
            return list(struct.unpack("<%dd" % n, fh.read(8 * n)))
    vals = []
    for f in sorted(glob.glob(os.path.join(streams_dir, "*.json"))):
        try:
            with open(f) as fh:
                d = json.load(fh)
            fl = d.get("floats") or []
            vals.extend(fl)
        except Exception:
            continue
    return vals


def frexp_scale_exp(t):
    if t.numel() == 0:
        return 0
    m = t.abs().max().item()
    if m == 0 or not (m == m and m != float("inf")):
        return 0
    import math
    _, e = math.frexp(m)
    return e


def limbs(mat, t=7, b=8):
    out, r = [], mat.clone()
    for _ in range(b):
        r = r * (1 << t)
        d = torch.round(r)
        assert d.abs().max().item() <= (1 << (t - 1)), "digit out of int8 range"
        r = r - d
        out.append(d.to(torch.int8))
    return out


def ozaki_mm(A, B, t=7, b=8):
    ea = frexp_scale_exp(A); sa = 2.0 ** ea
    eb = frexp_scale_exp(B); sb = 2.0 ** eb
    A8 = limbs(A / sa, t, b)
    B8 = limbs(B / sb, t, b)
    B8 = [l.t().contiguous().t() for l in B8]
    M, K = A.shape[0], A.shape[1]
    C = torch.zeros(M, B.shape[1], dtype=torch.float64, device=A.device)
    Cpu = torch.zeros(M, B.shape[1], dtype=torch.int64)
    for i in range(1, b + 1):
        for j in range(1, b + 1):
            if i + j > b + 1:
                continue
            C += torch._int_mm(A8[i - 1], B8[j - 1]).to(torch.float64) * 2.0 ** (-t * (i + j))
    return C * (sa * sb)


def median(vals):
    vals = sorted(vals)
    n = len(vals)
    return vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])


def timed(fn, iters, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams-dir", default="/mnt/c/Users/akbon/qrng-analysis-toolkit/qrng_streams")
    ap.add_argument("--pool-bin", default=None, help="pre-exported pool binary (skips JSON scan)")
    ap.add_argument("--float-input", action="store_true",
                    help="use raw QRNG floats in [0,1) as matrix entries instead of binarized +/-1 "
                         "(makes the accuracy lane non-vacuous: products of mantissas stress FP64)")
    ap.add_argument("--n-streams", type=int, default=4096)
    ap.add_argument("--length", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--out", default="qrng_gram.jsonl")
    args = ap.parse_args()

    mode = "emulated" if os.environ.get("CUBLAS_EMULATE_DOUBLE_PRECISION") == "1" else "native"

    pool = load_pool(args.streams_dir, args.pool_bin)
    if len(pool) < 1000:
        print("too few stream floats", file=sys.stderr); sys.exit(2)

    dev = torch.device("cuda")
    torch.manual_seed(args.seed)
    pool_t = torch.tensor(pool, dtype=torch.float64)
    idx = torch.randint(0, len(pool_t), (args.n_streams, args.length))
    raw = pool_t[idx].to(dev)
    if args.float_input:
        # mantissas from real QRNG floats, exponents synthetic (seeded, +/-30
        # decades) to give the FP64 product real dynamic range -- this is the
        # lane where a broken emulation would actually show up.
        g = torch.empty(args.n_streams, args.length, dtype=torch.float64)
        g.uniform_(-30.0, 30.0)
        g = torch.pow(10.0, g.round())
        X = (raw - 0.5) * 2.0 * g.to(dev)
    else:
        X = torch.where(raw >= 0.5, 1.0, -1.0)          # Rademacher binarization

    # real-only subset (no bootstrap): first k full real streams stacked exactly
    k_exact = len(pool) // args.length
    Xe = None
    if k_exact >= 8:
        flat = torch.tensor(pool[: k_exact * args.length], dtype=torch.float64).to(dev)
        if args.float_input:
            ge = torch.empty(k_exact, args.length, dtype=torch.float64)
            ge.uniform_(-30.0, 30.0)
            Xe = (flat.view(k_exact, args.length) - 0.5) * 2.0 * torch.pow(10.0, ge.round()).to(dev)
        else:
            Xe = torch.where(flat.view(k_exact, args.length) >= 0.5, 1.0, -1.0)

    out = {
        "mode": mode, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "seed": args.seed, "n_streams": args.n_streams, "length": args.length,
        "pool_floats": len(pool), "exact_subset_rows": k_exact,
        "input_mode": "float-stress" if args.float_input else "binary",
        "note": ("float-stress lane: real QRNG mantissas x seeded synthetic exponents; "
                 "accuracy lane is the point, z_ref is uninterpretable"
                 if args.float_input else
                 "X is bootstrap-filled from real QRNG pool at session scale; exact_subset carries no bootstrap"),
    }

    # timing: Gram at session scale
    med = timed(lambda: torch.mm(X, X.t()), args.iters)
    out["gram_median_ms"] = med
    out["tflops_eff"] = 2 * args.n_streams * args.length * args.n_streams / (med * 1e-3) / 1e12

    # accuracy vs CPU float64 reference (exact_subset, small)
    if Xe is not None:
        ref = torch.mm(Xe.cpu(), Xe.cpu().t())
        got = torch.mm(Xe, Xe.t()).cpu()
        out["E_F_exact"] = float((got - ref).norm() / ref.norm())
        out["E_S_exact"] = float((got - ref).norm() / (Xe.cpu().norm() ** 2))

    # DIY Ozaki on the exact subset (rows zero-padded so M is divisible by 8).
    # Gram = Xd @ Xd^T: pass B = Xd.t() (a K x N view); the column-major
    # contiguous-view trick is applied INSIDE ozaki_mm on the limbs.
    # Non-fatal: timing/accuracy lanes above are already recorded.
    try:
        if Xe is not None and Xe.shape[1] == args.length:
            k = Xe.shape[0]
            kp = ((k + 7) // 8) * 8
            Xd = torch.zeros(kp, args.length, dtype=torch.float64, device=dev)
            Xd[:k] = Xe
            t0 = time.perf_counter()
            got_d = ozaki_mm(Xd, Xd.t())[:k, :k]
            torch.cuda.synchronize()
            out["diy_ms_exact"] = (time.perf_counter() - t0) * 1e3
            if "E_F_exact" in out:
                out["E_F_diy"] = float((got_d.cpu() - ref).norm() / ref.norm())
    except Exception as e:
        out["diy_error"] = f"{type(e).__name__}: {e}"

    # audit statistic: max off-diagonal |corr| / sqrt(N) z-score (same in both modes by construction)
    if Xe is not None:
        C = torch.mm(Xe, Xe.t()).cpu()
        n = C.shape[0]
        off = (C - torch.diag(torch.diag(C))).abs().max().item()
        out["max_offdiag_abs"] = off
        # z normalized by SESSION LENGTH L (variance of a ±1 inner product
        # of length L is L), not by row count.
        out["z_ref"] = off / (args.length ** 0.5)

    print(json.dumps(out, indent=2))
    with open(args.out, "a") as fh:
        fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
