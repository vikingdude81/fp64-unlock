# fp64_unlock_bench.py — reproduction harness for the FP64-unlock guide.
# Run twice per box: once plain (native), once with
#   CUBLAS_EMULATE_DOUBLE_PRECISION=1 CUBLAS_EMULATION_STRATEGY=eager
# DIY Ozaki + validation sections run in both passes (same results expected).
# Native and emulated passes are separate PROCESSES: the native pass has no
# emulation env vars in its environment, so cross-contamination is impossible.
# Output: one JSON object per bench to --out (append).
import argparse, ctypes, ctypes.util, glob, json, math, os, site, socket, subprocess, time
import torch

# ---------------- environment / library probes ----------------
def cublas_probe():
    """Runtime cuBLAS version + candidate library path. The +cu13x wheel
    tag and torch.version.cuda do NOT pin the cuBLAS component — verify."""
    out = {"lib": None, "version": None, "error": None}
    cands = []
    try:
        sgs = site.getsitepackages() + [site.getusersitepackages()]
    except Exception:
        sgs = []
    for sp in sgs:
        cands += glob.glob(os.path.join(sp, "nvidia", "cublas", "lib", "libcublas.so*"))
    cands += glob.glob(os.path.join(os.path.dirname(torch.__file__), "lib", "libcublas.so*"))
    for name in ("libcublas.so.13", "libcublas.so.12", ctypes.util.find_library("cublas")):
        if name:
            cands.append(name)
    for c in cands:
        try:
            lib = ctypes.CDLL(c)
            handle = ctypes.c_void_p()
            if lib.cublasCreate_v2(ctypes.byref(handle)) != 0:
                continue
            ver = ctypes.c_int(0)
            if lib.cublasGetVersion_v2(handle, ctypes.byref(ver)) == 0:
                out["lib"] = c
                out["version"] = ver.value   # MAJOR*10000 + MINOR*100 + PATCH
                lib.cublasDestroy_v2(handle)
                return out
        except OSError:
            continue
    out["error"] = "no cublas lib found via nvidia-cublas wheel, torch/lib, or soname search"
    return out

def telemetry():
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,uuid,temperature.gpu,clocks.sm,clocks.max.sm,power.draw,pstate",
             "--format=csv"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip()
    except Exception as e:
        return f"telemetry unavailable: {e}"

def gpu_name():
    # torch honors CUDA_VISIBLE_DEVICES; nvidia-smi does not. Never trust index 0.
    p = torch.cuda.get_device_properties(0)
    return f"{p.name} [uuid-last4:{str(p.uuid)[-4:]}]"

def ms(fn, warm=3, iters=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        torch.cuda.synchronize()   # bracket each timed call explicitly
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    return ts[len(ts) // 2], ts

# ---------------- DIY Ozaki (Scheme I, t=7, b=8) ----------------
def limbs(mat, t, b):
    """Balanced base-2^t limb extraction. Requires 1<=t<=7 (t=8 can emit
    digit 128, unrepresentable in signed int8) and pre-scaled |mat|<=0.5
    (then every digit provably fits [-64, 64])."""
    if not 1 <= t <= 7:
        raise ValueError(f"t must be between 1 and 7, got {t}")
    if mat.abs().max().item() > 0.5:
        raise ValueError("input must be pre-scaled to |x| <= 0.5")
    out, r = [], mat.clone()
    B = 1 << t
    for _ in range(b):
        r = r * B
        d = torch.round(r)
        if d.abs().max().item() > 127:
            raise ValueError(f"digit overflow in limb (t={t}); out of int8 range")
        r = r - d
        out.append(d.to(torch.int8))
    return out

def pad8(m, dim, min_len=0):
    """_int_mm (torch 2.14 CUDA) needs M > 16 and positive K, N divisible by 8."""
    target = max(m.shape[dim], min_len + 1)
    new_len = ((target + 7) // 8) * 8
    pad = new_len - m.shape[dim]
    if pad == 0:
        return m
    shape = list(m.shape); shape[dim] = pad
    return torch.cat([m, torch.zeros(shape, dtype=m.dtype, device=m.device)], dim=dim)

def _scale_exponent(mat):
    """Whole-matrix power-of-two scale exponent via frexp (no log2 fragility).
    Guarantees |mat/2^s| <= 0.5. NVIDIA's implementation uses finer-grained
    (row/column) scaling and adaptive budgets; the simple whole-matrix scale
    here loses small entries when intra-matrix dynamic range is large."""
    m = mat.abs().max().item()
    if not math.isfinite(m):
        raise ValueError("non-finite entries: Ozaki fixed-point path requires finite inputs")
    if m == 0.0:
        return None
    _, e = math.frexp(m)   # m = f * 2^e with 0.5 <= f < 1
    return e + 1           # => |mat / 2^e| in [0.25, 0.5)

def ozaki_mm(A, B, t=7, b=8):
    if A.dtype != torch.float64 or B.dtype != torch.float64:
        raise ValueError("ozaki_mm expects float64 inputs")
    if A.device != B.device:
        raise ValueError("A and B must share a device")
    if not A.is_cuda:
        raise ValueError("torch._int_mm requires CUDA tensors")
    ea = _scale_exponent(A); eb = _scale_exponent(B)
    if ea is None or eb is None:
        return torch.zeros(A.shape[0], B.shape[1], dtype=torch.float64, device=A.device), 0
    sa, sb = 2.0 ** ea, 2.0 ** eb
    if not math.isfinite(sa * sb):
        raise ValueError("scale product overflow; use row/column-wise scaling")
    dev = A.device
    A8 = [pad8(pad8(l, 0, min_len=16), 1) for l in limbs((A / sa).double(), t, b)]
    B8 = [pad8(pad8(l, 0, min_len=16), 1) for l in limbs((B / sb).double(), t, b)]
    B8 = [l.t().contiguous().t() for l in B8]   # column-major VIEW — see guide
    C = torch.zeros(A8[0].shape[0], B8[0].shape[1], dtype=torch.float64, device=dev)
    nmm = 0
    for i in range(1, b + 1):
        for j in range(1, b + 1):
            if i + j > b + 1:
                continue                        # truncation: ABSOLUTE error bound, see Limitations
            C += torch._int_mm(A8[i - 1], B8[j - 1]).to(torch.float64) * (2.0 ** (-t * (i + j)))
            nmm += 1
    m, n = A.shape[0], B.shape[1]
    return C[:m, :n] * (sa * sb), nmm

# ---------------- layered validation protocol ----------------
def certify(n=1024):
    """C2: _int_mm (correct col-major view) MUST equal exact integer mm; the
    WRONG layout (transposed copy) MUST fail despite clean shapes.
    C1: limb extraction reconstructs the operand to ~2^-57 of scale.
    C3: truncation limitation probe — error is bounded ABSOLUTE
    (~scale^2 * 2^-t(b+1)), not relative: a cancellation-dominated product
    much smaller than operand scale can carry O(1) relative error even when
    every retained integer product is exact."""
    res = {}
    torch.manual_seed(7)
    a = torch.randint(-64, 65, (n, n), dtype=torch.int8, device="cuda")
    b = torch.randint(-64, 65, (n, n), dtype=torch.int8, device="cuda")
    b_view = b.t().contiguous().t()          # correct: col-major view
    b_copy = b.t().contiguous()              # wrong: values transposed, copy
    exact = (a.cpu().long() @ b.cpu().long()).cuda()  # int64 mm unsupported on CUDA (eager)
    res["C2_int_mm_matches_int64_view"] = bool(torch.equal(torch._int_mm(a, b_view), exact))
    got_wrong = torch._int_mm(a, b_copy)
    res["wrong_layout_rel_err"] = (got_wrong.double() - exact.double()).norm().item() / exact.double().norm().item()
    torch.manual_seed(11)
    A = torch.randn(256, 256, dtype=torch.float64, device="cuda")
    s = 2.0 ** _scale_exponent(A)
    ls = limbs((A / s).double(), 7, 8)
    recon = torch.zeros_like(A)
    for k, l in enumerate(ls, start=1):
        recon += l.double() * (2.0 ** (-7 * k))
    res["C1_limb_recon_max_abs_err"] = ((recon - A / s).abs().max().item())
    # C3: cancellation-dominated product (documented limitation, not a crash)
    A2 = torch.randn(64, 64, dtype=torch.float64, device="cuda")
    B2 = torch.randn(64, 64, dtype=torch.float64, device="cuda")
    E = 2.0 ** -34 * torch.randn(64, 64, dtype=torch.float64, device="cuda")
    Acat = torch.cat([A2, A2], dim=1)
    Bcat = torch.cat([B2, -B2 + E], dim=0)
    ref = torch.mm(Acat, Bcat)               # true product magnitude ~2^-34
    oz, _ = ozaki_mm(Acat, Bcat, t=7, b=4)   # b=4 cut ~2^-35 -> swamps the result
    oz_full, _ = ozaki_mm(Acat, Bcat, t=7, b=8)
    ratio = lambda C: (C - ref).norm().item() / ref.norm().item()
    res["C3_truncation_relerr_b4"] = ratio(oz)
    res["C3_truncation_relerr_b8"] = ratio(oz_full)
    return res

# ---------------- kernel dispatch trace ----------------
def kernel_trace(sizes):
    """Record actual GPU kernel names for one mm per size: timing deltas
    alone are not proof the emulated algorithm ran."""
    from torch.profiler import profile, ProfilerActivity
    names = {}
    for n in sizes:
        A = torch.randn(n, n, dtype=torch.float64, device="cuda")
        B = torch.randn(n, n, dtype=torch.float64, device="cuda")
        torch.mm(A, B); torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            torch.mm(A, B); torch.cuda.synchronize()
        evs = [e for e in prof.events() if getattr(e, "device_type", None) == torch.autograd.DeviceType.CUDA]
        names[str(n)] = sorted({e.key for e in evs}) or sorted({e.name for e in prof.key_averages() if "gemm" in e.key.lower() or "gemm" in e.name.lower()})
    return names

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", default="1024,2048,4096")
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--trace", action="store_true", help="record cuBLAS kernel names per size")
    args = ap.parse_args()
    sizes = [int(s) for s in args.sizes.split(",")]
    emu = os.environ.get("CUBLAS_EMULATE_DOUBLE_PRECISION", "") == "1"
    torch.manual_seed(1234)   # every bench input is randn: fixed seed => reproducible
    rec = {
        "host": socket.gethostname(),
        "gpu": gpu_name(),
        "torch": torch.__version__,
        "cublas": cublas_probe(),
        "mode": "emulated" if emu else "native",
        "env": {k: os.environ.get(k, "") for k in
                ("CUBLAS_EMULATE_DOUBLE_PRECISION", "CUBLAS_EMULATION_STRATEGY")},
        "mm": {}, "gram": {}, "eig": {},
    }
    for n in sizes:
        A = torch.randn(n, n, dtype=torch.float64, device="cuda")
        B = torch.randn(n, n, dtype=torch.float64, device="cuda")
        med, all_ms = ms(lambda: torch.mm(A, B), iters=args.iters)
        rec["mm"][str(n)] = {"median_ms": med, "runs": all_ms}
        X = torch.randn(4096, n, dtype=torch.float64, device="cuda")
        med, all_ms = ms(lambda: X.t() @ X, iters=args.iters)
        rec["gram"][str(n)] = {"median_ms": med, "runs": all_ms}
    # error contract: E_F = ||C - C_ref||_F / ||C_ref||_F over identical seeded
    # inputs; cross-pass (native vs emulated) compares use the same seed.
    n = max(sizes)
    A = torch.randn(n, n, dtype=torch.float64, device="cuda")
    B = torch.randn(n, n, dtype=torch.float64, device="cuda")
    C_now = torch.mm(A, B)
    rec["mm_contract"] = {"N": n, "dist": "torch.randn float64", "seed": 1234,
                          "E_F_vs_stored_native_hash": None}
    S = torch.randn(n, n, dtype=torch.float64, device="cuda")
    S = S @ S.t() + n * torch.eye(n, dtype=torch.float64, device="cuda")
    med, all_ms = ms(lambda: torch.linalg.eigvalsh(S), warm=1, iters=3)
    rec["eig"][str(n)] = {"median_ms": med, "runs": all_ms}
    # DIY lane + layered validation (mode-independent)
    A = torch.randn(4096, 4096, dtype=torch.float64, device="cuda")
    B = torch.randn(4096, 4096, dtype=torch.float64, device="cuda")
    oz, nmm = ozaki_mm(A, B)
    ref = torch.mm(A, B)
    rel_F = (oz - ref).norm().item() / ref.norm().item()
    rel_S = (oz - ref).norm().item() / (A.norm().item() * B.norm().item())
    med, _ = ms(lambda: ozaki_mm(A, B), warm=1, iters=3)
    rec["diy"] = {"N": 4096, "t": 7, "b": 8, "int8_mm_count": nmm,
                  "E_F_vs_cublas_fp64": rel_F, "E_scale_norm": rel_S, "median_ms": med}
    rec["validation"] = certify(1024)
    if args.trace:
        rec["kernels"] = kernel_trace(sizes)
    rec["telemetry"] = telemetry()
    with open(args.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=1))

if __name__ == "__main__":
    main()
