# fp64_unlock_bench.py — reproduction harness for the FP64-unlock guide.
# Run twice per box: once plain (native), once with
#   CUBLAS_EMULATE_DOUBLE_PRECISION=1 CUBLAS_EMULATION_STRATEGY=eager
# DIY Ozaki + certificate sections run in both passes (same results expected).
# Output: one JSON object per bench to --out (append).
import argparse, json, os, socket, subprocess, time
import torch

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
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    return ts[len(ts) // 2], ts

# ---------------- DIY Ozaki (Scheme I, t=7, b=8) ----------------
def limbs(mat, t, b):
    out, r, B = [], mat.clone(), 1 << t
    for _ in range(b):
        r = r * B
        d = torch.round(r)
        r = r - d
        out.append(d.to(torch.int8))
    return out

def pad8(m, dim):
    p = (-m.shape[dim]) % 8
    if p == 0:
        return m
    shape = list(m.shape); shape[dim] = p
    return torch.cat([m, torch.zeros(shape, dtype=m.dtype, device=m.device)], dim=dim)

def ozaki_mm(A, B, t=7, b=8):
    ea = max(int(A.abs().max().log2().ceil().item()), 1) + 1; sa = 2.0 ** ea
    eb = max(int(B.abs().max().log2().ceil().item()), 1) + 1; sb = 2.0 ** eb
    A8 = [pad8(pad8(l, 0), 1) for l in limbs((A / sa).double(), t, b)]
    B8 = [pad8(pad8(l, 0), 1) for l in limbs((B / sb).double(), t, b)]
    B8 = [l.t().contiguous().t() for l in B8]   # column-major VIEW — see guide
    C = torch.zeros(A8[0].shape[0], B8[0].shape[1], dtype=torch.float64, device=A.device)
    nmm = 0
    for i in range(1, b + 1):
        for j in range(1, b + 1):
            if i + j > b + 1:
                continue
            C += torch._int_mm(A8[i - 1], B8[j - 1]).to(torch.float64) * (2.0 ** (-t * (i + j)))
            nmm += 1
    m, n = A.shape[0], B.shape[1]
    return C[:m, :n] * (sa * sb), nmm

# ---------------- certificate protocol ----------------
def certify(n=1024):
    """Limb-pair exactness probe: _int_mm MUST equal int64 matmul, and the
    WRONG layout (transposed copy) MUST fail the probe despite clean shapes."""
    torch.manual_seed(7)
    a = torch.randint(-127, 128, (n, n), dtype=torch.int8, device="cuda")
    b = torch.randint(-127, 128, (n, n), dtype=torch.int8, device="cuda")
    b_view = b.t().contiguous().t()          # correct: col-major view
    b_copy = b.t().contiguous()              # wrong: values transposed, copy
    exact = (a.cpu().long() @ b.cpu().long()).cuda()  # int64 mm unsupported on CUDA
    ok_view = torch.equal(torch._int_mm(a, b_view), exact)
    got_wrong = torch._int_mm(a, b_copy)
    bad_rel = (got_wrong.double() - exact.double()).norm().item() / exact.double().norm().item()
    return {"int_mm_matches_int64_view": bool(ok_view),
            "wrong_layout_rel_err": bad_rel,        # ~1.4, zero shape error
            "wrong_layout_shape_error": False}      # square: never errors

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", default="1024,2048,4096")
    args = ap.parse_args()
    sizes = [int(s) for s in args.sizes.split(",")]
    emu = os.environ.get("CUBLAS_EMULATE_DOUBLE_PRECISION", "") == "1"
    rec = {
        "host": socket.gethostname(),
        "gpu": gpu_name(),
        "torch": torch.__version__,
        "mode": "emulated" if emu else "native",
        "env": {k: os.environ.get(k, "") for k in
                ("CUBLAS_EMULATE_DOUBLE_PRECISION", "CUBLAS_EMULATION_STRATEGY")},
        "mm": {}, "gram": {}, "eig": {},
    }
    for n in sizes:
        A = torch.randn(n, n, dtype=torch.float64, device="cuda")
        B = torch.randn(n, n, dtype=torch.float64, device="cuda")
        med, all_ms = ms(lambda: torch.mm(A, B))
        rec["mm"][str(n)] = {"median_ms": med, "runs": all_ms}
        X = torch.randn(4096, n, dtype=torch.float64, device="cuda")
        med, all_ms = ms(lambda: X.t() @ X)
        rec["gram"][str(n)] = {"median_ms": med, "runs": all_ms}
    n = max(sizes)
    S = torch.randn(n, n, dtype=torch.float64, device="cuda")
    S = S @ S.t() + n * torch.eye(n, dtype=torch.float64, device="cuda")
    med, all_ms = ms(lambda: torch.linalg.eigvalsh(S), warm=1, iters=3)
    rec["eig"][str(n)] = {"median_ms": med, "runs": all_ms}
    # DIY lane + certificate (mode-independent, kept for one-pass runs)
    A = torch.randn(4096, 4096, dtype=torch.float64, device="cuda")
    B = torch.randn(4096, 4096, dtype=torch.float64, device="cuda")
    oz, nmm = ozaki_mm(A, B)
    rel = (oz - torch.mm(A, B)).norm().item() / torch.mm(A, B).norm().item()
    med, _ = ms(lambda: ozaki_mm(A, B), warm=1, iters=3)
    rec["diy"] = {"N": 4096, "t": 7, "b": 8, "int8_mm_count": nmm,
                  "rel_err_vs_cublas_fp64": rel, "median_ms": med}
    rec["certificate"] = certify(1024)
    with open(args.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=1))

if __name__ == "__main__":
    main()
