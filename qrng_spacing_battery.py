#!/usr/bin/env python3
"""QRNG spacing / structure battery — per-stream capture-artifact audit.

For each stream in the archive (kept contiguous, unlike the pool-bin which is
bootstrap material):
  L1  autocorrelation z-scores (FFT, Wiener-Khinchin, float64): periodic
      spacing artifacts from capture hardware (ADC refresh, clock harmonics,
      stuck-bit patterns). z = acf(tau)*sqrt(L_eff); Bonferroni over battery.
  L2  periodogram spectral flatness SF = geomean(power)/mean(power):
      1.0 = white; < 1 = spectral structure (periodicity or drift).
  L3  delay-embedded state geometry (L >= 1024 only): p=256 sliding-window
      delay embedding, Gram Y^T Y in FP64 (cuBLAS lane — timed native vs
      emulated), eigvalsh -> participation ratio pr/p (white iid => ~1) and
      top-eigenvalue share (white => ~1/p). This is the metric-lane
      'measure the space' statistic applied to the entropy source itself.

This measurement was not previously run at archive scale: it is FP64
FFT + Gram + eig per stream; the Gram lane is exactly what cuBLAS emulation
accelerates (FFT/eig lanes are cuFFT/cuSOLVER — unaffected by the env vars).
"""
import argparse, glob, json, math, os, time
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--streams-dir", default="/mnt/c/Users/akbon/qrng-analysis-toolkit/qrng_streams")
ap.add_argument("--p", type=int, default=256)
ap.add_argument("--max-lag", type=int, default=2048)
ap.add_argument("--min-len", type=int, default=128)
ap.add_argument("--out", default="qrng_spacing.jsonl")
args = ap.parse_args()

dev = "cuda"
props = torch.cuda.get_device_properties(0)
uuid4 = str(props.uuid)[-4:]
emu = os.environ.get("CUBLAS_EMULATE_DOUBLE_PRECISION", "0")
mode = "emulated" if emu == "1" else "native"
print(f"gpu={props.name} uuid..{uuid4} mode={mode}")

rows, skipped, dead = [], 0, 0
gram_ms = []
for f in sorted(glob.glob(os.path.join(args.streams_dir, "*.json"))):
    try:
        d = json.load(open(f))
        fl = d.get("floats") or []
    except Exception:
        continue
    if len(fl) < args.min_len:
        skipped += 1
        continue
    name = os.path.basename(f)
    x = torch.tensor(fl, dtype=torch.float64, device=dev)
    L = x.numel()
    mu, sd = x.mean(), x.std()
    if sd.item() < 1e-12:
        dead += 1
        rows.append(dict(stream=name, L=L, verdict="CONSTANT/DEAD", sd=sd.item()))
        continue
    x = x - mu
    n2 = 1 << (2 * L - 1).bit_length()
    X = torch.fft.rfft(x, n=n2)
    pw = (X.abs() ** 2)
    acf = torch.fft.irfft(pw, n=n2)[:L].real / (x * x).sum()
    taumax = min(L // 4, args.max_lag)
    z = acf[1:taumax + 1] * math.sqrt(L)          # white-noise sd(acf) ~ 1/sqrt(L)
    zi = int(z.abs().argmax())
    # L2 periodogram flatness on the physical bins
    pb = pw[1: L // 2 + 1]
    logg = torch.log(pb.clamp_min(1e-300)).mean()
    sf = math.exp(logg.item()) / pb.mean().item()
    row = dict(stream=name, L=L, max_abs_z=z.abs()[zi].item(), lag=zi + 1, spec_flat=sf)
    # L3 delay embedding geometry (FP64 Gram lane — the emulation-accelerated part)
    if L >= 4 * args.p:
        Y = x.unfold(0, args.p, 1).contiguous()   # (L-p+1) x p float64
        t0 = time.perf_counter()
        G = Y.t() @ Y
        torch.cuda.synchronize()
        gram_ms.append((time.perf_counter() - t0) * 1e3)
        ev = torch.linalg.eigvalsh(G.double())
        ev = ev.flip(0).clamp_min(0)
        top = ev[0].item(); tot = ev.sum().item(); s2 = (ev * ev).sum().item()
        pr = tot * tot / s2
        row.update(pr_over_p=pr / args.p, top_share=top / tot)
    rows.append(row)

# Bonferroni over the battery
nb = sum(r.get("max_abs_z") is not None for r in rows) * args.max_lag
zthr = math.sqrt(2) * torch.erfinv(torch.tensor(1 - 0.05 / nb, dtype=torch.float64)).item()
fails = [r for r in rows if r.get("max_abs_z") is not None and r["max_abs_z"] > zthr]
fails.sort(key=lambda r: -r["max_abs_z"])
med_sf = sorted(r["spec_flat"] for r in rows if "spec_flat" in r)
med_sf = med_sf[len(med_sf) // 2] if med_sf else None
dl = [r for r in rows if "pr_over_p" in r]
summary = dict(
    gpu=props.name, uuid_last4=uuid4, mode=mode, streams=len(rows),
    skipped_short=skipped, dead=dead, bonferroni_z=zthr,
    autocorr_fails=[{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in fails[:12]],
    n_autocorr_fails=len(fails),
    median_spec_flat=med_sf,
    delay_n=len(dl),
    delay_pr_over_p_p05=sorted(r["pr_over_p"] for r in dl)[max(0, int(0.05 * len(dl)))] if dl else None,
    delay_top_share_p95=sorted(r["top_share"] for r in dl)[min(len(dl) - 1, int(0.95 * len(dl)))] if dl else None,
    delay_worst=sorted(dl, key=lambda r: -r["top_share"])[:6],
    gram_ms_median=sorted(gram_ms)[len(gram_ms) // 2] if gram_ms else None,
)
with open(args.out, "a") as fh:
    fh.write(json.dumps(dict(stream="__SUMMARY__", **{k: v for k, v in summary.items() if k != "delay_worst"})) + "\n")
    for r in rows:
        fh.write(json.dumps(r) + "\n")
print(json.dumps(summary, indent=1, default=str))
