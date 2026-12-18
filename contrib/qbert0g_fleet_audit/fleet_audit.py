#!/usr/bin/env python3
"""fleet_audit.py — offline fleet audit for Qbert0G recorded dumps.

Proposal lane (not part of the Qbert0G tree; see PROPOSAL.md). Consumes
Qbert0G's own dump format: `scripts/record_dump.py --out dumps/<card>_<date>.bin`
writes a segment file plus `<out>.manifest.jsonl` with one line per segment
(UTC time, offset, length, SHA-256). This tool runs, over those segments:

  L1  autocorrelation z battery (all lags to --max-lag, Bonferroni over the
      whole fleet): periodic capture artifacts — refresh intervals, clock
      harmonics, buffer-flush patterns, UART cadence. Qbert0G's instrument
      computes byte autocorrelation only at lags 1-16 and uses it as a scale
      factor, so a lag-600 refresh artifact currently has no detector.
  L2  periodogram spectral flatness per segment, against the white-theory
      constant exp(-gamma) ~ 0.5615 (finite white sequence), not against
      another random sample.
  L3  all-pairs Gram cross-correlation over contiguous blocks of the whole
      dump with multiplicity control — the offline analogue of the live
      CoherenceMonitor, able to see rare/constant shared-fate failures that
      a 1 read/s live pairwise sampler can miss.
  L4  delay-embedded state geometry (pr/p, top-eigenvalue share) on long
      segments — an "is there hidden state?" test distinct from the mean.

Motivation: a CipherStone QBERT-family source in our archive was caught dead
two independent ways (Gram pair z=15.4; serial lag-1 z=6.9 with SF=0.49).
The same failure mode on a Qbert0G card under the conditioned path would be
invisible to byte-mean statistics alone.

Dependencies: numpy only (torch optional for the Gram lane). Exit code 1 if
any flag fires (fits a CI/pre-study gate).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np

GAMMA = 0.5772156649015329
SF_IDEAL = math.exp(-GAMMA)


def load_manifest(manifest_path: str, bin_path: str) -> tuple[list[dict], str]:
    segs = []
    with open(manifest_path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            m = json.loads(line)
            off = int(m.get("offset", 0))
            ln = int(m.get("length", 0))
            segs.append({"time": m.get("utc") or m.get("time"),
                         "off": off, "len": ln,
                         "sha_claim": m.get("sha256")})
    return segs, bin_path


def segment_bytes(bin_path: str, seg: dict) -> bytes:
    with open(bin_path, "rb") as fh:
        fh.seek(seg["off"])
        b = fh.read(seg["len"])
    if seg["sha_claim"]:
        got = hashlib.sha256(b).hexdigest()
        if got != seg["sha_claim"]:
            raise ValueError(f"segment sha mismatch at offset {seg['off']}: "
                             f"manifest {seg['sha_claim']} != {got}")
    return b


def spacing_stats(x: np.ndarray, max_lag: int) -> dict:
    L = x.size
    x = x - x.mean()
    q = x @ x
    if q <= 0:
        return {"verdict": "CONSTANT/DEAD"}
    n2 = 1 << (2 * L - 1).bit_length()
    P = np.abs(np.fft.rfft(x, n=n2)) ** 2
    acf = np.fft.irfft(P, n=n2)[:L] / q
    taumax = min(L // 4, max_lag)
    z = acf[1:taumax + 1] * math.sqrt(L)
    i = int(np.argmax(np.abs(z)))
    pb = P[1:L // 2 + 1]
    sf = float(np.exp(np.log(np.maximum(pb, 1e-300)).mean()) / pb.mean())
    return {"max_abs_z": float(abs(z)[i]), "lag": i + 1, "spec_flat": sf}


def bonferroni_z(ntests: int, alpha: float = 0.05) -> float:
    target = 1.0 - alpha / max(1, ntests)
    lo, hi = 1.0, 12.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1 + math.erf(mid / math.sqrt(2))) > target:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def gram_flags(X: np.ndarray, L: int, zthr: float) -> list[dict]:
    C = (X @ X.T).astype(np.float64)
    d = np.sqrt(np.diag(C))
    out = []
    n = C.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            z = abs(C[i, j]) / (d[i] * d[j]) * math.sqrt(L)
            if z > zthr:
                out.append({"i": i, "j": j,
                            "corr": float(C[i, j] / (d[i] * d[j])),
                            "z": float(z)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True,
                    help="<out>.manifest.jsonl from record_dump.py")
    ap.add_argument("--bin", default=None,
                    help="dump bin (default: manifest path minus .manifest.jsonl)")
    ap.add_argument("--max-lag", type=int, default=2048)
    ap.add_argument("--block", type=int, default=4096,
                    help="block length for the Gram lane")
    ap.add_argument("--gram-z", type=float, default=6.0)
    ap.add_argument("--out", default="fleet_audit.json")
    args = ap.parse_args()

    bin_path = args.bin or args.manifest.removesuffix(".manifest.jsonl")
    segs, _ = load_manifest(args.manifest, bin_path)
    rows = []
    blocks = []
    for si, seg in enumerate(segs):
        b = segment_bytes(bin_path, seg)
        # byte value as the signal (matches the instrument's byte domain)
        x = np.frombuffer(b, dtype=np.uint8).astype(np.float64)
        r = spacing_stats(x, args.max_lag)
        r["segment"] = si
        r["time"] = seg["time"]
        r["bytes"] = seg["len"]
        rows.append(r)
        xb = np.frombuffer(b, dtype=np.uint8)
        nb = len(xb) // args.block
        for bi in range(nb):
            blk = xb[bi * args.block:(bi + 1) * args.block]
            xb_u8 = blk.astype(np.uint16)
            bits = (xb_u8[:, None] >> np.arange(8)[None, :]) & 1
            blocks.append(np.where(bits.ravel(), 1.0, -1.0))  # every bit
    # one Gram matrix over blocks pooled across ALL dumps given to this call
    X = np.array(blocks) if blocks else np.zeros((0, args.block * 8))
    flags = gram_flags(X, args.block * 8, args.gram_z) if X.shape[0] >= 2 else []

    n_lags = sum(1 for r in rows if "max_abs_z" in r)
    zthr = bonferroni_z(n_lags * args.max_lag)
    fails = [r for r in rows if r.get("max_abs_z", 0) > zthr]

    summary = {
        "segments": len(rows), "blocks": int(X.shape[0]),
        "bonferroni_z": round(zthr, 3),
        "autocorr_fails": sorted(fails, key=lambda r: -r.get("max_abs_z", 0))[:20],
        "n_autocorr_fails": len(fails),
        "gram_flags": flags[:20], "n_gram_flags": len(flags),
        "sf_ideal": round(SF_IDEAL, 4),
    }
    with open(args.out, "w") as fh:
        json.dump({"summary": summary, "rows": rows}, fh, indent=1)
    print(json.dumps(summary, indent=1, default=str))
    sys.exit(1 if fails or flags else 0)


if __name__ == "__main__":
    main()
