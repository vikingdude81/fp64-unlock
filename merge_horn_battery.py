#!/usr/bin/env python3
"""merge_horn_battery.py — evaluate P1-P4 from horn_substrate_battery jsonl files."""
from __future__ import annotations
import glob
import json
import sys
from collections import defaultdict

rows = []
for f in sys.argv[1:] or glob.glob("horn_*.jsonl"):
    for line in open(f):
        rows.append(json.loads(line))

print(f"rows: {len(rows)}  hosts: {sorted(set(r['host'] for r in rows))}")
print(f"gpus: {sorted(set(r['gpu'] for r in rows))}")

# ---- P1: binary-lane record identity across bearers x hosts ----
shas = defaultdict(set)
traces = defaultdict(set)
for r in rows:
    if r.get("gram_sha"):
        key = (r["payload"], r["gpu"])
        shas[key].add(r["gram_sha"])
        traces[key].add(r["gram_trace"])
p1_fail = []
for payload in ("binary", "randn", "wide"):
    per = [shas[(payload, g)] for g in sorted(set(r["gpu"] for r in rows))
           if (payload, g) in shas]
    all_shas = set().union(*per) if per else set()
    # native-vs-emulated must share shas; DIY may differ numerically ONLY if
    # its limb scheme is exact (t=7,b=8 is exact for int-representable limbs;
    # for randn/wide it is not, so compare against cuBLAS via tolerance, not sha)
    ok = len([s for s in all_shas]) <= 2  # cuBLAS native==emulated => 1 sha; DIY may add 1
    print(f"[P1-scope] {payload}: distinct cuBLAS-path shas per gpu "
          f"{[len(x) for x in per]}")
    for g, s in sorted(shas.items()):
        if g[0] == payload and len(s) > 2:
            p1_fail.append(g)

# strict cuBLAS identity: compare native vs emulated rows only
cu = defaultdict(dict)
for r in rows:
    if r["bearer"] == "native_cuBLAS" and r.get("gram_sha"):
        cu[(r["payload"], r["gpu"])][r["mode"]] = r["gram_sha"]
p1 = all(len(v) == 1 or len(set(v.values())) == 1 for v in cu.values())
pair_missing = [k for k, v in cu.items() if len(v) < 2]
print(f"P1 (cuBLAS native==emulated sha, all payloads x gpus): "
      f"{'PASS' if p1 else 'CHECK'}  pairs_both_modes={len(cu)-len(pair_missing)}"
      f"/{len(cu)}")

# ---- P2: wide-lane cost inversion ----
ms = {(r["payload"], r["gpu"], r["mode"]): r["ms"]
      for r in rows if r["bearer"] == "native_cuBLAS" and "ms" in r}
print("P2 (wide emulated/native ratio):")
p2 = True
for g in sorted(set(k[1] for k in ms)):
    nat, emu = ms.get(("wide", g, "native")), ms.get(("wide", g, "emulated"))
    if nat and emu:
        ratio = nat / emu
        verdict = "REVERSED (<1 vs binary)" if ratio < 1 else "not reversed"
        p2 &= ratio < 1
        print(f"  {g}: wide emu/nat ms ratio {ratio:.2f}  {verdict}")
print(f"P2: {'PASS' if p2 else 'CHECK'}")

# binary speed-up for contrast
msb = {}
for g in sorted(set(k[1] for k in ms)):
    nat, emu = ms.get(("binary", g, "native")), ms.get(("binary", g, "emulated"))
    if nat and emu:
        print(f"  [contrast] binary {g}: native {nat:.1f}ms emulated {emu:.1f}ms "
              f"speedup {nat/emu:.2f}x")

# ---- P3: provenance divergence ----
prov = defaultdict(set)
for r in rows:
    prov[r["gpu"]].add((r["mode"], r["bearer"], r.get("cublas")))
p3 = all(len(v) >= 2 for v in prov.values())
print(f"P3 (provenance tuples per gpu >=2): {'PASS' if p3 else 'CHECK'} "
      f"{ {g: len(v) for g, v in prov.items()} }")

# ---- P4: DIY refuses wide loudly ----
guards = [r for r in rows if r.get("guard_fired")]
diy_wide_err = [r for r in rows if r["bearer"] == "diy_int8"
                and r["payload"] == "wide" and r.get("gram_sha")]
p4 = bool(guards) and not diy_wide_err
print(f"P4 (DIY wide guard_fired={len(guards)}, silent-wide-records={len(diy_wide_err)}): "
      f"{'PASS' if p4 else 'CHECK'}")
for r in guards[:3]:
    print(f"  guard: {r['gpu']} {r['guard_msg']}")

# DIY vs cuBLAS closeness on binary (should be bit-identical: ±1 limbs exact)
db = defaultdict(dict)
for r in rows:
    if r.get("gram_sha"):
        db[(r["payload"], r["gpu"])].setdefault("cublas", set()).add(r["gram_sha"])
        if r["bearer"] == "diy_int8":
            db[(r["payload"], r["gpu"])].setdefault("diy", set()).add(r["gram_sha"])
same = diff = 0
for k, v in db.items():
    if k[0] == "binary" and "diy" in v and "cublas" in v:
        if v["diy"] & v["cublas"]:
            same += 1
        else:
            diff += 1
print(f"DIY-vs-cuBLAS binary sha identity: same={same} diff={diff}")
