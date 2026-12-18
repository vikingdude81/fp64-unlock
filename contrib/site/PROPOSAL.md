# Site entries (entropic.science) — proposals

Both files follow the site's existing content shapes (project entry + blog
post). Submit via the site's submissions path; nothing here is pushed to
the org without an explicit yes.

---

## projects/fp64-unlock.md

**The FP64 Unlock: Benchmarking and Validating Tensor-Core FP64 Emulation on Consumer GPUs**

Repo: https://github.com/vikingdude81/fp64-unlock

cuBLAS 13.1/13.4 on consumer NVIDIA GPUs already dispatches Ozaki-style
int8 tensor-core FP64 emulation (`cutlass_80_tensorop_d884gemm_*`) by
default on every board we tested; the documented env-var switch moves it to
a newer fused kernel family. We measure the whole claim end to end on five
consumer/workstation GPUs (RTX 3060/3050/5070Ti/5090, NVIDIA A2 + A2000):
speed vs shape, the kernel-family switch evidence, and the variable nobody
publishes — your data's exponent distribution. Narrow-range operands
(Rademacher QRNG bits, normalized features) win 3.7-8.8×; wide dynamic
range (±30 decades) erases the win on Ampere and Blackwell alike, while
accuracy stays ~1e-16 in both regimes. Includes a QRNG fleet-certification
case study: the Gram products that certify stream independence are
bit-identical native vs emulated on four GPUs, so certification math can
run on $200 cards without an FP64 datacenter GPU.

Tags: reproducibility, QRNG, numerical methods, consumer hardware

---

## blog/certification-not-benchmarks.md

# Certification, not benchmarks

A benchmark answers *how fast*. A certification answers *may I trust this*.
The two need different mathematics, and mixing them is how dead random
number generators keep passing audits.

Our recent work started as a speed question — can consumer GPUs do FP64
linear algebra fast enough to matter? (Answer: yes, 3.7-8.8× via cuBLAS
tensor-core emulation, *if* your data's exponents are narrow — and no, if
they aren't; we publish both halves.) But the number that actually matters
for an entropy stack is different: when you certify that two quantum
sources are independent, you compute a Gram product and a z-score. We
showed those products are **bit-identical** under native FP64 and emulated
FP64 on four different GPUs, for binary streams — the certification result
does not depend on which accelerator a fleet member happened to own.

With that certificate in hand, the same linalg runs an audit no per-node
battery does: all-pairs cross-correlation across a whole archive with
multiplicity control. It caught a dead CipherStone QBERT-family channel
(cross-stream z = 15.4) that each stream's own mean and min-entropy tests
let through — and a second, independent signature of the same failure
(lag-1 serial z = 6.9, spectral flatness 0.49 against the white-theory
constant 0.5615). Two detectors, one truth.

This is the EaaS-Core frame in miniature. Markets, entropy sources, and
LLM sampling are three substrates for one question — where is order being
forged, and can I certify it — and the answer requires the *same* FP64
exact arithmetic in all three. A GEX wall and a QRNG stream both have to be
trusted before they can be used. What we're offering the member stack is
not a faster chart. It is the guarantee that the trust computation is the
same number on every machine in the fleet — and the detectors for the two
failure modes (periodicity, shared fate) that byte means cannot see.

*Data, code, and reproduce commands: https://github.com/vikingdude81/fp64-unlock*
