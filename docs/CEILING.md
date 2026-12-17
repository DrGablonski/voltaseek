# How fast can this hardware go?

Back-of-the-envelope limits for single-user decode, from live engine counters and datasheets. These are calculations, not measurements (Dec 17, 2026).

## Today, per decode step

| Quantity | Value |
|---|---|
| Step time | ~62–70 ms |
| Tokens per step | ~2.7 (≈ 43 tok/s × 0.0626 s) |
| Routed expert calls per step | ~1,044, of which ~118 (11 %) on the CPU |
| CPU lane per step | ~21–25 ms |
| GPU0 | ~28 ms compute, **~27 ms waiting for the CPU lane** |
| GPU1 | ~27 ms compute, **~28 ms waiting at the all-reduce** |
| Drafter | ~4–5 ms |

## Lower bounds of the parts, per step

| Part | Calculation | Lower bound |
|---|---|---|
| GPU memory | per GPU ~4.4 GB dense weights + ~3 GB expert halves at 1,078 GB/s (HBM at 1053 MHz) | ~7 ms |
| CPU memory | ~100 distinct RAM experts × 8.6 MB = 0.86 GB, 0.43 GB per socket from local RAM at ~55 GB/s (68 theoretical) | ~8 ms (6.3 theoretical) |
| CPU compute | IQ1_S unpack + dot runs at ~15–18 GB/s of weights per socket on AVX2 (measured offline, #4): 0.43 GB per socket ≈ **~25 ms** | **this is the bottleneck today** |
| CPU↔GPU transfers | ~90 KB each way per layer, 40 layers, PCIe latency ~10–30 µs | ~2 ms |
| All-reduces | 80 per step, ~90 KB each, latency-bound | ~1–2 ms |
| Drafter, sampling, host | | ~2–3 ms |

Today the CPU lane is **bound by IQ unpacking, not by memory**: IQ1_S decodes at ~15–18 GB/s per socket while DDR4 delivers ~55. That matches the ~21–25 ms of lane time per step. The headroom (~3×) needs cheaper-to-decode representations (e.g. `iq1x` ~30 GB/s, `q4x` ~42–50 GB/s) or faster IQ kernels, and recoding costs RAM, which is nearly full.

## Why the physical limit is out of reach

Pure physics gives max(GPU ~7, CPU ~7) + transfers ~3 + rest ~2 ≈ **14 ms per step, ~190 tok/s**. It is not reachable:
1. **No kernel hits 100 % bandwidth.** At ~4 rows per step V100 kernels are latency-bound (50–70 % of HBM in practice), DDR4 gives 75–85 % in practice, and IQ unpacking plus per-layer thread barriers cost more.
2. **The 40 layers are strictly sequential.** Each layer runs routing → CPU input → CPU compute → result back → all-reduce. Overlap is only possible inside a layer.
3. **Fixed latency:** more than 160 synchronisation points per step cost ~3–5 ms regardless of size.
4. **Serial parts:** drafter → verify → sampling depend on each other.

## The steps up (at 2.7 tokens per step)

| Stage | Step time | tok/s |
|---|---|---|
| Today | ~62 ms | ~43 |
| CPU lane at ~12 ms (cheaper-to-decode formats / faster IQ kernels, NUMA-local) | ~50 ms | ~54 |
| + partial overlap inside each layer (the next layer needs the MoE result, so only the GPU's own expert work can hide the CPU) | ~44 ms | ~61 |
| + GPU overhead ~28 → ~20 ms (fusions, fewer syncs) | ~36 ms | ~75 |
| + better drafting (3.3 instead of 2.7 tokens per step) | ~36 ms | ~90 |
| Physics (unreachable) | ~14 ms | ~190 |

**Target: 75–90 tok/s for one user, 100 as a stretch.** It needs all three levers at once: a ~2× cheaper CPU lane (faster IQ kernels plus cheaper-to-decode formats for hot experts, within the RAM budget), less GPU overhead, and more tokens per step.

## Two users

A second conversation adds rows and distinct experts per step on both the CPU and the GPUs. Dense weights are read once per step for both, so total throughput rises as long as the CPU lane keeps up. Today: 55 tok/s total instead of 2 × 42. Once the CPU lane stops being the bottleneck, 2 × 45 looks plausible (estimate).

## Prefill

On agent turns (cache hit, ~2.6K new tokens) prefill is bound by GPU expert compute (~60 %) and attention (~25 %), not by PCIe (0.4–0.85 s of copy waits per turn). Layers 0–19 split the FFN 3:6 between the GPUs, so GPU1 carries two thirds. Levers: balance, fewer FP16 reconstructions of attention/indexer weights, expert kernels by group size, correct YOCO. A proper ceiling needs a per-GPU, per-layer profile (next test window).
