<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <img alt="voltaseek" src="assets/logo-light.svg" width="420">
</picture>

**DeepSeek-V4.1-Flash — a ~750B-parameter MoE — running at interactive speed on ~$1.5k of used 2016-era server hardware.**

Two Tesla V100 16 GB · two Xeon E5-2680 v4 (Broadwell) · 160 GB DDR4 · one HPE DL380 Gen9

</div>

---

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/speed-dark.svg">
  <img alt="Speed today vs. goal. Decode one user: stock engine 20–23 tok/s, voltaseek 42–45, goal 75–90. Decode two users total: voltaseek 69–76 tok/s (69 sustained with two real coding agents, 76 in the warm benchmark), goal 2 × 45. Prefill on an agent turn with a cache hit: ~720 tok/s, goal at least 1,000. Long read of ~180K tokens: ~1,000 tok/s, goal at least 1,500." src="assets/speed-light.svg">
</picture>

Measured on the box, Dec 17, 2026. Solid bars: `main`, which is what runs in production. Hatched: the goal. Details in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

The model is ~140 GB at ~1.7 bits/weight (unsloth `UD-IQ1_M`). Only 32 GB fit in VRAM, so most experts live in system RAM and are computed by a **CPU expert lane** on two 2016 Xeons, while the GPUs run attention, the shared expert and the hottest ~10 % of routed experts. Everything else in this repo is about making that split fast: kernels, placement, overlap, speculative decoding, caching for agent workloads, and correctness under two concurrent users.

voltaseek is a fork of [Project Maya](https://github.com/mw00/project-maya) (v1.2.17) specialised for one model on one kind of box. It serves real traffic: Claude Code, agents, long contexts, two users at once.

## Where the time goes

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/decode-step-dark.svg">
  <img alt="One decode step before the decode pipeline: 28 ms GPU work, 27 ms GPUs idle waiting for the CPU lane, 4.5 ms drafter, 2.5 ms other; target 36 ms" src="assets/decode-step-light.svg">
</picture>

A decode step produces ~2.7 tokens (DSpark drafts + exact verification). Before the decode pipeline (chart above, Dec 17) the GPUs sat idle for almost half of every step, waiting for the CPU lane, which computes only ~11 % of the expert calls but on 2016-era cores. That is the main lever. The lane is bound by unpacking the 1–2-bit IQ weights (~17 GB/s per socket), not by DDR4 (~55 GB/s), so faster kernels and cheaper-to-decode formats for hot experts are where the time is. The engine already overlaps GPU and CPU inside each layer, but the GPU has too little of its own work there to hide the lane; beyond a shorter lane, the next step is pipelining two halves of each step so the GPU and the CPU work on different tokens at once.

## How far this hardware can go

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/ceiling-dark.svg">
  <img alt="Single-user decode: 43 tok/s today, 53 with a shorter CPU lane, 69 with GPU and CPU pipelined over two halves of each step, 87 with a leaner GPU path, 100 with better drafting, physical limit 190 (unreachable)" src="assets/ceiling-light.svg">
</picture>

The full derivation (HBM at 1,078 GB/s per GPU after a memory overclock, ~55 GB/s per NUMA node, PCIe x8/x16 latencies, 80 all-reduces per step) is in [docs/CEILING.md](docs/CEILING.md).

## What is in here

| | |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | How the engine runs the model: TP2 across two V100s, CPU expert lane, VRAM expert cache, YOCO prefill, DSpark drafting, restore points, two-user scheduling |
| [docs/HARDWARE.md](docs/HARDWARE.md) | The box: NUMA, PCIe topology, HBM overclock, memory layout |
| [docs/CEILING.md](docs/CEILING.md) | What the hardware can do in theory and in practice |
| [docs/BUGS.md](docs/BUGS.md) | Correctness bugs found on the way (including ones that affect upstream) |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Targets for production traffic and the plan to reach them |
| [docs/HISTORY.md](docs/HISTORY.md) | Three days of optimisation, what worked and what didn't |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Numbers, profiles and how they were measured |
| [engine/](engine) | The engine (`engine/src/ds4`) and server (`engine/serve`) |

## Contributing

Open tasks with their issue, whether they need the GPU box, and who has them: [docs/ROADMAP.md#open-tasks](docs/ROADMAP.md#open-tasks). CPU-lane work is testable without GPUs (label `cpu-only`); the maintainer times it on the real box. Rules: [CONTRIBUTING.md](CONTRIBUTING.md).

## Build

```bash
cd engine
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
      -DMAYA_NATIVE_EXPERTS=ON -DMAYA_BUILD_TESTS=OFF \
      -DMAYA_GGML_DIR=/path/to/llama.cpp   # commit pinned in engine/setup.py (LLAMA_CPP_COMMIT)
cmake --build build --target maya-ds4
```

Volta (sm_70) needs CUDA 12.x. CI builds `maya-ds4` for sm_70 on every push ([.github/workflows/build.yml](.github/workflows/build.yml)). Running it needs the model files and the packing steps from Project Maya ([engine/docs/maya/README.md](engine/docs/maya/README.md)).

## Status

Work in progress, moving fast. `main` is what runs in production. New optimisations land behind environment switches (default off) and are only enabled after an A/B measurement on the real box.

## License

MIT, as Project Maya ([LICENSE](LICENSE)). The DeepSeek weights have their own license ([engine/LICENSE.deepseek-v41](engine/LICENSE.deepseek-v41)).
