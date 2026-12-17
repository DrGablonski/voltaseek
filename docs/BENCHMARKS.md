# Benchmarks

Production build as of Dec 17, 2026 (routing level L1).

| Metric | Value | Source |
|---|---|---|
| Decode thinking / code / edit (engine) | 46.3 / 56.3 / 77.4 tok/s | fixed benchmark, fenced window |
| Decode in agent traffic | 42–45 tok/s | load generator + production logs |
| Step | ~62–70 ms, ~2.7 tokens | per-request anatomy line |
| CPU lane per step | ~21–25 ms (production), 36.5 ms (benchmark) | anatomy |
| Share of expert calls on the CPU | 10–11 % | anatomy |
| Two users | ~55 tok/s total in paired steps | two-client run |
| Prefill, agent turn (cache hit, ~2.6K new) | 718–726 tok/s, TTFT median 3.5 s | agent bench |
| Short turns (71 / 131 / 212 new tokens) | 0.79 / 1.09 / 1.54 s | small-turn bench |
| Cold, 20K | ~690 tok/s (28.7 s for 19,902 tokens) | |
| Long read, 183K | ~1,000 tok/s | production log |
| Right after a boot | prefill ~40 % slower until hot experts are back in VRAM | |

## Profiles

- **Decode:** GPU0 (leader) 55 ms per window, of which ~27 ms waiting for the CPU lane; GPU1 done after 27 ms, then ~28 ms at the all-reduce.
- **CPU lane:** 1.34 ms per call, 95 % inside the thread pool; gate/up 62 %, down 34 %, quantisation < 0.5 %, waits ~3.5 %.
- **Prefill** (1–3K turns): ~60 % GPU expert compute, ~25 % attention, ~6 % routing; copy waits 0.4–0.85 s per turn; the CPU computes 9–12K thin picks in parallel in 1.5–2.3 s.
- **Two users** (310 s run): 28 % both answering, 15 % solo decode, 56 % prefill and other, 1 % idle.

## Method

- Measure only in a fenced window (no other traffic).
- After every warm start, run one warm-up pass first.
- Decode is noisy: control, candidate twice, control; decide against both controls. Prefill noise is ~1 %.
- Server-side "generated in" includes time waiting for another conversation's prefill, and the anatomy line counts multi-step drafts per step. Neither is a pure decode number.

## Offline CPU-lane bench (no GPU)

From the repository root on x86-64 Linux with AVX2, point `MAYA_GGML_DIR` at a local llama.cpp checkout
(`LLAMA_CPP_COMMIT` in `engine/setup.py`). The tests use synthetic weights and need no model or CUDA toolkit.

```bash
cmake -S engine -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DMAYA_ENABLE_CUDA=OFF -DMAYA_NATIVE_EXPERTS=ON -DMAYA_BUILD_TESTS=ON \
  -DMAYA_PORTABLE=ON -DMAYA_GGML_DIR=/path/to/llama.cpp
cmake --build build/cpu --target ds4_cpu_tests -j 8
ctest --test-dir build/cpu -j 4 --output-on-failure -R ds4_
build/cpu/ds4_lane_bench --check --experts 8 --formats iq1_s,iq2_xxs,iq2_xs,iq2_s
build/cpu/ds4_lane_bench --experts 8 --formats iq1_s,iq2_xxs,iq2_xs,iq2_s
```

`--check` compares the selected formats with a double-precision reference. CI timings are informational.
For a per-socket measurement on the Broadwell box, prefix the timing command with `numactl -N0 -m0`
and append `--threads 14`. Follow the warm-up and control order above.
