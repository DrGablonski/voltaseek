# Roadmap

**Goal: push DeepSeek-V4.1-Flash to the limit of this box (2× V100, 2× Broadwell), measured on real production traffic:** coding agents with long contexts, frequent cache hits, two or more users at once. Quality stays lossless relative to the approved baseline (routing level L1). Anything lossy needs a measurement and an explicit decision.

Principle: **every idea gets implemented and measured, even if it promises 1–5 %.** Small wins add up. Decisions follow measurements, not estimates. Every change lands behind its own switch (default off), is A/B-measured on the real box, and is only enabled if it wins.

## Targets

| Metric | Today | Target | Measured with |
|---|---|---|---|
| Decode, one user | 42–45 tok/s | **75–90**, stretch 100 ([CEILING.md](CEILING.md)) | engine tok/s, per-step anatomy |
| Decode, two users | ~55 total (~27 each) | **≥ 45 each** | multi-agent load generator, 2 clients |
| Prefill, agent turn on cache hit (~2.6K new) | ~720 tok/s | **≥ 1,000 tok/s** lossless, stretch 1,200 | agent bench |
| TTFT, agent turn (warm) | 3.5 s median | **≤ 2.5 s**, stretch 2 s | agent bench |
| TTFT, short turn (≤ 200 new tokens) | 0.8–1.5 s | **< 0.5 s** | small-turn bench |
| Fixed overhead per turn (server + engine) | ~1.6 s | **< 0.4 s** | TTFT at zero new tokens |
| Long read (~180K) | ~1,000 tok/s | **≥ 1,500 tok/s** | engine read time |
| Cold read, 20K | ~690 tok/s | **≥ 1,200 tok/s** | engine read time |
| Unexpected full re-reads | several per day | **0** | reuse-check event log |
| Pause of user B while user A's prompt is read | up to ~7 s | **≤ 2 s** | gaps between stream events |
| Context per slot | 262K, 2 slots | **4 slots × 350K** | engine start |
| Correctness | — | pair = solo bit-exact, needle test passes | pair check, `--opt15-check`, needle |

## Phases

### Phase 0: bugs out
- [ ] Roll out B1–B3 ([BUGS.md](BUGS.md)) and the cache fix B4
- [ ] B7: stop client system-prompt churn, verify in the reuse log

### Phase 1: measure opt15 and live switches
Every switch alone, then the winners together (guide: `OPT15.md` on branch `opt15`):
- [ ] #1 YOCO mask (B5), #2 causal DraftCost (B6), #3 shared TP prefetch (recovers the overlap B2's fix cost)
- [ ] #4 indexer weights once per chunk, #5 IQ experts by group size, #6 attention FP16 once per layer, #9 top-k filter
- [ ] #7 heat only from cold prompts, #8 time-budgeted prompt pieces, #10 paired verification, #11 batch-invariance test
- [ ] Knobs: `DS4_FAT_ROWS`, `DS4_ATTN_SLAB_MB` / `DS4_W16_MB`, `DS4_SESSION_SWAP_PREFILL`, read piece/share, settle time
- [ ] TP 4:5 on layers 0–19, once every path is verified to support it
- [ ] Lossy, decision needed: `DS4_PROMPT_ROUTE_PRIOR=0.5` (+18 % prefill measured) with a needle test

### Phase 2: the CPU lane, decode's critical path
Today GPU0 waits ~27 of ~62 ms per step for the CPU and GPU1 is idle ~28 ms. Target: lane ≤ 12 ms and hidden behind GPU work.
- [ ] CPU kernels at memory bandwidth: single-pass IQ1/IQ2/q4x, fused SwiGLU + activation quantisation, prefetch
- [ ] NUMA-local workers: each socket only reads its own row half
- [ ] **Each socket feeds "its" GPU** (socket 0 → GPU0 over x8, socket 1 → GPU1 over x16), matching the TP split. This removes the detour through the leader and the one-sided wait.
- [ ] Overlap instead of waiting: GPU work of the layer keeps running while the CPU computes, and the CPU result is collected as late as possible
- [ ] Fewer CPU experts for the same VRAM: placement by real load, recode cache by time saved per byte
- [ ] Expected: ~54 tok/s (faster lane alone) to ~80 tok/s (lane hidden)

### Phase 3: GPU side and drafting
- [ ] GPU overhead per step ~28 → ~18 ms: fewer syncs, fusions (all-reduce + residual + RMSNorm + Q8), CUDA graphs over more of the step
- [ ] Balance TP in decode as well (GPU1 waits at the all-reduce today)
- [ ] More tokens per step: 2-branch tree verify, stronger drafter, cost pruning. Every +0.3 tokens per step ≈ +10 %.
- [ ] Target: 80–110 tok/s single user

### Phase 4: prefill and TTFT
- [ ] Fixed per-turn overhead ~1.6 s → < 0.4 s: rendering, tokenising, restore, piece start
- [ ] Per-GPU, per-layer prefill profile with real DMA byte counts, then targeted kernel and balance work
- [ ] Resume point on cancel: keep what was already read when a request is cancelled mid-prompt
- [ ] Shared prefixes across sessions (same agent system prompt computed once), warm harness prefix across restarts
- [ ] Adaptive CPU/GPU split in prefill (`k_eff`, cost-based cut)

### Phase 5: more users, more context
- [ ] 4 slots × 350K at unchanged single-user speed
- [ ] Scheduling: time-budgeted reads, never pause the other answer longer than 2 s
- [ ] Cheaper shared steps: paired verification, shared expert groups across conversations

### Phase 6: engineering
- [ ] Trim `engine/` to what `maya-ds4` needs, own CMake project
- [ ] CI: build + CPU kernel tests on every push (GPU tests on the real box)
- [ ] Per-turn metrics (prefill, TTFT, decode, cache hits, lane time) exported continuously
- [ ] Automatic pair-vs-solo and needle test before every rollout
