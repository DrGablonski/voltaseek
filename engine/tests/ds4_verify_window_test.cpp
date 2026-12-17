// Device parity for the sampled DS4 window. The reference materializes
// each point as a SpecList and draws the last row in a separate launch.
#include "maya/kernels/sampler.hpp"
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <random>

namespace {
void check(cudaError_t e) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "CUDA failure %s\n", cudaGetErrorString(e));
    std::exit(1);
}

template <class T>
T* alloc(int n) {
    T* p = nullptr;
    check(cudaMallocManaged(&p, sizeof(T) * n));
    return p;
}
}  // namespace

int main() {
    using namespace maya::kernels;
    constexpr int W = 16, V = 4099, H = 17;
    float* logits = alloc<float>(W * V);
    float* bias = alloc<float>(V);
    int* hist = alloc<int>(W * H);
    SpecList* q = alloc<SpecList>(W);
    int* d = alloc<int>(W);
    int* ref = alloc<int>(W);
    int* got = alloc<int>(W);
    std::mt19937 rng(1749);
    int total = 0;
    for (int mode = 0; mode < 4; ++mode) {
        for (int i = 0; i < W * V; ++i)
            logits[i] = mode == 0 ? 1.f : (int(rng() % 600) - 300) / 64.f;
        for (int i = 0; i < V; ++i) bias[i] = i % 53 ? 0.f : 3.5f;
        for (int i = 0; i < W * H; ++i) hist[i] = i % 4 ? int(rng() % 128) : -1;
        SamplerParams p;
        p.top_k = mode == 1 ? 1 : mode == 2 ? 20 : 64;
        p.top_p = mode == 0 ? 1.f : .91f;
        p.temperature = mode == 0 ? 1.f : .75f;
        p.min_p = mode == 3 ? .05f : 0.f;
        if (mode >= 2) {
            p.penalty_last_n = H;
            p.penalty_repeat = 1.2f;
            p.penalty_freq = .3f;
            p.penalty_present = .2f;
            p.logit_bias = bias;
        }
        for (int n = 0; n < W; ++n) {
            for (int prefix = 0; prefix <= n; ++prefix) {
                p.seed = rng();
                p.counter = (uint64_t(1) << 32) - 5 + prefix;
                for (int i = 0; i < n; ++i) {
                    const int a = int(rng() % 64), b = (a + 9) % 64;
                    q[i].n = i < prefix ? 2 : 1;
                    q[i].ids[0] = a;
                    q[i].ids[1] = b;
                    q[i].p[0] = i < prefix ? .75 : 1.;
                    q[i].p[1] = .25;
                    d[i] = i < prefix && (rng() % 4 == 0) ? b : a;
                }
                const int* h = p.penalty_last_n ? hist : nullptr;
                sample_verify(logits, n, V, p, q, d, ref, nullptr, h, H);
                auto last = p;
                last.counter += n;
                sample_tokens(logits + n * V, 1, V, h ? h + n * H : nullptr, H, last, ref + n, nullptr);
                check(cudaDeviceSynchronize());
                // Poison unused distributions. They must never influence the suffix.
                for (int i = prefix; i < n; ++i) q[i].ids[0] = V - 1;
                sample_verify_window(logits, n, V, p, prefix ? q : nullptr, prefix, n ? d : nullptr, got, nullptr, h, H);
                check(cudaDeviceSynchronize());
                for (int i = 0; i <= n; ++i) {
                    if (got[i] != ref[i] || got[i] < 0 || got[i] >= V) {
                        std::fprintf(stderr, "mismatch mode=%d n=%d prefix=%d row=%d expected=%d got=%d\n",
                                     mode, n, prefix, i, ref[i], got[i]);
                        return 1;
                    }
                    ++total;
                }
            }
        }
    }
    check(cudaFree(got));
    check(cudaFree(ref));
    check(cudaFree(d));
    check(cudaFree(q));
    check(cudaFree(hist));
    check(cudaFree(bias));
    check(cudaFree(logits));
    std::printf("PASS %d rows\n", total);
    return 0;
}
