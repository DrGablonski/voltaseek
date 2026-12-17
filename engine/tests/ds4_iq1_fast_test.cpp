// IQ1_S's rows (DS4_IQ1_FAST off and on) and its 2-bit recode iq1x against the original AVX2 rows and ggml-cpu's dot,
// bit for bit, 1-8 tokens. Like ds4_iq1_bench, include the kernels to reach both paths in one process. --bench
// --threads N streams 32 gate/up or down matrices in the lane's 64-row jobs.
//   numactl -N0 -m0 ./ds4_iq1_fast_test --bench --threads 18
#include "../src/ds4/ds4_iq_cpu.cpp"
#include "../src/ds4/ds4_pool.hpp"

#include <random>

#if defined(IQ_X86) && defined(MAYA_NATIVE_EXPERTS)
namespace gg = maya::ds4::gguf;
namespace {

struct Rows {
    int n, rows;
    size_t rb, xb;
    std::vector<uint8_t> raw, rec;
    std::vector<block_q8_K> q;
    const void* act[8];

    Rows(int n, int rows) : n(n), rows(rows), rb(ggml_row_size(GGML_TYPE_IQ1_S, n)), xb(gg::iq1x_row_bytes(n)),
                          raw(rb * rows), rec(xb * rows), q(8 * n / QK_K) {
        std::mt19937 rng(761 + n);
        for (auto& b : raw) b = (uint8_t) rng();
        std::uniform_real_distribution<float> scale(0.0005f, 0.02f);
        for (size_t i = 0; i < raw.size(); i += sizeof(block_iq1_s)) {
            const auto d = ggml_fp32_to_fp16(scale(rng));
            std::memcpy(raw.data() + i, &d, sizeof d);
        }
        gg::iq_cpu_iq1x_convert(raw.data(), rb, rows, n, rec.data());
        std::normal_distribution<float> normal;
        std::vector<float> x(n);
        for (int t = 0; t < 8; ++t) {
            for (float& v : x) v = normal(rng) * (rng() % 64 ? 1.f : 20.f);
            auto* p = q.data() + t * (n / QK_K);
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x.data(), p, n);
            act[t] = p;
        }
    }

    bool check() const {
        constexpr int r0 = 3;
        const int r1 = rows - 2;
        const auto dot = ggml_get_type_traits_cpu(GGML_TYPE_IQ1_S)->vec_dot;
        for (int nt = 1; nt <= 8; ++nt) {
            std::vector<float> ref(rows * 8, -7.f), old = ref, got = ref;
            float *op[8], *gp[8];
            for (int t = 0; t < nt; ++t) {
                op[t] = old.data() + t * rows + r0;
                gp[t] = got.data() + t * rows + r0;
                for (int r = r0; r < r1; ++r)
                    dot(n, &ref[t * rows + r], 0, raw.data() + r * rb, 0, act[t], 0, 1);
            }
            for (bool x : {false, true}) {
                std::fill(old.begin(), old.end(), -7.f);
                std::fill(got.begin(), got.end(), -7.f);
                const auto* w = x ? rec.data() : raw.data();
                (x ? gg::iq1x_short_rows : gg::iq1s_short_rows)(w, x ? xb : rb, n, act, nt, op, r0, r1);
                (x ? gg::iq1x_rows_n : gg::iq1s_rows_n)(w, x ? xb : rb, n, act, nt, gp, r0, r1);
                if (std::memcmp(old.data(), got.data(), got.size() * sizeof(float)) ||
                    std::memcmp(ref.data(), got.data(), got.size() * sizeof(float))) {
                    std::fprintf(stderr, "%s mismatch n=%d nt=%d\n", x ? "iq1x" : "iq1_s", n, nt);
                    return false;
                }
            }
        }
        return true;
    }

    void bench(int threads, const std::vector<int>& pin) const {
        using Clock = std::chrono::steady_clock;
        constexpr int job = 64;
        std::vector<float> y(4 * rows);
        maya::ds4::Pool pool(threads - 1, pin, 20000);
        for (bool x : {false, true}) {
            const auto fn = x ? gg::iq1x_rows_n : gg::iq1s_rows_n;
            const auto& w = x ? rec : raw;
            for (int nt = 1; nt <= 4; ++nt) {
                auto pass = [&] {
                    pool.run(rows / job, [&](int j) {
                        float* out[4];
                        for (int t = 0; t < nt; ++t) out[t] = y.data() + t * rows + j * job;
                        fn(w.data(), x ? xb : rb, n, act, nt, out, j * job, (j + 1) * job);
                    });
                };
                pass();
                double times[5];
                for (double& s : times) {
                    const auto start = Clock::now();
                    pass();
                    s = std::chrono::duration<double>(Clock::now() - start).count();
                }
                std::sort(times, times + 5);
                const double blocks = rows * (n / QK_K);
                std::printf("%s k=%d nt=%d threads=%d min/median %.3f/%.3f ns/block %.3f/%.3f GB/s (weight bytes)\n",
                            x ? "iq1x" : "iq1_s", n, nt, threads, 1e9 * times[0] / blocks, 1e9 * times[2] / blocks,
                            w.size() * 1e-9 / times[4], w.size() * 1e-9 / times[2]);
            }
        }
    }
};

}  // namespace

int main(int argc, char** argv) {
    if (!gg::isa().f16c) return 77;
    ggml_cpu_init();
    for (int m : {3, 0, 1, 2}) {
        gg::g_iq1_fma = m;
        if (gg::own_check(GGML_TYPE_IQ1_S)) break;
        gg::g_iq1_fma = -1;
    }
    if (gg::g_iq1_fma < 0 || !gg::iq1x_check()) return 1;
    for (int n : {256, 2304, 5120, 5376})
        if (!Rows(n, 72).check()) return 1;
    std::puts("IQ1_S and iq1x: bit-exact (1-8 tokens)");
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        int threads = 1;
        if (argc == 4 && std::strcmp(argv[2], "--threads") == 0) threads = std::atoi(argv[3]);
        if (threads < 1) return 2;
        std::vector<int> pin;
#if defined(__linux__)
        cpu_set_t allowed;
        if (sched_getaffinity(0, sizeof allowed, &allowed) == 0) {
            for (int c = 0; c < CPU_SETSIZE; ++c)
                if (CPU_ISSET(c, &allowed)) pin.push_back(c);
            if ((int) pin.size() < threads) return 2;
            maya::ds4::os::pin_self(pin.front());
            pin.erase(pin.begin());
        }
#endif
        Rows(5120, 32 * 2304).bench(threads, pin);
        Rows(2304, 32 * 5120).bench(threads, pin);
    }
}
#else
int main() { return 77; }
#endif
