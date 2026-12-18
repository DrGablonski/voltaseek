// IQ1_S's rows (DS4_IQ1_FAST off and on) and recodes iq1x and iq1_lut against the original AVX2 rows and ggml-cpu's dot,
// bit for bit, 1-16 tokens. Like ds4_iq1_bench, include the kernels to reach both paths in one process. --bench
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
    const void* act[16];

    Rows(int n, int rows) : n(n), rows(rows), rb(ggml_row_size(GGML_TYPE_IQ1_S, n)), xb(gg::iq1x_row_bytes(n)),
                          raw(rb * rows), rec(xb * rows), q(16 * n / QK_K) {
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
        for (int t = 0; t < 16; ++t) {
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
        std::vector<uint8_t> lut(gg::iq_cpu_iq1_lut_row_bytes(n) * ((rows + 15) / 16 * 16));
        gg::iq_cpu_iq1_lut_convert(raw.data(), rb, rows, n, lut.data());
        for (int nt = 1; nt <= 16; ++nt) {
            std::vector<float> ref(rows * 16, -7.f), old = ref, got = ref;
            float *op[16], *gp[16];
            for (int t = 0; t < nt; ++t) {
                op[t] = old.data() + t * rows + r0;
                gp[t] = got.data() + t * rows + r0;
                for (int r = r0; r < r1; ++r)
                    dot(n, &ref[t * rows + r], 0, raw.data() + r * rb, 0, act[t], 0, 1);
            }
            gg::iq1_lut_rows(lut.data(), nullptr, n, act, nt, gp, nullptr, r0, r1);
            if (std::memcmp(ref.data(), got.data(), got.size() * sizeof(float))) {
                std::fprintf(stderr, "iq1_lut mismatch n=%d nt=%d\n", n, nt);
                return false;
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
        // Both matrices, non-tile-aligned range, clipped and unclipped epilogues.
        gg::IqCpu f{};
        f.n_embd = n;
        std::vector<float> a(16 * rows, -7.f), b = a;
        float *ap[16], *bp[16];
        for (int t = 0; t < 16; ++t) {
            ap[t] = a.data() + t * rows;
            bp[t] = b.data() + t * rows;
        }
        for (float limit : {0.f, 1.f}) {
            // Different gate/up inputs. The up matrix starts one tile later.
            gg::iq_cpu_iq1x_gate_up(f, rec.data(), rec.data() + 16 * xb, act, 16, ap, r0, r1 - 16, limit);
            gg::iq_cpu_iq1_lut_gate_up(f, lut.data(), lut.data() + 16 * gg::iq_cpu_iq1_lut_row_bytes(n),
                                       act, 16, bp, r0, r1 - 16, limit);
            if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float))) return false;
        }
        return true;
    }

    void bench(int threads, const std::vector<int>& pin) const {
        using Clock = std::chrono::steady_clock;
        constexpr int job = 64;
        std::vector<float> y(4 * rows);
        maya::ds4::Pool pool(threads - 1, pin, 20000);
        const bool lut_on = gg::iq_cpu_iq1_lut_enabled() && n == 5120;
        std::vector<uint8_t> lut;
        if (lut_on) {
            lut.resize(gg::iq_cpu_iq1_lut_row_bytes(n) * rows);
            gg::iq_cpu_iq1_lut_convert(raw.data(), rb, rows, n, lut.data());
        }
        for (int kind = 0; kind < (lut_on ? 3 : 2); ++kind) {
            const bool x = kind == 1;
            const auto fn = x ? gg::iq1x_rows_n : gg::iq1s_rows_n;
            const auto& w = kind == 2 ? lut : x ? rec : raw;
            for (int nt = 1; nt <= 4; ++nt) {
                auto pass = [&] {
                    pool.run(rows / job, [&](int j) {
                        float* out[4];
                        for (int t = 0; t < nt; ++t) out[t] = y.data() + t * rows + j * job;
                        if (kind == 2)
                            gg::iq1_lut_rows(w.data(), nullptr, n, act, nt, out, nullptr, j * job, (j + 1) * job);
                        else fn(w.data(), x ? xb : rb, n, act, nt, out, j * job, (j + 1) * job);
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
                            kind == 2 ? "iq1_lut" : x ? "iq1x" : "iq1_s", n, nt, threads, 1e9 * times[0] / blocks, 1e9 * times[2] / blocks,
                            w.size() * 1e-9 / times[0], w.size() * 1e-9 / times[2]);
            }
        }
    }
};

}  // namespace

int main(int argc, char** argv) {
    if (!gg::isa().f16c) return 77;
    ggml_cpu_init();
    const bool lut = gg::iq_cpu_iq1_lut_enabled(), fast = gg::iq_cpu_iq2_fast_enabled();
    gg::iq_cpu_switches(1, 0);
    if (!gg::iq_cpu_iq1_lut_enabled() || gg::iq_cpu_iq2_fast_enabled()) return 1;
    gg::iq_cpu_switches(0, 1);
    if (gg::iq_cpu_iq1_lut_enabled() || !gg::iq_cpu_iq2_fast_enabled()) return 1;
    gg::iq_cpu_switches(-1, -1);
    if (lut != gg::iq_cpu_iq1_lut_enabled() || fast != gg::iq_cpu_iq2_fast_enabled()) return 1;
    for (int m : {3, 0, 1, 2}) {
        gg::g_iq1_fma = m;
        if (gg::own_check(GGML_TYPE_IQ1_S)) break;
        gg::g_iq1_fma = -1;
    }
    if (gg::g_iq1_fma < 0 || !gg::iq_cpu_iq1_lut_ok(GGML_TYPE_IQ1_S)) return 1;
    for (int n : {256, 2304, 5120, 5376})
        if (!Rows(n, 72).check()) return 1;
    std::puts("IQ1_S, iq1x and iq1_lut: bit-exact (1-16 tokens)");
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
