// IQ2 decode rows and the 4-bit recodes q4x / q4x16 (both sources) vs ggml-cpu, bit for bit, 1-16 tokens. Run the same inputs
// with DS4_IQ2_FAST and DS4_Q4X_FAST off and on.
// --bench --threads N: stream whole expert matrices through the lane's 64-row jobs (weight GB/s, not counting
// activations or multiplying by tokens). Pin to a socket with numactl -N0 -m0.
#include "../src/ds4/ds4_gguf_cpu.hpp"
#include "../src/ds4/ds4_pool.hpp"
#include "maya/kernels/cpu/pool.hpp"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace gg = maya::ds4::gguf;
namespace {
struct Format {
    ggml_type type;
    const char* name;
    int recode;
};
constexpr Format formats[] = {{GGML_TYPE_IQ2_XXS, "iq2_xxs", 0}, {GGML_TYPE_IQ2_XS, "iq2_xs", 0},
                              {GGML_TYPE_IQ2_S, "iq2_s", 0}, {GGML_TYPE_IQ2_XXS, "q4x", 8},
                              {GGML_TYPE_IQ2_XS, "q4x16", 16}, {GGML_TYPE_IQ2_S, "q4x16_s", 16}};

bool run(Format fmt, int n, maya::ds4::Pool* pool) {
    const bool bench = pool != nullptr;
    const size_t rb = ggml_row_size(fmt.type, n), bb = ggml_type_size(fmt.type);
    const size_t stride = fmt.recode == 8 ? gg::iq_cpu_q4x_row_bytes(n)
                          : fmt.recode == 16 ? gg::iq_cpu_q4x16_row_bytes(n) : rb;
    const int rows = bench ? (n == 5120 ? 2304 : 5120) : 19;
    const int matrices = bench ? 1 + (64 << 20) / (stride * rows) : 1;
    const int total = matrices * rows;
    std::mt19937 rng(1234);
    std::vector<uint8_t> raw(rb * total), packed;
    for (auto& b : raw) b = (uint8_t) rng();
    for (size_t i = 0; i < raw.size(); i += bb) {
        static constexpr uint16_t edge[] = {0, 0x8000, 1, 0x03ff, 0x0400, 0x7bff};
        uint16_t d = ggml_fp32_to_fp16(0.001f * (1 + rng() % 16));
        if (!bench && rng() % 3 == 0) d = edge[rng() % 6];
        std::memcpy(&raw[i], &d, 2);
    }
    if (fmt.recode) {
        packed.resize(stride * total);
        if (fmt.recode == 8) gg::iq_cpu_q4x_convert(raw.data(), rb, total, n, packed.data());
        else gg::iq_cpu_q4x16_convert(fmt.type, raw.data(), rb, total, n, packed.data());
    }
    gg::IqCpu f{};
    f.td = fmt.type;
    f.n_ff = n;
    f.d_row = stride;
    const auto down = fmt.recode == 8 ? gg::iq_cpu_q4x_down : fmt.recode == 16 ? gg::iq_cpu_q4x16_down : gg::iq_cpu_down;
    const auto* w = fmt.recode ? packed.data() : raw.data();
    const size_t ab = ggml_row_size(GGML_TYPE_Q8_K, n);
    std::vector<uint8_t> a(ab * 16);
    std::vector<float> x(n), got(16 * total, -7.f);
    const void* act[16];
    float* out[16];
    for (int t = 0; t < 16; ++t) {
        for (auto& v : x) v = (int(rng() % 2001) - 1000) * 0.001f;
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x.data(), a.data() + t * ab, n);
        act[t] = a.data() + t * ab;
        out[t] = got.data() + t * total;
    }
    if (!bench) {
        std::vector<float> ref(got.size());
        const auto dot = ggml_get_type_traits_cpu(fmt.type)->vec_dot;
        for (int nt = 1; nt <= 16; ++nt) {
            std::fill(got.begin(), got.end(), -7.f);
            std::fill(ref.begin(), ref.end(), -7.f);
            down(f, w, act, nt, out, 3, 18);
            for (int t = 0; t < nt; ++t)
                for (int r = 3; r < 18; ++r)
                    dot(n, &ref[t * rows + r], 0, raw.data() + r * rb, 0, act[t], 0, 1);
            if (std::memcmp(got.data(), ref.data(), got.size() * sizeof(float))) {
                std::fprintf(stderr, "%s width %d nt %d differs from ggml\n", fmt.name, n, nt);
                return false;
            }
        }
        return true;
    }

    for (int nt = 1; nt <= 4; ++nt) {
        auto pass = [&] {
            pool->run(total / 64, [&](int j) { down(f, w, act, nt, out, 64 * j, 64 * (j + 1)); });
        };
        pass();   // (including the lane's one-time bit checks and choice of rows)
        const auto warm = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - warm < std::chrono::milliseconds(50)) pass();
        double ns[7];
        for (auto& dt : ns) {
            const auto start = std::chrono::steady_clock::now();
            pass();
            dt = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count();
        }
        std::sort(ns, ns + 7);
        const double blocks = total * (n / 256);
        std::printf("%-8s %dx%d threads %d nt %d ns/block min/median %.2f %.2f GB/s best/median %.2f %.2f\n", fmt.name,
                    rows, n, pool->size(), nt, ns[0] / blocks, ns[3] / blocks, stride * total / ns[0], stride * total / ns[3]);
    }
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    int threads = 0;
    if (argc == 4 && !std::strcmp(argv[1], "--bench") && !std::strcmp(argv[2], "--threads")) {
        threads = std::atoi(argv[3]);
        if (threads <= 0) return 2;
    } else if (argc != 1) return 2;
    ggml_cpu_init();
    if (!ggml_cpu_has_avx2() || !ggml_cpu_has_fma() || !ggml_cpu_has_f16c()) return 77;
    if (!threads) {
        const bool selective = gg::iq_cpu_iq2_selective();
        const bool enabled = gg::iq_cpu_iq2_fast_enabled();
        // One bit per token count. Also exercise live off/on and restoring the environment.
        for (int live : {0, 1, -1}) {
            gg::iq_cpu_switches(-1, live);
            const bool on = live < 0 ? enabled : live != 0;
            for (int type : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ1_S}) {
                const unsigned mask = type == GGML_TYPE_IQ1_S ? 0u : !selective ? 0x1fffeu
                                    : type == GGML_TYPE_IQ2_XXS ? 0x116u : type == GGML_TYPE_IQ2_XS ? 0x1cu : 0u;
                for (int nt = 0; nt <= 17; ++nt) {
                    if (gg::iq_cpu_iq2_fast_use(type, nt) != (on && (mask & (1u << nt)))) {
                        std::fprintf(stderr, "IQ2 dispatch mismatch: type=%d nt=%d live=%d\n", type, nt, live);
                        return 1;
                    }
                }
            }
        }
    }
    std::vector<int> cores;
    if (threads) {
        cores = maya::kernels::cpu::physical_cores(false);
        if (threads > (int) cores.size()) return 2;
        maya::ds4::os::pin_self(cores.front());
        cores.erase(cores.begin());
    }
    maya::ds4::Pool pool(threads ? threads - 1 : 0, cores, 20000);
    const char* own = std::getenv("DS4_IQ_OWN");
    for (auto fmt : formats) {
        if (!threads && !fmt.recode && gg::iq_cpu_iq2_fast_enabled() && !gg::iq_cpu_iq2_fast_ok(fmt.type)) {
            std::fprintf(stderr, "%s failed the fast down bit check\n", fmt.name);
            return 1;
        }
        if (!threads && !fmt.recode && own && std::atoi(own) == 1 && !gg::iq_cpu_own_rows(fmt.type)) {
            std::fprintf(stderr, "%s failed the lane's bit check\n", fmt.name);
            return 1;
        }
        if (fmt.recode == 8 && !gg::iq_cpu_q4x_ok(fmt.type)) return 1;
        if (fmt.recode == 16 && !gg::iq_cpu_q4x16_ok(fmt.type)) return 1;
        if (threads && fmt.recode == 16 && fmt.type == GGML_TYPE_IQ2_S) continue;
        if (!threads && !run(fmt, 256, nullptr)) return 1;
        for (int n : {5120, 2304}) if (!run(fmt, n, threads ? &pool : nullptr)) return 1;
    }
    if (!threads) std::puts("IQ2 rows: bit-exact");
    return 0;
}
