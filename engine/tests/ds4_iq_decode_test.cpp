// Built twice by ds4_iq_decode_test.sh. Exercise internal kernels directly
// so automatic timing-based dispatch cannot hide a mismatch or a fallback.
#include "ds4_iq_cpu.cpp"

#include <algorithm>
#include <cassert>
#include <random>

using namespace maya::ds4::gguf;

enum Format { Iq1, Iq1x, Xs, S };
static const ggml_type types[] = {GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S};
static const char* names[] = {"iq1_s", "iq1x", "q4x16-xs", "q4x16-s"};

using Rows = void(Format, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int, int);
using Pack = void(Format, const uint8_t*, int, uint8_t*);
extern "C" Rows reference_rows;
extern "C" Pack reference_pack;

#ifdef REFERENCE_BUILD
#define run_rows reference_rows
#define pack_row reference_pack
#endif

void run_rows(Format fmt, const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out,
              int r0, int r1, int fm) {
    g_iq1_fma = g_iq1x_fma = fm;
    const auto fn = fmt == Iq1 ? iq1s_rows_n : fmt == Iq1x ? iq1x_rows_n : q4x16_rows_n;
    fn(w, rb, n, act, nt, out, r0, r1);
}

void pack_row(Format fmt, const uint8_t* src, int n, uint8_t* dst) {
    if (fmt == Iq1) std::memcpy(dst, src, ggml_row_size(types[fmt], n));
    else if (fmt == Iq1x) iq1x_convert_row(src, n, dst);
    else q4x16_convert_row(types[fmt], src, n, dst);
}

#ifndef REFERENCE_BUILD
namespace {
constexpr int T = 16;
struct Data {
    Format fmt;
    int n, rows;
    size_t raw, rb;
    std::vector<uint8_t> src, w;
    std::vector<block_q8_K> y;
    const void* act[T];
    float* out[T];
    std::vector<float> result;

    Data(Format f, int cols, int count) : fmt(f), n(cols), rows(count), raw(ggml_row_size(types[f], n)),
        rb(f == Iq1 ? raw : f == Iq1x ? iq1x_row_bytes(n) : q4x16_row_bytes(n)),
        src(raw * rows), w(rb * rows), y(T * (n / QK_K)), result(T * rows) {
        std::mt19937 rng(456);
        std::vector<float> x(n);
        for (int t = 0; t < T; ++t) {
            for (float& a : x) a = (int(rng() % 2001) - 1000) * 0.001f;
            auto* p = y.data() + t * (n / QK_K);
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x.data(), p, n);
            act[t] = p;
            out[t] = result.data() + rows * t;
        }
        for (auto& b : src) b = (uint8_t) rng();
        std::memset(src.data() + raw, 255, raw);
        std::memset(src.data() + 2 * raw, 0, raw);
        for (size_t j = 0; j < src.size(); j += ggml_type_size(types[f]))
            put_scale(types[f], src.data() + j, ggml_fp32_to_fp16(0.001f + (rng() % 30) * 0.0001f));
        pack(pack_row);
    }
    void pack(Pack* fn) {
        for (int i = 0; i < rows; ++i) fn(fmt, src.data() + raw * i, n, w.data() + rb * i);
    }
    void extremes() {
        std::mt19937 rng(32);
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < n / QK_K; ++i) {
                auto& v = y[t * (n / QK_K) + i];
                std::memset(v.bsums, 0, sizeof v.bsums);
                for (int j = 0; j < QK_K; ++j) {
                    v.qs[j] = t < 2 ? (t ? 127 : -128) : int(rng() % 256) - 128;
                    v.bsums[j / 16] += v.qs[j];
                }
            }
        }
    }
};

int parity(Data& d, int fm) {
    auto before = d.w;
    std::memset(d.w.data(), 0xa5, d.w.size());
    d.pack(reference_pack);
    assert(d.w == before);
    run_rows(d.fmt, d.w.data(), d.rb, d.n, d.act, T, d.out, 0, d.rows, fm);
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < d.rows; ++i) {
            float dot;
            ggml_get_type_traits_cpu(types[d.fmt])->vec_dot(d.n, &dot, 0, d.src.data() + d.raw * i, 0, d.act[t], 0, 1);
            assert(std::memcmp(&dot, &d.out[t][i], sizeof dot) == 0);
        }
    }
    int checks = 0;
    for (bool edge : {false, true}) {
        if (edge) d.extremes();
        for (int m = 0; m < (d.fmt <= Iq1x ? 4 : 1); ++m) {
            for (int nt = 1; nt <= T; ++nt) {
                auto run = [&](Rows* fn) {
                    std::fill(d.result.begin(), d.result.end(), -99999.f);
                    fn(d.fmt, d.w.data(), d.rb, d.n, d.act, nt, d.out, 1, d.rows - 1, m);
                };
                run(reference_rows);
                const auto ref = d.result;
                run(run_rows);
                // Include guard rows and untouched token slots in the comparison.
                assert(std::memcmp(d.result.data(), ref.data(), ref.size() * sizeof(float)) == 0);
                ++checks;
            }
        }
    }
    return checks;
}

// Alternate execution order, exclude warmup. Each pass traverses >=32 MiB
// of weights in 64-row calls. Do not mix conversion and dot timings.
void bench(Format f, int n, int fm, int reps) {
    Data sample(f, n, 64);
    const auto bytes = sample.rb * 64;
    Data d(f, n, 64 * int(((32u << 20) + bytes - 1) / bytes));
    for (int nt = f == Iq1x ? 0 : 1; nt <= 8; ++nt) {
        auto run = [&](bool old) {
            const auto start = std::chrono::steady_clock::now();
            if (nt == 0) d.pack(old ? reference_pack : pack_row);
            else {
                Rows* fn = old ? reference_rows : run_rows;
                for (int i = 0; i < d.rows; i += 64)
                    fn(f, d.w.data(), d.rb, n, d.act, nt, d.out, i, i + 64, fm);
            }
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count()
                   * 1024 / d.rows;
        };
        std::vector<double> times[2];
        for (int i = -1; i < reps; ++i)
            for (int j = 0; j < 2; ++j) {
                const int old = (i + j + 1) % 2;
                const double us = run(old);
                if (i >= 0) times[old].push_back(us);
            }
        for (auto& v : times) std::sort(v.begin(), v.end());
        const double a = times[1][reps / 2], b = times[0][reps / 2];
        std::printf("%s %d %d %.3f %.3f %.4f\n", nt ? names[f] : "pack-iq1x", n, nt, a, b, a / b);
    }
}
}  // namespace

int main(int argc, char** argv) {
    std::setbuf(stdout, nullptr);
    const int reps = argc > 1 ? std::atoi(argv[1]) : 0;
    if (reps < 0 || (reps && reps % 2 == 0)) return 2;
    ggml_cpu_init();
    assert(iq1x_check() && q4x16_check(GGML_TYPE_IQ2_XS) && q4x16_check(GGML_TYPE_IQ2_S));
    const int fm = g_iq1x_fma;
    int checks = 0;
    for (int n : {256, 768, 2048, 2304, 4096, 5120, 6144})
        for (auto f : {Iq1, Iq1x, Xs, S}) {
            Data d(f, n, 37);
            checks += parity(d, fm);
        }
    std::printf("PASS width=%d %d baseline comparisons, packed bytes and ggml dots\n", iq_wide_enabled(8) ? 8 : 6, checks);
    if (reps) {
        std::printf("kernel n nt baseline_us/1024 new_us/1024 speedup (median of %d)\n", reps);
        for (int n : {5120, 2304})
            for (auto f : {Iq1x, Xs, S, Iq1}) bench(f, n, fm, reps);
    }
}
#endif
