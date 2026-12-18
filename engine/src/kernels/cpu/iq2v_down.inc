// AVX2-only down pass. Keep one int32 accumulator per token (the two
// independent sums in rows2/rows2s cost registers for wider windows).
// Pack Q8 once per job so all tokens of a chunk are adjacent. Decode
// signs/scales once per block and reuse them across all tokens.
namespace down {
struct alignas(32) Chunk { __m256i q; };

IQ_AVX2 inline __m256i xs_signs(const a2::K2& k, const uint16_t* qs, uint16_t* ix) {
    const __m256i x = _mm256_loadu_si256((const __m256i*) qs);
    _mm256_store_si256((__m256i*) ix, _mm256_and_si256(x, _mm256_set1_epi16(511)));
    const __m256i s = _mm256_srli_epi16(x, 9);
    const __m256i parity = _mm256_shuffle_epi8(k.pt, _mm256_xor_si256(s, _mm256_srli_epi16(s, 4)));
    return _mm256_or_si256(s, parity);
}

template <int Type, int NT>
IQ_AVX2 void pass(const uint8_t* w, size_t rb, int nb, const void* const* act, float* const* out, int r0, int r1) {
    constexpr bool xxs = Type == 16, xs = Type == 17;
    constexpr int stride = xxs ? sizeof(block_iq2_xxs) : xs ? sizeof(block_iq2_xs) : sizeof(block_iq2_s);
    const a2::K2 k;
    const a2::K2s ks;
    thread_local std::vector<Chunk> buf;
    buf.resize((size_t) nb * 8 * NT);
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) {
        y[t] = (const block_q8_K*) act[t];
        for (int i = 0; i < nb; ++i)
            for (int c = 0; c < 8; ++c)
                buf[(8 * i + c) * NT + t].q = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 32 * c));
    }
    for (int r = r0; r < r1; ++r) {
        __m256 acc[NT] = {};
        const auto* b = w + r * rb;
        for (int i = 0; i < nb; ++i, b += stride) {
            alignas(32) uint16_t ix[32];
            alignas(32) uint32_t sc[8];
            __m256i signs, scales;
            if constexpr (xxs) {
                signs = a2::prep2<1>(k, b + 2, sc).T;
            } else if constexpr (xs) {
                const auto* x = (const block_iq2_xs*) b;
                const auto s0 = xs_signs(k, x->qs, ix);
                const auto s1 = xs_signs(k, x->qs + 16, ix + 16);
                // Pack the low bytes without saturation. Each lane needs
                // chunks 0..7's first two signs or their last two signs.
                const auto packed = _mm256_packus_epi16(s0, s1);
                signs = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(packed, k.tsh), 0xD8);
                const auto s = _mm_loadl_epi64((const __m128i*) x->scales);
                const auto both = _mm_unpacklo_epi64(_mm_and_si128(s, ks.k0f), _mm_and_si128(_mm_srli_epi16(s, 4), ks.k0f));
                scales = _mm256_cvtepu8_epi16(_mm_or_si128(_mm_add_epi8(both, both), ks.one8));
            } else {
                scales = a2::prep2s(ks, b, ix);
                const auto packed = _mm256_loadu_si256((const __m256i*) (b + 2 + QK_K / 8));
                signs = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(packed, k.tsh), 0xD8);
            }
            __m256i sum[NT] = {};
#pragma GCC unroll 8
            for (int c = 0; c < 8; ++c) {
                __m256i grid, sign, scale;
                if constexpr (xxs) {
                    const auto* p = b + 2 + 8 * c;
                    grid = tab4(iq2xxs_grid, p[0], p[1], p[2], p[3]);
                    scale = _mm256_set1_epi32((int) sc[kPos[c]]);
                } else {
                    const auto* p = ix + 4 * (xs ? c : kPos[c]);
                    grid = tab4(xs ? iq2xs_grid : iq2s_grid, p[0], p[1], p[2], p[3]);
                    scale = _mm256_shuffle_epi8(scales, _mm256_load_si256((const __m256i*) kT.wctl[c]));
                }
                // IQ2_S has its sign bytes in chunk order, while XXS and
                // XS already have the shuffle/pack order (kPos is its own inverse).
                const int slot = xxs || xs ? c : kPos[c];
                sign = _mm256_shuffle_epi8(signs, _mm256_load_si256((const __m256i*) kT.ctrl[slot]));
                const auto mask = _mm256_add_epi8(_mm256_and_si256(sign, k.bitsel), k.k7f);
                for (int t = 0; t < NT; ++t) {
                    const auto q = _mm256_sign_epi8(buf[(8 * i + c) * NT + t].q, mask);
                    const auto prod = _mm256_maddubs_epi16(grid, q);
                    sum[t] = _mm256_add_epi32(sum[t], _mm256_madd_epi16(prod, scale));
                }
            }
            const float dx = h2f((uint16_t) (b[0] | (b[1] << 8)));
            for (int t = 0; t < NT; ++t)
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(sum[t]), acc[t]);
        }
        for (int t = 0; t < NT; ++t) out[t][r] = 0.125f * hsum_ggml(acc[t]);
    }
}

template <int NT>
void run(int type, const uint8_t* w, size_t rb, int nb, const void* const* act, float* const* out, int r0, int r1) {
    if (type == 16) return pass<16, NT>(w, rb, nb, act, out, r0, r1);
    if (type == 17) return pass<17, NT>(w, rb, nb, act, out, r0, r1);
    return pass<22, NT>(w, rb, nb, act, out, r0, r1);
}
}  // namespace down
