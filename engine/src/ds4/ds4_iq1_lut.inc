// IQ1_S gate/up: one byte per four weights. A nibble addresses the
// ternary pair (a,b) as (a+1) + 3*(b+1). Each AVX2 lane looks up 16
// rows for one chunk. The two lanes cover adjacent chunks. Scales are
// interleaved by row instead, ready for the delta's vpmaddwd.
struct Iq1LutTile {
    uint8_t index[4][8][32];
    int8_t scale[4][32];
    uint16_t d[16];
};
static_assert(sizeof(Iq1LutTile) == 16 * 74);

void iq1_lut_convert(const uint8_t* src, size_t rb, int rows, int nb, uint8_t* dst) {
    static const auto codes = [] {
        std::array<uint16_t, NGRID_IQ1S> table{};
        for (size_t j = 0; j < table.size(); ++j) {
            const uint64_t g = iq1s_grid[j];
            for (int p = 0; p < 4; ++p) {
                const int a = (int8_t) (g >> (16 * p)), b = (int8_t) (g >> (16 * p + 8));
                table[j] |= (uint16_t) ((a + 3 * b + 4) << (4 * p));
            }
        }
        return table;
    }();
    if (rows % 16)
        std::memset((Iq1LutTile*) dst + (size_t) (rows / 16) * nb, 0, nb * sizeof(Iq1LutTile));
    for (int r = 0; r < rows; ++r) {
        const auto* x = (const block_iq1_s*) (src + r * rb);
        auto* tile = (Iq1LutTile*) dst + (size_t) (r / 16) * nb;
        const int row = r % 16;
        for (int i = 0; i < nb; ++i) {
            tile[i].d[row] = x[i].d;
            for (int k = 0; k < 8; ++k) {
                const int h = x[i].qh[k], s = 1 + 2 * ((h >> 12) & 7);
                tile[i].scale[k / 2][2 * row + k % 2] = (int8_t) (h & 0x8000 ? -s : s);
                for (int j = 0; j < 4; ++j) {
                    const auto code = codes[x[i].qs[4 * k + j] | (((h >> (3 * j)) & 7) << 8)];
                    tile[i].index[k / 2][2 * j][16 * (k % 2) + row] = (uint8_t) code;
                    tile[i].index[k / 2][2 * j + 1][16 * (k % 2) + row] = (uint8_t) (code >> 8);
                }
            }
        }
    }
}

struct alignas(32) Iq1LutTable { __m256i lo, hi; };

// vpsignb on Q8 bytes also preserves ggml's -128 negation semantics.
// Build two 9-entry int16 tables, splitting bytes so vpshufb can look up
// 32 exact sums at once. No approximation or saturation of the sums.
IQ_F16C inline Iq1LutTable iq1_lut_table(__m256i q, int p) {
    const __m256i a = _mm256_sign_epi8(_mm256_shuffle_epi8(q, _mm256_set1_epi8((char) p)), _mm256_setr_epi8(
        -1,0,1,-1,0,1,-1,0,1,0,0,0,0,0,0,0, -1,0,1,-1,0,1,-1,0,1,0,0,0,0,0,0,0));
    const __m256i b = _mm256_sign_epi8(_mm256_shuffle_epi8(q, _mm256_set1_epi8((char) (p + 1))), _mm256_setr_epi8(
        -1,-1,-1,0,0,0,1,1,1,0,0,0,0,0,0,0, -1,-1,-1,0,0,0,1,1,1,0,0,0,0,0,0,0));
    const __m256i lo = _mm256_add_epi8(a, b);
    // Saturation keeps the sign of the exact sum, hence its high byte.
    return {lo, _mm256_cmpgt_epi8(_mm256_setzero_si256(), _mm256_adds_epi8(a, b))};
}

struct alignas(32) Iq1LutAct {
    Iq1LutTable pair[4][16];
    __m256i sums[4];
};

IQ_F16C inline void iq1_lut_prepare(Iq1LutAct& a, const block_q8_K& y) {
    for (int k = 0; k < 4; ++k) {
        const auto* s = y.bsums + 4 * k;
        a.sums[k] = _mm256_set1_epi32((uint16_t) (s[0] + s[1]) | ((uint32_t) (s[2] + s[3]) << 16));
        for (int h = 0; h < 2; ++h) {
            const int8_t* v = y.qs + 64 * k + 16 * h;
            const auto q = _mm256_set_m128i(_mm_loadu_si128((const __m128i*) (v + 32)),
                                            _mm_loadu_si128((const __m128i*) v));
#pragma GCC unroll 8
            for (int j = 0; j < 8; ++j)
                a.pair[k][8 * h + j] = iq1_lut_table(q, 2 * j);
        }
    }
}

IQ_F16C inline __m256 iq1_lut_add(__m256 d, __m256 x, __m256 sum, bool fused) {
    if (fused) return _mm256_fmadd_ps(d, x, sum);
    volatile __m256 product = _mm256_mul_ps(d, x);
    return _mm256_add_ps(product, sum);
}

// Eight independent ggml lanes per row until the final horizontal sum.
// With two chunks per vector each half sums only four chunks:
// 4 weights * 128 * 15 * 4 = 30720, so int16 is exact before widening.
struct alignas(32) Iq1LutAcc { __m256 lane[8], delta; };
IQ_F16C inline __m256i iq1_lut_fold(__m256i x) {
    return _mm256_add_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(x)),
                            _mm256_cvtepi16_epi32(_mm256_extracti128_si256(x, 1)));
}

IQ_F16C void iq1_lut_block(const Iq1LutTile& w, const Iq1LutAct& a, float dy, Iq1LutAcc* acc) {
    __m256i sum[2][8] = {}, delta[2] = {};
    for (int k = 0; k < 4; ++k) {
        const __m256i sc = _mm256_loadu_si256((const __m256i*) w.scale[k]);
        const __m256i mag = _mm256_abs_epi8(sc);
        for (int h = 0; h < 2; ++h) {
            const __m128i s = h ? _mm256_extracti128_si256(sc, 1) : _mm256_castsi256_si128(sc);
            delta[h] = _mm256_add_epi32(delta[h], _mm256_madd_epi16(_mm256_cvtepi8_epi16(s), a.sums[k]));
        }
        // Unzip the two chunks' byte scales into the two 128-bit lanes.
        const __m256i even = _mm256_and_si256(mag, _mm256_set1_epi16(255));
        const __m256i odd = _mm256_srli_epi16(mag, 8);
        const __m256i s0 = _mm256_permute2x128_si256(even, odd, 0x20);
        const __m256i s1 = _mm256_permute2x128_si256(even, odd, 0x31);
        for (int j = 0; j < 8; ++j) {
            const auto* t = a.pair[k] + 2 * j;
            const __m256i v = _mm256_loadu_si256((const __m256i*) w.index[k][j]);
            const __m256i l = _mm256_and_si256(v, _mm256_set1_epi8(15));
            const __m256i u = _mm256_and_si256(_mm256_srli_epi16(v, 4), _mm256_set1_epi8(15));
            const __m256i al = _mm256_shuffle_epi8(t[0].lo, l), ah = _mm256_shuffle_epi8(t[0].hi, l);
            const __m256i bl = _mm256_shuffle_epi8(t[1].lo, u), bh = _mm256_shuffle_epi8(t[1].hi, u);
            const __m256i x0 = _mm256_add_epi16(_mm256_unpacklo_epi8(al, ah), _mm256_unpacklo_epi8(bl, bh));
            const __m256i x1 = _mm256_add_epi16(_mm256_unpackhi_epi8(al, ah), _mm256_unpackhi_epi8(bl, bh));
            sum[0][j] = _mm256_add_epi16(sum[0][j], _mm256_mullo_epi16(s0, x0));
            sum[1][j] = _mm256_add_epi16(sum[1][j], _mm256_mullo_epi16(s1, x1));
        }
    }
    for (int h = 0; h < 2; ++h) {
        const __m256 d = _mm256_mul_ps(_mm256_set1_ps(dy), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (w.d + 8 * h))));
        acc[h].delta = iq1_lut_add(d, _mm256_cvtepi32_ps(delta[h]), acc[h].delta, g_iq1x_fma & 1);
        for (int j = 0; j < 8; ++j)
            acc[h].lane[j] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(iq1_lut_fold(sum[h][j])), acc[h].lane[j]);
    }
}

// One activation table per block shared across every tile of both matrices.
// Only one token's scratch is live, even on large prefill batches.
IQ_F16C void iq1_lut_rows(const uint8_t* gate, const uint8_t* up, int n, const void* const* act, int nt,
                          float* const* go, float* const* uo, int r0, int r1) {
    const int nb = n / QK_K, start = r0 / 16, tiles = (r1 + 15) / 16 - start, matrices = up ? 2 : 1;
    thread_local std::vector<Iq1LutAcc> acc;
    acc.resize(2 * matrices * tiles);
    for (int t = 0; t < nt; ++t) {
        const auto* y = (const block_q8_K*) act[t];
        std::fill(acc.begin(), acc.end(), Iq1LutAcc{});
        for (int i = 0; i < nb; ++i) {
            Iq1LutAct a;
            iq1_lut_prepare(a, y[i]);
            for (int m = 0; m < matrices; ++m) {
                const auto* w = (const Iq1LutTile*) (m ? up : gate);
                for (int j = 0; j < tiles; ++j)
                    iq1_lut_block(w[(size_t) (start + j) * nb + i], a, y[i].d, &acc[2 * (m * tiles + j)]);
            }
        }
        for (int m = 0; m < matrices; ++m)
            for (int h = 0; h < 2 * tiles; ++h) {
                auto& v = acc[2 * m * tiles + h];
                for (int j = 0; j < 4; ++j) v.lane[j] = _mm256_add_ps(v.lane[j + 4], v.lane[j]);
                const __m256 s = _mm256_add_ps(_mm256_add_ps(v.lane[0], v.lane[2]), _mm256_add_ps(v.lane[1], v.lane[3]));
                const __m256 value = iq1_lut_add(_mm256_set1_ps(IQ1S_DELTA), v.delta, s, g_iq1x_fma & 2);
                const int r = start * 16 + 8 * h, lo = std::max(r, r0), hi = std::min(r + 8, r1);
                if (lo < hi) {
                    alignas(32) float temp[8];
                    _mm256_store_ps(temp, value);
                    std::memcpy((m ? uo : go)[t] + (lo - r0), temp + (lo - r), (hi - lo) * sizeof(float));
                }
            }
    }
}
