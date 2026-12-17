// include/maya/spec/suffix_drafter.hpp - plan v0.3 P6: the suffix-lookup drafter (no weights, no GPU).
//
// Proposes the tokens that followed the longest earlier occurrence of the sequence's current suffix: when the
// output quotes its input (edits, refactors, repeated code) the continuation is usually exact, and a verify pass
// accepts many tokens at once. It needs no model and costs microseconds.
//
// Keep the last WAYS positions per trigram, plus a bounded second index for long suffixes.
// Frequent punctuation can evict an older passage from the trigram slot without losing it
// from the long index. Both store positions only; every match is checked against the tokens.
// A proposal checks those candidates, extends each match backwards up to `max_match`, and takes the longest
// (most recent on ties). Matches shorter than `min_match` propose nothing.
//
// propose_after() (maya-ds4's DS4_LOOKUP_EXTEND) asks the same of the history followed by tokens not in it yet (a
// block drafter's drafts): read-only - the history, the index and last_match() stay as they are.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace maya::spec {

class SuffixDrafter {
public:
    static constexpr int WAYS = 4;

    explicit SuffixDrafter(int min_match = 3, int max_match = 32, size_t capacity_tokens = 1u << 19);

    void reset();
    /// Add tokens to the history (the prompt, then every accepted token).
    void append(const int32_t* tokens, size_t n);
    void append(int32_t token) { append(&token, 1); }

    /// Write up to `max_k` proposed next tokens to `out`; returns how many (0 = no match of at least min_match).
    int propose(int max_k, int32_t* out);

    /// As propose(), for the history followed by extra[0 .. extra_n) (not appended: nothing changes, last_match() as it
    /// was): the tokens that followed the longest earlier occurrence of that sequence's suffix (the trigram ending at
    /// its last token, so the suffix may start in the history and end in `extra`).  The match is at least
    /// max(min_match, min_len) tokens (its length in *match, 0 if none); the continuation may run into `extra` (periodic
    /// text).  extra_n 0: propose()'s proposal, without its side effect.
    int propose_after(const int32_t* extra, int extra_n, int max_k, int32_t* out, int min_len = 0,
                      int* match = nullptr) const;

    /// Length of the match behind the last proposal (0 if none).
    int last_match() const { return last_match_; }
    size_t size() const { return hist_.size(); }
    size_t table_slots() const { return table_.size(); }

private:
    struct Slot {
        uint32_t pos[WAYS] = {};   // newest first, 0 is empty (earliest trigram ends at 2)
        void push(uint32_t end) {
            for (int w = WAYS - 1; w > 0; --w) pos[w] = pos[w - 1];
            pos[0] = end;
        }
    };
    // A rolling polynomial over the last 16 tokens, modulo 2^64. Hash collisions
    // can displace a candidate in the four-way bucket, never create a false match.
    static constexpr size_t kDeepLength = 16;   // target repeated passages, keep short matches on trigrams
    static constexpr uint64_t kHashBase = 0x9E3779B97F4A7C15ull;
    static constexpr uint64_t kWindowPower = [] {
        uint64_t x = 1;
        for (size_t i = 0; i < kDeepLength; ++i) x *= kHashBase;
        return x;
    }();
    size_t find_slot(int32_t a, int32_t b, int32_t c) const;
    static uint64_t mix_(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ull;
        return x ^ (x >> 33);
    }
    static uint64_t key3_(int32_t t0, int32_t t1, int32_t t2) {
        const uint64_t a = (uint32_t) t0, b = (uint32_t) t1, c = (uint32_t) t2;
        return mix_(a * kHashBase ^ mix_(b + 0x632BE59BD9B4E019ull) ^ (c << 1));
    }
    void grow_table();

    int min_match_, max_match_;
    std::vector<int32_t> hist_;
    std::vector<uint32_t> table_;   // one-based indices into the dense trigram slots
    std::vector<Slot> recent_;
    std::vector<Slot> deep_;
    uint64_t rolling_ = 0;
    size_t mask_ = 0;
    size_t max_cap_ = 0;
    int last_match_ = 0;
};

inline size_t SuffixDrafter::find_slot(int32_t a, int32_t b, int32_t c) const {
    for (size_t i = key3_(a, b, c) & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        if (!table_[i]) return i;
        const size_t p = recent_[table_[i] - 1].pos[0];
        if (hist_[p] == c && hist_[p - 1] == b && hist_[p - 2] == a) return i;
    }
    return table_.size();   // full, no matching trigram
}

inline int SuffixDrafter::propose_after(const int32_t* extra, int extra_n, int max_k, int32_t* out, int min_len,
                                        int* match) const {
    if (match != nullptr) *match = 0;
    if (extra_n < 0 || (extra_n > 0 && extra == nullptr) || max_k <= 0 || out == nullptr) return 0;
    const size_t h = hist_.size(), n = h + (size_t) extra_n;
    if (n < 4 || recent_.empty()) return 0;
    // the sequence [history, extra]: position i of it
    const auto at = [&](size_t i) -> int32_t { return i < h ? hist_[i] : extra[i - h]; };
    const size_t cur = n - 1;
    size_t best_end = 0;
    int best_len = 0;
    const auto consider = [&](const Slot& slot, int required) {
        for (size_t p : slot.pos) {
            if (!p) break;
            if (p >= cur || p >= h) continue;
            int len = 0;
            while (len < max_match_ && (size_t) len <= p && hist_[p - len] == at(cur - len)) ++len;
            if (len >= required && (len > best_len || (len == best_len && p > best_end))) {
                best_len = len;
                best_end = p;
            }
        }
    };
    const size_t i = find_slot(at(cur - 2), at(cur - 1), at(cur));
    if (i < table_.size() && table_[i]) consider(recent_[table_[i] - 1], 3);
    if (!deep_.empty() && h >= kDeepLength && best_len < max_match_) {
        uint64_t key = 0;
        for (size_t j = n - kDeepLength; j < n; ++j) key = key * kHashBase + (uint32_t) at(j);
        consider(deep_[mix_(key) & (deep_.size() - 1)], kDeepLength);
    }
    if (best_len < std::max(min_match_, min_len)) return 0;
    if (match != nullptr) *match = best_len;
    int k = 0;
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = at(q);
    return k;
}

}  // namespace maya::spec
