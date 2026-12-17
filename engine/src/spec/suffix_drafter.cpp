// src/spec/suffix_drafter.cpp - see include/maya/spec/suffix_drafter.hpp.
#include "maya/spec/suffix_drafter.hpp"

#include <algorithm>

namespace maya::spec {

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match, max_match)) {
    max_cap_ = 1;
    while (max_cap_ < capacity_tokens * 2) max_cap_ <<= 1;
    table_.resize(std::min<size_t>(max_cap_, 131072u));
    mask_ = table_.size() - 1;
    if (max_match_ >= (int) kDeepLength) deep_.resize(std::min<size_t>(max_cap_, 262144u));
    hist_.reserve(std::min<size_t>(capacity_tokens, 65536u));
}

void SuffixDrafter::grow_table() {
    std::vector<uint32_t> next(table_.size() * 2);
    const size_t mask = next.size() - 1;
    for (size_t j = 0; j < recent_.size(); ++j) {
        const size_t p = recent_[j].pos[0];
        size_t i = key3_(hist_[p - 2], hist_[p - 1], hist_[p]) & mask;
        while (next[i]) i = (i + 1) & mask;
        next[i] = (uint32_t) (j + 1);
    }
    table_.swap(next);
    mask_ = mask;
}

void SuffixDrafter::reset() {
    hist_.clear();
    const size_t init_cap = std::min<size_t>(max_cap_, 131072u);
    if (table_.size() > init_cap) {
        std::vector<uint32_t>(init_cap).swap(table_);
        mask_ = init_cap - 1;
    } else if (!recent_.empty()) {
        std::fill(table_.begin(), table_.end(), 0);
    }
    if (!recent_.empty()) std::fill(deep_.begin(), deep_.end(), Slot{});
    recent_.clear();
    if (recent_.capacity() > init_cap) std::vector<Slot>().swap(recent_);
    rolling_ = 0;
    if (hist_.capacity() > 131072u) {
        std::vector<int32_t>().swap(hist_);
        hist_.reserve(std::min<size_t>(max_cap_ / 2, 65536u));
    }
    last_match_ = 0;
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    if (!n) return;
    const size_t start = hist_.size();
    // Size a fresh prompt in one step instead of rebuilding halfway through it.
    if (recent_.empty() && n > table_.size() / 2 && table_.size() < max_cap_) {
        size_t cap = table_.size();
        while (cap < max_cap_ && cap / 2 < n) cap *= 2;
        std::vector<uint32_t>(cap).swap(table_);
        mask_ = cap - 1;
    }
    if (recent_.empty()) recent_.reserve(std::min(max_cap_, std::max(n, table_.size() / 2)));
    hist_.insert(hist_.end(), tokens, tokens + n);
    for (size_t end = start; end < hist_.size(); ++end) {
        if (!deep_.empty()) {
            rolling_ = rolling_ * kHashBase + (uint32_t) hist_[end];
            if (end >= kDeepLength) rolling_ -= kWindowPower * (uint32_t) hist_[end - kDeepLength];
            if (end + 1 >= kDeepLength) deep_[mix_(rolling_) & (deep_.size() - 1)].push((uint32_t) end);
        }
        if (end < 2) continue;
        if (recent_.size() * 2 >= table_.size() && table_.size() < max_cap_) grow_table();
        const size_t i = find_slot(hist_[end - 2], hist_[end - 1], hist_[end]);
        if (i == table_.size()) continue;
        if (!table_[i]) {
            recent_.emplace_back();
            table_[i] = (uint32_t) recent_.size();
        }
        recent_[table_[i] - 1].push((uint32_t) end);
    }
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    return propose_after(nullptr, 0, max_k, out, 0, &last_match_);
}

}  // namespace maya::spec
