// Cost-aware lookup after a sampled DSpark prefix. Optional --replay takes
// little-endian positive int32 token IDs on x86. No model or GPU required.
#include "maya/spec/draft_policy.hpp"
#include "maya/spec/suffix_drafter.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

using maya::spec::DraftPolicy;
using maya::spec::SuffixDrafter;

namespace {
void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", message);
        std::exit(1);
    }
}

void unit() {
    DraftPolicy p(16);
    const auto cold = p.extension_rate(4);
    for (int i = 0; i < 80; ++i) {
        p.observe_extension(3, 5, 0);
        p.observe_extension(20, 6, 6);
        p.observe_extension(8, 3, 1);
    }
    check(p.extension_rate(5).first < .1 && p.extension_rate(5).rest == cold.rest, "first rejection censors rest");
    check(p.extension_rate(12).first > .98 && p.extension_rate(12).rest > .98, "long matches learn");
    const double misses = (1 - std::pow(.97, 80)) / .03;
    check(p.extension_rate(7).first > .98 && std::abs(p.extension_rate(7).rest - 3.52 / (4 + misses)) < 1e-10,
          "second token rejects");
    const auto prev = p.extension_rate(12);
    p.observe_extension(12, 1, 1);
    check(p.extension_rate(12).rest == prev.rest, "no evidence after a single token");
    for (int i = 0; i < 64; ++i) {
        p.observe(false, 4, 3, 0, 60);
        p.observe(true, 4, 0, 3, 60);
    }
    check(p.prefer_sampling(4, 9, 3), "weak repeat can preserve sampled drafts");
    check(!p.prefer_sampling(4, 9, 12) && !p.prefer_sampling(4, 0, 3), "long or absent repeats");
    check(!p.prefer_sampling(4, 15, 8), "keep a promising lookup probe");
    check(p.extension_reach(3, .5) == .5, "uncalibrated reach");
    for (int i = 0; i < 80; ++i) {
        p.observe_reach(3, .5, false);
        p.observe_reach(12, .5, true);
    }
    check(p.extension_reach(3, .5) < .11 && p.extension_reach(12, .5) > .89, "prefix calibration");
    check(p.extension_reach(3, 0) == 0 && p.extension_reach(12, 1) == 1, "prefix limits");
    std::mt19937 gen(781);
    for (int i = 0; i < 10000; ++i) {
        DraftPolicy d(16);
        const int rows = 1 + gen() % 16, cap = gen() % 16;
        const double reach = (gen() % 101) * .01, base = 1. + reach * (rows - 1);
        const double first = (gen() % 101) * .01, rest = (gen() % 101) * .01;
        double cost[17] = {};
        for (int r = 1; r <= 16; ++r) {
            cost[r] = 45 + 5 * r + gen() % 12;
            for (int j = 0; j < 4; ++j) d.observe_cost(r, cost[r]);
        }
        for (int r = 15; r >= 1; --r) cost[r] = std::min(cost[r], cost[r + 1]);
        double best = base / cost[rows], gain = 0, prob = first;
        int choice = 0;
        for (int j = 1; j <= cap && rows + j <= 16; ++j) {
            gain += reach * prob;
            const double v = (base + gain) / cost[rows + j];
            if (v > best + 1e-12) choice = j, best = v;
            prob *= rest;
        }
        const int got = d.extend(base, reach, first, rest, rows, cap);
        check(got >= 0 && got <= cap && got + rows <= 16, "window bounds");
        if (got != choice) {
            double e = base;
            for (int j = 0; j < got; ++j) e += reach * first * std::pow(rest, j);
            check(std::abs(e / cost[rows + got] - best) < 1e-12, "optimal window including ties");
        }
    }
    std::puts("PASS extension buckets, routing and 10000 cost curves");
}

// Replay modes: 0 = full prefixes only, 1 = allow shortened prefixes,
// 2 = split first / rest by match length, 3 = also calibrate reach,
// 4 = also learn from unused bonus draws. Mode 4 is the combined policy.
// Reproducible sensitivity test, not a decoded model. The same token position
// gets the same three pseudo-random outcomes under every policy. A failed
// draft is followed by a plausible but incorrect continuation from history.
// In the control (--sentinel) a miss instead breaks the suffix immediately.
// No target past the three simulated proposals is visible to the planner.
struct Totals {
    long long rounds = 0, prefix = 0, offered = 0, kept = 0, reached = 0, cost = 0;
};
uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

// Slope zero exercises a non-linear stress curve with a particularly
// fast four-row window. Tenths of a millisecond throughout the replay.
int cost(int rows, int slope) {
    constexpr int stress[] = {0, 839, 937, 1000, 722, 1159, 1323, 1403, 1699, 1882, 1870, 1858, 1940};
    return slope ? 450 + 10 * slope * (rows - 1) : stress[rows];
}

void replay(Totals& t, const int32_t* text, int n, int slope, int mode, int seed, bool distract, bool weak) {
    SuffixDrafter history(3, 64, n + 16);
    DraftPolicy p(16);
    for (int r = 1; r <= 12; ++r)
        for (int j = 0; j < 4; ++j) p.observe_cost(r, cost(r, slope) * .1);
    int pos = n / 3;
    history.append(text, pos);
    double good = 0, bad = 0;
    while (pos < n) {
        const int keep = std::min(3, n - pos - 1);
        const uint32_t key = mix(pos + 1000003u * seed);
        const bool shortened = (key & 1u) != 0;
        int32_t drafts[3], tail[8];
        double reach = 1., base = 1.;
        for (int j = 0; j < keep; ++j) {
            const int pct = (weak ? 75 : 90) - 10 * j;
            drafts[j] = int(mix(key + 11 + j) % 100) < pct ? text[pos + j] : -1;
            reach *= pct * .01;
            base += reach;
        }
        if (distract && pos > keep) {
            for (int j = 0; j < keep; ++j) {
                if (drafts[j] >= 0) continue;
                // Prefer a wrong continuation of exactly this context. If
                // unavailable, copy another earlier phrase. The first wrong
                // token must stay wrong so prefix acceptance is unchanged.
                int32_t other[3];
                const int got = history.propose_after(drafts, j, keep - j, other);
                const int start = mix(key + 41) % (pos - keep + 1);
                for (int k = j; k < keep; ++k)
                    drafts[k] = k - j < got ? other[k - j] : text[start + k - j];
                if (drafts[j] == text[pos + j]) drafts[j] = text[start];
                if (drafts[j] == text[pos + j]) drafts[j] = -1;
                break;
            }
        }
        int offered = 0, match = 0;
        if (keep && (mode != 0 || !shortened)) {
            const int cap = std::min(8, n - pos - keep - 1);
            const int k = history.propose_after(drafts, keep, cap, tail, 3, &match);
            if (mode >= 2) {
                const auto rates = p.extension_rate(match);
                const double calibrated = mode >= 3 ? p.extension_reach(match, reach) : reach;
                offered = p.extend(base, calibrated, rates.first, rates.rest, keep + 1, k);
            } else {
                const double q = (good + 3.4) / (good + bad + 4.);
                offered = p.extend(base, reach, q, keep + 1, k);
            }
        }
        int held = 0, extra = 0;
        while (held < keep && drafts[held] == text[pos + held]) ++held;
        if (mode >= 3 && match) {
            p.observe_reach(match, reach, held == keep);
            if (mode == 4 && held == keep && !offered)
                p.observe_extension(match, 1, tail[0] == text[pos + held]);
        }
        if (held == keep && offered) {
            ++t.reached;
            while (extra < offered && tail[extra] == text[pos + held + extra]) ++extra;
            good = .97 * good + extra;
            bad = .97 * bad + (extra < offered);
            p.observe_extension(match, offered, extra);
        }
        ++t.rounds;
        t.prefix += held;
        t.offered += offered;
        t.kept += extra;
        t.cost += cost(1 + keep + offered, slope);
        history.append(text + pos, 1 + held + extra);
        pos += 1 + held + extra;
    }
    check(pos == n, "output length");
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        unit();
        return 0;
    }
    const bool weak = !std::strcmp(argv[1], "--weak");
    const bool distract = weak || !std::strcmp(argv[1], "--replay");
    check(argc > 2 && (distract || !std::strcmp(argv[1], "--sentinel")), "expected --replay, --weak or --sentinel FILE ...");
    using Clock = std::chrono::steady_clock;
    std::vector<std::vector<int32_t>> files;
    for (int i = 2; i < argc; ++i) {
        std::ifstream f(argv[i], std::ios::binary | std::ios::ate);
        const auto size = f.tellg();
        check(size > 0 && size % 4 == 0 && size <= (1LL << 30), "invalid input size");
        auto& ids = files.emplace_back(size / 4);
        f.seekg(0);
        check(bool(f.read((char*) ids.data(), size)), "read");
        check(*std::min_element(ids.begin(), ids.end()) >= 0, "negative token");
    }
    std::puts("seed,slope,mode,rounds,prefix,offered,kept,reached,modeled_tenths_ms,cpu_ms");
    for (int seed = 0; seed < 5; ++seed)
        for (int slope : {3, 6, 10, 15, 0})
            for (int i = 0; i < 5; ++i) {
                const int mode = (seed + i) % 5;
                Totals t;
                const auto start = Clock::now();
                for (const auto& a : files)
                    for (int j = 0; j < (int) a.size(); j += 131072)
                        replay(t, a.data() + j, std::min(131072, (int) a.size() - j), slope, mode, seed, distract, weak);
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                std::printf("%d,%d,%d,%lld,%lld,%lld,%lld,%lld,%lld,%.3f\n", seed, slope, mode, t.rounds, t.prefix,
                            t.offered, t.kept, t.reached, t.cost, ms);
            }
}
