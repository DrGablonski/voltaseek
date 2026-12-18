#pragma once

#include "ds4_lane_pipe.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <utility>

// Host-side decisions only. No observation from a window can change its own schedule.
namespace ds4_adaptive {

struct Cost {
    double ms = 0;
    unsigned samples = 0;
    void add(double elapsed) {
        if (!(elapsed > 0) || !std::isfinite(elapsed)) return;
        ++samples;
        ms += (elapsed - ms) / std::min(samples, 12u);
    }
};

// Probe one row on either side of the midpoint. The measured interval ends after
// the head stream has joined the CPU replies. No sum of overlapping lane timers.
struct Balance {
    std::array<Cost, 3> cost{};
    unsigned next = 0;
    int preferred = 0;
    static int variant(int n, int split) {
        const int center = (n + 1) / 2;
        return split == center ? 0 : split < center ? 1 : 2;
    }
    int choose(int n) {
        const int center = (n + 1) / 2;
        if (n < 4 || n > 16) return center;
        const unsigned step = next++;
        int i = preferred;
        if (step < 18) i = (int) (step % 3);
        else if (step % 32 == 0) i = (int) ((step / 32) % 3);
        return center + (i == 1 ? -1 : i == 2 ? 1 : 0);
    }
    void observe(int n, int split, double elapsed) {
        if (n < 4 || n > 16 || std::abs(split - (n+1)/2) > 1) return;
        cost[variant(n, split)].add(elapsed);
        for (auto& c : cost) if (c.samples < 4) return;
        for (int i = 0; i < 3; ++i)
            if (cost[i].ms < 0.96 * cost[preferred].ms) preferred = i;
    }
};

// Exact keys, bounded history. A shape must recur before it consumes GPU memory.
// Hits periodically run eagerly to keep a local reference even during long sessions.
struct Admission {
    struct Entry {
        ds4_lane_pipe::GraphKey key{};
        uint64_t stamp = 0;
        uint64_t visits = 0, last_attempt = 0;
        Cost eager, replay;
        bool allow() const {
            if (visits < 3 || visits % 16 == 0) return false;
            if (replay.samples < 4 || eager.samples < 3) return true;
            return replay.ms < eager.ms * 0.99 || visits % 32 == 1;
        }
    };
    std::array<Entry, 64> entries{};
    uint64_t clock = 0;
    Entry* current = nullptr;
    bool admit(const ds4_lane_pipe::GraphKey& key, bool resident) {
        Entry* victim = &entries[0];
        for (auto& e : entries) {
            if (e.stamp && e.key == key) { victim = &e; break; }
            if (e.stamp < victim->stamp) victim = &e;
        }
        if (!victim->stamp || !(victim->key == key)) {
            *victim = Entry{};
            victim->key = key;
        }
        current = victim;
        victim->stamp = ++clock;
        ++victim->visits;
        if (!victim->allow()) return false;
        // A fast replay is cheap, but repeated recapture after eviction is not.
        if (!resident) {
            if (victim->last_attempt && victim->visits - victim->last_attempt < 8) return false;
            victim->last_attempt = victim->visits;
        }
        return true;
    }
    void finish(bool replay, bool eager, double elapsed) {
        if (current && (replay || eager)) (replay ? current->replay : current->eager).add(elapsed);
        current = nullptr;
    }
};

// Per request, with independent thinking and answer histories. Learn only from the
// DSpark prefix. Lookup and extensions would inflate acceptance. Probe to recover.
struct Horizon {
    int offered = 0, accepted = 0, rounds = 0, ceiling = 10;
    unsigned probes = 0, limited = 0;
    int limit(int original) {
        if (rounds && rounds % 16 == 0) { ++probes; return original; }
        if (rounds < 8 || original <= ceiling) return original;
        ++limited;
        return ceiling;
    }
    void observe(int n, int kept) {
        if (n < 1 || kept < 0 || kept > n) return;
        offered += n;
        accepted += kept;
        if (++rounds % 8) return;
        if (accepted * 100 < offered * 55) ceiling = 2;
        else if (accepted * 100 < offered * 75) ceiling = 5;
        else ceiling = 10;
        accepted = offered = 0;
    }
};

}  // namespace ds4_adaptive
