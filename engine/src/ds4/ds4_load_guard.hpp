#pragma once
#include <chrono>
#include <cstdio>
#include <mutex>
#include <thread>

namespace maya::ds4 {
// One budget shared by the readers. The independent watcher renews a short
// CLOCK_MONOTONIC lease on tmpfs. Never accumulate credit during a stall.
class LoadGuard {
    using Clock = std::chrono::steady_clock;
    const char* path;
    std::mutex lock;
    Clock::time_point next{};
public:
    explicit LoadGuard(const char* file): path(file) {}
    bool enabled() const { return path != nullptr; }
    static int rate(const char* file, long long now) {
        auto* f = std::fopen(file, "r");
        if (!f) return 0;
        long long issued = 0;
        int mb = 0;
        char tail;
        const int n = std::fscanf(f, "%lld %d %c", &issued, &mb, &tail);
        std::fclose(f);
        return n == 2 && issued > 0 && issued <= now && now - issued < 3000 && mb >= 1 && mb <= 160 ? mb : 0;
    }
    bool acquire(size_t bytes) {
        if (!path) return true;
        std::lock_guard<std::mutex> hold(lock);
        const auto start = Clock::now();
        std::this_thread::sleep_until(next);
        bool paused = false;
        for (;;) {
            auto now = Clock::now();
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
            const int mb = rate(path, ms);
            if (mb) {
                next = now + std::chrono::microseconds((bytes + mb - 1) / mb);
                if (paused) std::fprintf(stderr, "ds4: load guard resumed at %d MB/s\n", mb);
                return true;
            }
            if (!paused) std::fprintf(stderr, "ds4: load guard paused, awaiting fresh permit\n");
            paused = true;
            if (now - start > std::chrono::minutes(5)) {
                std::fprintf(stderr, "ds4: load guard timed out, refusing further reads\n");
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
    }
};
}
