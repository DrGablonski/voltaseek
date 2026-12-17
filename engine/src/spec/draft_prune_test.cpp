// Solo DSpark boundaries. Run with both the default cost curve and
// MAYA_DS4_LOOKUP_COLD_RATIO=4 (see CMakeLists.txt).
#include "maya/spec/draft_policy.hpp"

#include <algorithm>
#include <cstdio>
#include <random>

using maya::spec::DraftPolicy;

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* message) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", message);
            ++failures;
        }
    };
    DraftPolicy p(16);
    const float sure[5] = {1, 1, 1, 1, 1};
    for (int j = 0; j < 5; ++j)
        for (int r = 1; r <= 11; ++r) p.observe_cost(r, r <= 6 ? 40.0 : 150.0);
    check(!p.may_need_more(sure, 5, 5, 10), "a second block cannot beat the six-row window");
    check(p.may_need_more(sure, 3, 2, 10), "the next token counts even when its confidence is already known");
    check(p.may_need_more(nullptr, 1, 0, 5), "an invalid prefix cannot authorize a cut");
    check(!p.may_need_more(sure, 5, 5, 5), "the room cap binds");
    for (int i = 0; i < 300; ++i) p.observe_cost(6, 40.0);
    check(p.may_need_more(sure, 5, 5, 10), "a stale size is still probed past the block boundary");

    // A stage knows either exactly its own confidences (block boundary)
    // or one more (lazy head). Try any stopping point after each stage,
    // including a floor cut and early termination of the second block.
    int trials = 0, rejected = 0, diffs = 0;
    std::mt19937 rng(89);
    for (int max_t : {1, 4, 6, 11, 16}) {
        DraftPolicy d(max_t);
        for (int round = 0; round < 2000; ++round) {
            d.set_context(round % 3 == 0 ? 100 : round % 3 == 1 ? 20000 : 160000);
            const int limit = 1 + rng() % 15;
            float conf[16];
            for (float& c : conf) c = (rng() % 11) * 0.1f;
            double q[16];
            d.chain(conf, limit, q);
            for (int made : {0, 2, 5, 7}) {
                if (made >= limit) continue;
                const int known = made + (made == 0 || made == 2);
                const bool cut = !d.may_need_more(conf, known, made, limit);
                ++trials;
                if (!cut) continue;
                ++rejected;
                const int prefix = d.window(q, made, limit + 1);
                for (int n = made + 1; n <= limit; ++n) diffs += prefix != d.window(q, n, limit + 1);
            }
            d.observe_drafts(conf, limit, rng() % (limit + 1));
            d.observe_cost(1 + rng() % 16, 5.0 + rng() % 200);
        }
    }
    std::printf("  %d synthetic stage boundaries, %d pruned, %d different windows\n", trials, rejected, diffs);
    check(rejected > 0 && rejected < trials && !diffs, "the full and pruned solo decisions agree");
    // Even if no row can be added, all outputs must be initialized.
    int rows[20] = {};
    p.plan(nullptr, nullptr, nullptr, 20, 16, 0, 0, rows);
    check(std::all_of(rows, rows + 20, [](int v) { return v == 1; }), "oversized batch: no scratch overflow");
    return failures ? 1 : 0;
}
