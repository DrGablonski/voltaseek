// tests/ds4_lane_census_test.cpp - DS4_LANE_CENSUS's counters and file (src/ds4/ds4_lane_census.hpp; no GPU, no
// model): counts from several threads at once add up, the period lets one writer through, and the file holds what
// was counted - its L / E records as tools/ds4_lane_census.py reads them.  argv[1]: where to write (kept for that
// tool's own test), else a file in the working directory, removed after.
#include "../src/ds4/ds4_lane_census.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using maya::ds4::LaneCensus;

namespace {
int fails = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++fails;
    }
}
}  // namespace

int main(int argc, char** argv) {
    const std::string path = argc > 1 ? argv[1] : "ds4_lane_census_test.csv";
    constexpr int NL = 4, NE = 16, T = 4, CALLS = 5000;
    LaneCensus c;
    expect(!c.on(), "off before init");
    c.init(NL, NE, "", 60.0, 0.0);
    expect(!c.on(), "an empty path keeps it off");
    c.init(NL, NE, path, 1.0, 1000.0);
    expect(c.on(), "on after init");

    // T threads, each CALLS calls of layers 0-2 (3 stays empty): expert e of layer l in every (e + l)-th call, for
    // 1 + e % 3 tokens, its gate / up recoded on even experts, its down on experts below 4
    std::vector<std::thread> th;
    for (int t = 0; t < T; ++t)
        th.emplace_back([&] {
            for (int k = 0; k < CALLS; ++k)
                for (int l = 0; l < 3; ++l) {
                    c.call(l);
                    for (int e = 0; e < NE; ++e)
                        if (k % (e + l + 1) == 0) c.ent(l, e, 1 + e % 3, e % 2 == 0, e < 4);
                }
        });
    for (auto& t : th) t.join();
    c.ent(-1, 0, 1, false, false), c.ent(NL, 0, 1, false, false), c.ent(0, NE, 1, false, false);   // (ignored)

    expect(!c.due(1500.0), "not due inside the period");
    expect(c.due(2000.0), "due after the period");
    expect(!c.due(2000.5), "one writer a period");

    const auto layer = [](int il, LaneCensus::Layer& o) {
        o.gu_type = il == 0 ? "IQ1_S" : "IQ2_XXS";
        o.dn_type = il == 0 ? "IQ1_S" : "IQ2_XS";
        o.gu_kind = il == 0 ? 2 : 1, o.dn_kind = il == 0 ? 2 : 3;
        o.gu_raw = 2u * 2304u * 1000u, o.dn_raw = 5120u * 450u;
        o.gu_rc = o.gu_raw * 8 / 5, o.dn_rc = o.dn_raw * 2;
        return true;
    };
    const auto expert = [](int il, int e, LaneCensus::Expert& o) {
        o.in_ram = il == 3 && e < 2;   // (two cold copies in the layer the lane never called)
        o.rc_gu = il < 3 && e % 2 == 0, o.rc_dn = il < 3 && e < 4;
        o.prof = (uint32_t) (100 * il + e);
    };
    expect(c.write(layer, expert), "write");

    std::ifstream in(path);
    std::string line;
    std::getline(in, line);
    expect(line == "# ds4 lane census v1", "header");
    int nl = 0, ne = 0;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> p;
        std::stringstream ss(line);
        for (std::string f; std::getline(ss, f, ',');) p.push_back(f);
        expect(p.size() == 11, "11 fields a record");
        if (p.size() != 11) continue;
        if (p[0] == "L") {
            const int il = std::stoi(p[1]);
            expect(std::stoul(p[10]) == (il < 3 ? (unsigned long) T * CALLS : 0ul), "lane calls a layer");
            ++nl;
        } else if (p[0] == "E") {
            const int il = std::stoi(p[1]), e = std::stoi(p[2]);
            const unsigned long calls = std::stoul(p[7]), rows = std::stoul(p[8]);
            unsigned long want = 0;
            if (il < 3)
                for (int k = 0; k < CALLS; ++k) want += k % (e + il + 1) == 0;
            want *= T;
            expect(calls == want, "calls an expert (all threads' counts)");
            expect(rows == want * (unsigned long) (1 + e % 3), "rows an expert");
            expect(std::stoul(p[9]) == (e % 2 == 0 ? want : 0ul), "recoded gate / up calls");
            expect(std::stoul(p[10]) == (e < 4 ? want : 0ul), "recoded down calls");
            expect(std::stoi(p[3]) == (il == 3 && e < 2), "in_ram");
            expect(std::stoul(p[6]) == (unsigned long) (100 * il + e), "prof");
            ++ne;
        } else {
            expect(false, "record kind");
        }
    }
    expect(nl == NL, "an L record a layer");
    expect(ne == 3 * NE + 2, "E records: every called expert and the cold copies, no others");
    expect(std::fopen((path + ".tmp").c_str(), "r") == nullptr, "no .tmp left");
    if (argc <= 1) std::remove(path.c_str());
    if (fails) return 1;
    std::puts("lane census: ok");
    return 0;
}
