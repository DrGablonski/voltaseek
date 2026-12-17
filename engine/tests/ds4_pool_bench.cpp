// tests/ds4_pool_bench.cpp - CPU only, Linux: run_nodes + cpu_experts_iq's flow, one physical core a thread.
//   numactl -N0,1 -m0 ./ds4_pool_bench --threads 14 --pools 2 --job-us 10 --gap-us 300
//   --flat removes the dependencies; --job-us 0 --flat measures dispatch alone.  The gap is outside the timer.
// The lane passes 20000 us (DS4_LANE_SPIN_US); --spin-us 200 reproduces the bare Pool's shorter spin.
#include "../src/ds4/ds4_pool.hpp"

#include <charconv>
#include <fstream>
#include <memory>
#include <set>
#include <string>

namespace {

using namespace maya::ds4;
using Clock = std::chrono::steady_clock;

struct alignas(64) FlowCnt {
    std::atomic<int> gu{0}, q{0};
};

void until(const std::atomic<int>& a, int n) {
    while (a.load(std::memory_order_acquire) < n) cpu_relax();
}

void busy(int us) {
    if (!us) return;
    const auto end = Clock::now() + std::chrono::microseconds(us);
    while (Clock::now() < end) cpu_relax();
}

// One allowed sibling per core, including when numactl has restricted us to a subset of the machine.
std::vector<int> cores(int node) {
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof allowed, &allowed) != 0) return {};
    std::set<int> seen;
    std::vector<int> cpus;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &allowed)) continue;
        const auto dir = "/sys/devices/system/cpu/cpu" + std::to_string(c);
        if (access((dir + "/node" + std::to_string(node)).c_str(), F_OK) != 0) continue;
        int first;
        if (std::ifstream(dir + "/topology/thread_siblings_list") >> first && seen.insert(first).second)
            cpus.push_back(c);
    }
    return cpus;
}

[[noreturn]] void usage() {
    std::fprintf(stderr, "usage: ds4_pool_bench [--threads N] [--pools 1|2] [--experts N] [--calls N] "
                         "[--job-us N] [--gap-us N] [--sleep-gap] [--spin-us N] [--flat]\n");
    std::exit(2);
}

}  // namespace

int main(int argc, char** argv) {
    int threads = 14, nodes = 2, ne = 3, calls = 1000, job = 0, gap = 0, spin = 20000;
    bool flat = false, sleep = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--flat") { flat = true; continue; }
        if (arg == "--sleep-gap") { sleep = true; continue; }
        if (++i == argc) usage();
        int n;
        const auto end = argv[i] + std::strlen(argv[i]);
        const auto r = std::from_chars(argv[i], end, n);
        if (r.ec != std::errc{} || r.ptr != end || n < 0 || n > 1000000) usage();
        if (arg == "--threads" && n) threads = n;
        else if (arg == "--pools" && (n == 1 || n == 2)) nodes = n;
        else if (arg == "--experts" && n) ne = n;
        else if (arg == "--calls" && n) calls = n;
        else if (arg == "--job-us") job = n;
        else if (arg == "--gap-us") gap = n;
        else if (arg == "--spin-us") spin = n;
        else usage();
    }

    std::unique_ptr<Pool> pools[2];
    int caller = -1;
    for (int x = 0; x < nodes; ++x) {
        auto pin = cores(x);
        if ((int) pin.size() < threads) {
            std::fprintf(stderr, "node %d: need %d physical cores, have %zu in affinity mask\n", x, threads, pin.size());
            return 2;
        }
        pin.resize(threads);
        if (!x) {
            caller = pin.front();
            pin.erase(pin.begin());
        }
        pools[x] = std::make_unique<Pool>((int) pin.size(), pin, spin);
    }
    os::pin_self(caller);

    // Default IQ bands (64 rows, 2304 FF / 5120 dim). Each entry has one h-quant ticket on both pools,
    // a no-op on node 1. Simulate a short quant (1 us) only in the non-empty case.
    const int gb = 2304 / nodes / 64, db = 5120 / nodes / 64, tickets = ne * (gb + 1 + db);
    std::vector<FlowCnt> fc(ne);
    std::function<void(int)> f[2];
    for (int x = 0; x < nodes; ++x) {
        if (flat) {
            f[x] = [&](int) { busy(job); };
            continue;
        }
        f[x] = [&, x](int j) {
            if (j < ne * gb) {
                busy(job);
                fc[j / gb].gu.fetch_add(1, std::memory_order_release);
            } else if ((j -= ne * gb) < ne) {
                if (x != 0) return;
                until(fc[j].gu, nodes * gb);
                busy(job ? 1 : 0);
                fc[j].q.store(1, std::memory_order_release);
            } else {
                until(fc[(j - ne) / db].q, 1);
                busy(job);
            }
        };
    }

    std::vector<double> us(calls);
    for (int i = -50; i < calls; ++i) {
        if (sleep) std::this_thread::sleep_for(std::chrono::microseconds(gap));
        else busy(gap);
        if (!flat) {
            for (auto& c : fc) {
                c.gu.store(0, std::memory_order_relaxed);
                c.q.store(0, std::memory_order_relaxed);
            }
        }
        const auto start = Clock::now();
        for (int x = 0; x < nodes; ++x) pools[x]->start(tickets, f[x]);
        pools[0]->help();
        for (int x = 0; x < nodes; ++x) pools[x]->wait();
        if (i >= 0) us[i] = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    }
    std::sort(us.begin(), us.end());
    auto pct = [&](int p) { return us[(p * calls - 1) / 100]; };
    std::printf("pools=%d threads/node=%d experts=%d tickets/node=%d mode=%s calls=%d job_us=%d gap_us=%d(%s) "
                "spin_us=%d call_us p50=%.2f p90=%.2f p99=%.2f\n", nodes, threads, ne, tickets, flat ? "flat" : "flow",
                calls, job, gap, sleep ? "sleep" : "spin", spin, pct(50), pct(90), pct(99));
}
