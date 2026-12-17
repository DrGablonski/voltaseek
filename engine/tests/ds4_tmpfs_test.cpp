#include "ds4_copy_cache.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <sys/wait.h>

using namespace maya::ds4::copy_cache;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s (%s)\n", __LINE__, #expr, err.c_str()); std::exit(1); } } while (0)
static constexpr int first = 5, n = 4;
static constexpr size_t part = 256 * 1024;
static std::string err;
struct Test {
    Directory d;
    Layer layer;
    std::array<std::array<uint8_t*, 2>, first + n> parts{};
    std::vector<int> slots, misses;
    int spare = -1;
    Test(const char* root, const char* mode) {
        CHECK(d.start(root, mode, err));
        size_t extra = 0;
        CHECK(layer.init(d, 9, 8, first, n, 2, part, "file-v1", extra, err));
        for (int x = 0; x < 2; ++x) {
            uint8_t* addr = layer.map(d, 9, x, extra, err);
            CHECK(addr);
            for (int i = 0; i < n; ++i) parts[first + i][x] = addr + i * part;
        }
        CHECK(d.room(extra, 8 << 20, 1 << 20, err));
        CHECK(!d.room(extra, 0, 1, err));
        CHECK(!d.room(1ull << 60, 1ull << 61, 0, err));
        if (d.create) CHECK(extra >= 2 * n * part);
    }
    void fill(int s, int e) {
        layer.invalidate(s);
        for (int x = 0; x < 2; ++x) std::memset(parts[s][x], 10 * e + x, part);
        layer.publish(s, e, parts[s].data());
    }
    void plan(std::vector<int> want, std::vector<int> absent) {
        CHECK(layer.plan(want, parts, slots, misses, spare, err));
        CHECK(misses == absent);
        CHECK(spare >= first && spare < first + n);
        for (size_t i = 0; i < slots.size(); ++i) {
            CHECK(slots[i] != spare);
            for (size_t j = 0; j < i; ++j) CHECK(slots[j] != slots[i]);
            if (std::find(misses.begin(), misses.end(), int(i)) != misses.end()) continue;
            for (int x = 0; x < 2; ++x)
                for (size_t b = 0; b < part; ++b) CHECK(parts[slots[i]][x][b] == 10 * want[i] + x);
        }
    }
    ~Test() { for (int x = 0; x < 2; ++x) munmap(parts[first][x], n * part); }
};

static void seed(const char* root) {
    Test t(root, "create");
    Directory busy;
    CHECK(!busy.start(root, "reuse", err));
    t.plan({1, 2, 3}, {0, 1, 2});
    for (int i = 0; i < 3; ++i) t.fill(t.slots[i], i + 1);
    // Two VRAM evictions. The original slot of 1 now contains 5.
    t.fill(t.spare, 4);
    t.fill(t.slots[0], 5);
    t.layer.invalidate(t.slots[1]);
    std::memset(t.parts[t.slots[1]][0], 99, part); // interrupted halfway
}
static void reuse(const char* root) {
    {
        Test t(root, "reuse");
        t.plan({5, 3, 4}, {});
        t.plan({2, 3, 4}, {0});
        t.fill(t.slots[0], 2);
        t.plan({4, 2, 3}, {});
        t.parts[t.slots[2]][1][17] ^= 1;
        t.plan({4, 2, 3}, {2});
        CHECK(!t.layer.plan({1, 1, 2}, t.parts, t.slots, t.misses, t.spare, err));
        Layer wrong;
        size_t extra = 0;
        CHECK(!wrong.init(t.d, 9, 8, first, n, 2, part, "file-v2", extra, err));
        Layer missing;
        CHECK(!missing.init(t.d, 10, 8, first, n, 2, part, "file-v1", extra, err));
    }
    Directory conflict;
    CHECK(conflict.start(root, "create", err));
    Layer same;
    size_t extra = 0;
    CHECK(!same.init(conflict, 9, 8, first, n, 2, part, "file-v1", extra, err));
}
int main(int argc, char** argv) {
    if (argc == 3 && !std::strcmp(argv[1], "seed")) { seed(argv[2]); return 0; }
    if (argc == 3 && !std::strcmp(argv[1], "reuse")) { reuse(argv[2]); return 0; }
    char path[] = "/dev/shm/ds4-test-XXXXXX";
    if (!__builtin_cpu_supports("sse4.2") || !mkdtemp(path)) return 77;
    Directory bad;
    CHECK(!bad.start(path, "auto", err));
    const std::string model = std::string(path) + "/model";
    Fd fd;
    fd.fd = open(model.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    std::string before, after;
    CHECK(source(before, fd.fd));
    CHECK(write(fd.fd, "m", 1) == 1);
    CHECK(source(after, fd.fd) && before != after);
    CHECK(unlink(model.c_str()) == 0);
    const pid_t child = fork();
    CHECK(child >= 0);
    if (!child) { seed(path); _exit(0); }
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child && status == 0);
    reuse(path);
    for (auto file : {"/9.0", "/9.1", "/9.index"}) CHECK(unlink((std::string(path) + file).c_str()) == 0);
    CHECK(rmdir(path) == 0);
    std::puts("PASS: cold, warm, swaps, interrupted write, CRC, lock, identity, guardrails");
}
