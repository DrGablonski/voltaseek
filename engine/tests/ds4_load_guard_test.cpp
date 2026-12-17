#ifdef NDEBUG
#undef NDEBUG
#endif
#include "ds4_load_guard.hpp"
#include <cassert>
#include <fstream>
#include <string>
int main() {
    using maya::ds4::LoadGuard;
    const char* path = "test.permit";
    const auto now = [] { return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count(); };
    assert(LoadGuard(nullptr).acquire(123));
    for (const char* text : {"bad", "1 10", "4001 100", "3999 161", "3999 5 junk", "3999 0"}) {
        std::ofstream(path) << text;
        assert(LoadGuard::rate(path, 4000) == 0);
    }
    std::ofstream(path) << "3999 100\n";
    assert(LoadGuard::rate(path, 4000) == 100);
    LoadGuard guard(path);
    auto start = now();
    std::thread allow([&]{
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        std::ofstream(path) << now() << " 40\n";
    });
    assert(guard.acquire(8000000));
    allow.join();
    assert(now()-start >= 300);
    start = now();
    assert(guard.acquire(8000000));
    assert(now()-start >= 180);
    std::remove(path);
    assert(LoadGuard::rate(path, now()) == 0);
    std::puts("PASS: missing, malformed, expired, pause, recovery and rate limit");
}
