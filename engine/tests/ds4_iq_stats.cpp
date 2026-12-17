// iq_flow.inc is extracted from cpu_experts_iq by docker/ds4/iq/test.sh.
// Exercise the actual dispatch on two pools with deterministic integer kernels.
#include "ds4_iq_stats.hpp"
#include <array>
#include <atomic>
#include <cassert>
#include <functional>
#include <thread>

struct FlowCnt { std::atomic<int> gu, q; };
struct Ent { int n, tok[1]; };
namespace gg {
void iq_cpu_quant(int, const int* x, int, int* dest) { *dest = *x * 3; }
}
double now_ms() { return ds4_iq_stats::ns() / 1e6; }
void flow_until(const std::atomic<int>& a, int n) {
    while (a.load(std::memory_order_acquire) < n) std::this_thread::yield();
}
void run_nodes(int n, std::function<void(int)>* jobs) {
    auto dispatch = [&](int node) { for (int j = 0; j < n; ++j) jobs[node](j); };
    std::thread second(dispatch, 1);
    dispatch(0);
    second.join();
}
auto run(bool xq_tickets, ds4_iq_stats::Sample* sample) {
    constexpr int kSlots=2, kWin=2, nq=2, ne=2, NH=2, GB=3, DB=2, J0=ne*GB, J2=ne*DB, ldx=1, E=1;
    const int x[]{7,13}, xq_tok[]{0,1}, order[]{1,0};
    const int* ord=order;
    Ent ents[]{{1,{0}}, {1,{1}}};
    std::atomic<int> xq_flag[2]{{0},{0}};
    struct { int gu_act=0; } fm;
    int rows[]{21,39}, gu[NH][J0]{}, h[ne]{};
    if (xq_tickets) rows[0]=rows[1]=0;
    std::array<int, NH*J2> out{};
    auto x_act_of = [&](int i) { return &rows[i]; };
    auto step0 = [&](int X,int j){ gu[X][j]=rows[ord[j/GB]]+X+j; };
    auto step1 = [&](int j){
        for (auto& row : gu) for (int k=0;k<GB;++k) h[j]+=row[j*GB+k];
    };
    auto step2 = [&](int X,int j){ out[X*J2+j]=h[j/DB]+X+j; };
    #include "iq_flow.inc"
    return out;
}
int main() {
    using namespace ds4_iq_stats;
    Totals t;
    t.add({1,3,10,GU}); t.add({12,15,20,GU}); t.add({0,0,0,SKIP});
    assert(t.jobs==2 && t.work[GU]==12 && t.wait[GU]==5);
    int seen=0;
    for(int i=0;i<64000;++i) { assert(!selected(0)); seen+=selected(64); }
    assert(seen>850 && seen<1150);
    Sample s{};
    const auto reference=run(false,nullptr);
    assert(reference[0]==243 && reference[2]==155);
    for(int i=0;i<128;++i) {
        double start=now_ms();
        assert(run(i%2,&s)==reference);
        double stop=now_ms();
        assert(s.nodes==2);
        for(int x=0;x<2;++x) {
            Totals a;
            for(int j=0;j<s.stride;++j) a.add(s.row(x)[j]);
            assert(a.jobs==(x ? 10 : 12+2*(i%2)));
        }
        s.report(i%40,2,2,start,stop);
    }
}
