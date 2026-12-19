#include <cassert>
#include <cmath>
#include <sstream>
#include <string>
#include <iostream>
#include "protocol.h"

struct Mock {
    std::string output;
    int64_t t=0;
    void write(const char *s, size_t n) { output.append(s,n); }
    int64_t now_us() { return ++t; }
    unsigned free_heap() { return 1000; }
    unsigned min_free_heap() { return 900; }
    unsigned cpu_mhz() { return 240; }
    const char *version() { return "host-test"; }
};

int main() {
    Mock mock;
    purg::Protocol<Mock> p(mock);
    auto send = [&](const std::string &cmd) {
        mock.output.clear();
        for (char c : cmd + "\n") p.feed(c);
        return mock.output;
    };
    p.ready();
    assert(mock.output == "READY\n");
    assert(send("PING\r") == "READY\n");
    assert(send("INFO") == "INFO host-test CPU_MHZ 240\n");
    for (int i=0; i<=5; ++i) {
        assert(send("M " + std::to_string(i)) == "OK\n");
        assert(send("3 1 25 7 8") == "D 1 0 -1 1\n");
        assert(send("3 0 25 7 8") == "D 0 0 -1 1\n");
        assert(send("3 0 26 7 8") == "D 2 0 -1 1\n");
        std::istringstream in(send("S"));
        std::string label;
        uint64_t rows,packets,violations,calls,opp,shadow,opt,ob,ib;
        unsigned state,heap,minheap,mhz;
        in >> label >> rows >> packets >> violations >> calls >> opp >>
            shadow >> opt >> ob >> ib >> state >> heap >> minheap >> mhz;
        assert(in && label=="SUMMARY" && rows==3 && packets==2 && violations==1);
        assert(calls==0 && opp==0 && shadow==2 && opt==0 && ob==0 && ib==0);
        assert(state==sizeof(purg::Engine) && heap==1000 && minheap==900 && mhz==240);
    }
    std::istringstream f(send("F 100 8 8 0.1 0 -0.1 3"));
    std::string label; unsigned reps; double score; int64_t us;
    f >> label >> reps >> score >> us;
    double x[6]={8,8,0.1,0,-0.1,3};
    assert(f && label=="F" && reps==100 && us==1);
    assert(std::abs(score - purg::infer(x)) < 1e-8);
    assert(send("F 0 8 8 0.1 0 -0.1 3") == "ERR F\n");
    assert(send("F 1 nan 8 0.1 0 -0.1 3") == "ERR F\n");
    assert(send("2 0 25 7 8") == "ERR row\n");
    assert(send("3 0 25 7 nan") == "ERR nonfinite\n");
    assert(send(std::string(500, 'x')) == "ERR long line\n");
    assert(send("PING") == "READY\n");
    std::cout << "Protocol tests passed; inference score " << score << "\n";
}
