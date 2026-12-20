#include "idf/main/protocol.h"
#include <chrono>
#include <iostream>
struct Host {
    void write(const char* d,size_t n){std::cout.write(d,n);}
    int64_t now_us() const {return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();}
    unsigned free_heap() const{return 0;}
    unsigned min_free_heap() const{return 0;}
    unsigned cpu_mhz() const{return 0;}
    const char* version() const{return "DESKTOP";}
};
int main(){Host h;v8::Protocol<Host> p(h);char c;while(std::cin.get(c))p.feed(c);}
