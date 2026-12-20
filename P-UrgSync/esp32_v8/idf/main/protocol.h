#pragma once
#include "core.h"
#include <cstdio>
#include <cstring>
#include <cstdint>
namespace v8 {
template<class Platform> struct Protocol {
    Platform& p; Engine engine{}; char line[192]{}; unsigned used=0; bool overflow=false,active=false;
    explicit Protocol(Platform& platform):p(platform){}
    void emit(const char* s){p.write(s,std::strlen(s));}
    void command() {
        char extra=0; unsigned mode=0,seq=0,reset=0,dt=0;
        double x[3];
        char out[400];
        if(!std::strcmp(line,"INFO")){
            std::snprintf(out,sizeof(out),"INFO V8 %s %s %s %u %u %u %u %u\n",
                MODEL_SHA,SELECTION_SHA,p.version(),p.cpu_mhz(),unsigned(sizeof(Engine)),p.free_heap(),p.min_free_heap(),CAPACITY);
        } else if(std::sscanf(line,"START %u %c",&mode,&extra)==1 && mode<sizeof(POLICIES)/sizeof(POLICIES[0])) {
            engine.begin(mode);active=true;std::snprintf(out,sizeof(out),"START %u\n",mode);
        } else if(!std::strcmp(line,"END") && active) {
            active=false;const auto& c=engine.counts;
            std::snprintf(out,sizeof(out),"END %u %u %u %u %u %u %u %u %u %u %u %u %u %u\n",
                unsigned(c.rows),unsigned(c.packets),unsigned(c.violations),unsigned(c.calls),unsigned(c.opportunities),unsigned(c.shadow),unsigned(c.optional),unsigned(c.optional_breaches),unsigned(c.inference_breaches),
                unsigned(c.overrun_rows),unsigned(c.max_overrun),unsigned(c.history_max),p.free_heap(),p.min_free_heap());
        } else if(!std::strcmp(line,"BENCH") && !active){
            // Synthetic fixed-input kernel benchmark, not a dataset row or a replay decision.
            constexpr unsigned N=128; double f[6]={7.9,8.,.3,-.12,-.4,4.};
            volatile float checksum=0; auto t0=p.now_us();
            for(unsigned i=0;i<N;i++){f[0]=7.9+double(i%17)*.01;checksum=checksum+predict(f);}
            auto elapsed=p.now_us()-t0;
            std::snprintf(out,sizeof(out),"BENCH %u %lld %.9g\n",N,(long long)elapsed,double(checksum));
        } else if(active && std::sscanf(line,"ROW %u %u %u %lf %lf %lf %c",&seq,&reset,&dt,&x[0],&x[1],&x[2],&extra)==6 &&
                  seq==engine.counts.rows && reset<=1) {
            Decision d;auto t0=p.now_us();bool ok=engine.step(reset,dt,x,d);auto elapsed=p.now_us()-t0;
            if(!ok){active=false;emit("ERR invalid state or history capacity\n");return;}
            std::snprintf(out,sizeof(out),"ROW %u %d %d %.9g %d %d %u %u %lld\n",
                seq,d.action,d.called,double(d.score),d.opportunity,d.violation,unsigned(engine.counts.shadow),
                unsigned(engine.counts.optional),(long long)elapsed);
        } else {active=false;emit("ERR invalid command or sequence\n");return;}
        emit(out);
    }
    void feed(char ch){
        if(ch=='\r')return;
        if(ch=='\n'){
            if(overflow){active=false;emit("ERR line overflow\n");}
            else {line[used]=0;command();}
            used=0;overflow=false;
        } else if(used+1<sizeof(line))line[used++]=ch;
        else overflow=true;
    }
};
}
