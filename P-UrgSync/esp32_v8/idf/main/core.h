#pragma once
#include "model.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
namespace v8 {
constexpr double BUDGET[3]={.5,.2,.75};
constexpr double kBudgetEpsilon=1e-10;
constexpr unsigned CAPACITY=32;
struct Policy {unsigned gate,quota; double proximity; float risk,threshold; bool reactive;};
constexpr Policy POLICIES[]={
 {2,25,.9,1.f,.4f,false},     // primary
 {2,0,.9,1.f,.4f,false},      // no NN
 {2,100,.9,1.f,.4f,false},    // risk only
 {2,100,.9,0.f,.4f,false},    // always, same parameters
 {0,0,1.01,0.f,1.01f,true},  // reactive
 {5,100,1.01,0.f,.9f,false}   // independently calibrated always
};
inline int quant(double x,int lo,int hi) {
    return static_cast<int>(std::nearbyint(std::max(double(lo),std::min(double(hi),x))));
}
#if defined(__GNUC__)
__attribute__((noinline))
#endif
inline float predict(const double f[6]) {
    int8_t a[6], h[8];
    for (unsigned i=0;i<6;i++) {
        double z=std::max(-6.,std::min(6.,(f[i]-MEAN[i])/SCALE[i]));
        a[i]=static_cast<int8_t>(quant(z/IS0,-127,127));
    }
    for (unsigned j=0;j<8;j++) {
        int32_t acc=B0[j];
        for(unsigned i=0;i<6;i++) acc+=int32_t(a[i])*W0[i][j];
        double z=double(acc)*IS0*WS0;
        h[j]=static_cast<int8_t>(quant(std::max(0.,z)/OS0,0,127));
    }
    int32_t acc=B1;
    for(unsigned i=0;i<8;i++) acc+=int32_t(h[i])*W1[i];
    return static_cast<float>(1./(1.+std::exp(-double(acc)*IS1*WS1)));
}
struct Counts {uint32_t rows=0,packets=0,violations=0,calls=0,opportunities=0,shadow=0,optional=0,
    optional_breaches=0,inference_breaches=0,overrun_rows=0,max_overrun=0,history_max=0;};
struct Decision {int action=0,called=0,opportunity=0,violation=0; float score=-1.f;};
struct Sample {uint32_t t; double do_value;};
struct Engine {
    Policy policy=POLICIES[0]; Counts counts{};
    uint32_t t=0,last_t=0,shadow_t=0;
    double last[3]{},shadow_last[3]{};
    Sample hist[CAPACITY]{}; unsigned head=0,n=0;
    void begin(unsigned mode) {*this=Engine{};policy=POLICIES[mode];}
    static bool bad(const double x[3], const double held[3]) {
        for(unsigned j=0;j<3;j++) if(std::abs(x[j]-held[j])>BUDGET[j]+kBudgetEpsilon) return true;
        return false;
    }
    static void put(double held[3],const double x[3]) {for(unsigned j=0;j<3;j++) held[j]=x[j];}
    const Sample& at(unsigned i) const {return hist[(head+i)%CAPACITY];}
    bool step(bool reset,uint32_t dt,const double x[3],Decision& d) {
        d=Decision{};
        if(!std::isfinite(x[0])||!std::isfinite(x[1])||!std::isfinite(x[2])) return false;
        if(reset) {
            if(dt!=0) return false;
            t=last_t=shadow_t=0;head=n=0;
            put(last,x);put(shadow_last,x);
        } else {
            if(!counts.rows||!dt||dt>UINT32_MAX-t) return false;
            t+=dt;
        }
        while(n && t-at(0).t>300){head=(head+1)%CAPACITY;--n;}
        if(n==CAPACITY) return false; // do not silently truncate the causal history
        hist[(head+n)%CAPACITY]={t,x[2]};++n;
        counts.history_max=std::max(counts.history_max,uint32_t(n));
        if(reset||bad(x,shadow_last)||t-shadow_t>=900) {
            ++counts.shadow;shadow_t=t;put(shadow_last,x);
        }
        uint32_t credit=uint32_t(uint64_t(counts.shadow)*policy.gate/100);
        if(reset) d.action=1;
        else {
            uint32_t age=t-last_t;
            double err[3];for(unsigned j=0;j<3;j++)err[j]=std::abs(x[j]-last[j]);
            d.violation=bad(x,last);counts.violations+=d.violation;
            if(d.violation)d.action=2;
            else if(age>=900)d.action=3;
            else if(!policy.reactive && t>=300 && n>=2 &&
                    counts.optional+1<=credit && counts.packets+1<=counts.shadow+credit) {
                double prox=0.;for(unsigned j=0;j<3;j++)prox=std::max(prox,err[j]/BUDGET[j]);
                if(prox>=policy.proximity)d.action=4;
                else {
                    d.opportunity=1;++counts.opportunities;
                    float risk=float(std::max(err[2],std::abs(x[2]-at(0).do_value))/BUDGET[2]);
                    if(policy.quota && risk>=policy.risk && counts.calls+1<=uint64_t(counts.opportunities)*policy.quota/100) {
                        double mean=0.,var=0.;
                        for(unsigned i=0;i<n;i++)mean+=at(i).do_value;
                        mean/=n;
                        for(unsigned i=0;i<n;i++){double z=at(i).do_value-mean;var+=z*z;}
                        const double f[6]={x[2],mean,std::sqrt(var/n),
                            (x[2]-at(0).do_value)/(double(t-at(0).t)/60.),
                            x[2]-last[2],double(age)/60.};
                        d.score=predict(f);d.called=1;++counts.calls;
                        if(d.score>=policy.threshold)d.action=6;
                    }
                }
            }
        }
        if(d.action){++counts.packets;last_t=t;put(last,x);
            if(d.action==4||d.action==6)++counts.optional;
        }
        if(counts.optional>credit)++counts.optional_breaches;
        if(counts.calls>uint64_t(counts.opportunities)*policy.quota/100)++counts.inference_breaches;
        if(counts.packets>counts.shadow+credit){++counts.overrun_rows;
            counts.max_overrun=std::max(counts.max_overrun,counts.packets-counts.shadow-credit);}
        ++counts.rows; return true;
    }
};
}
