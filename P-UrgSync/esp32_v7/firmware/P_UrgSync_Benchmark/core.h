#pragma once
#include <stdint.h>
#include <math.h>
#include <algorithm>
#include "model.h"
namespace purg {
// Reference precision: double normalization/requantization; float32 score.
inline int quant(double x,int lo,int hi) {
  // Explicit nearest-even, independent of the floating-point rounding mode.
  x=std::max(double(lo),std::min(double(hi),x)); double f=floor(x), d=x-f;
  int n=int(f); return n+(d>0.5 || (d==0.5 && n%2!=0));
}
inline float infer(const double f[6]) {
  int q[6],h[8];
  for(int i=0;i<6;i++) q[i]=quant(std::max(-6.,std::min(6.,(f[i]-frozen::mean[i])/frozen::scale[i]))/frozen::in0,-127,127);
  for(int j=0;j<8;j++) {int32_t a=frozen::b0[j];for(int i=0;i<6;i++)a+=q[i]*frozen::w0[i][j];h[j]=quant(std::max(0.,double(a)*frozen::in0*frozen::ws0)/frozen::out0,0,127);}
  int32_t a=frozen::b1;for(int j=0;j<8;j++)a+=h[j]*frozen::w1[j];
  return float(1./(1.+exp(-double(a)*frozen::out0*frozen::ws1)));
}
struct Config {float proximity=.95f,risk=.8f,threshold=.8f;uint32_t gate=10,quota=25;};
struct Counts {uint64_t rows=0,packets=0,violations=0,reset=0,heartbeat=0,optional=0,proximity=0,nn_packets=0,shadow=0,opportunities=0,calls=0,risk_skips=0,credit_skips=0,disabled_skips=0,gate_blocked=0,no_do=0,prefix_overruns=0,max_overrun=0,optional_breaches=0,inference_breaches=0;};
inline uint64_t credit(uint64_t n,uint32_t pct){return (n/100)*pct+(n%100)*pct/100;}
struct Decision {int action=0;bool called=false;float score=-1;};
struct Engine {
  Config cfg; Counts c; double last[3]={},ref[3]={},hist[6]={}; int age=0,ra=0,nh=0;bool started=false; int channels=0;
  explicit Engine(Config p=Config()):cfg(p){}
  static double bound(int j){return j==0?.5:j==1?.2:.75;}
  static bool guard(const double x[3],const double held[3],int n){for(int j=0;j<n;j++)if(fabs(x[j]-held[j])>bound(j)+1e-10)return true;return false;}
  static void copy(double dst[3],const double src[3],int n){for(int j=0;j<n;j++)dst[j]=src[j];}
  // Each input is a valid complete minute. Caller supplies reset on gaps;
  // new series/partition requires a new Engine. Ideal delivery, not radio ACK.
  Decision step(const double x[3],int n,bool gap){
    Decision d; if(n<1||n>3)return d;for(int j=0;j<n;j++)if(!isfinite(x[j]))return d;
    if(started&&n!=channels)return d;
    gap=gap||!started;started=true;channels=n;c.rows++;
    if(gap){age=ra=nh=0;}else{age++;ra++;}
    if(n==3){if(nh<6)hist[nh++]=x[2];else{for(int j=0;j<5;j++)hist[j]=hist[j+1];hist[5]=x[2];}}
    else if(nh<6)nh++;
    if(gap||ra>=15||guard(x,ref,n)){c.shadow++;copy(ref,x,n);ra=0;}
    uint64_t extra=credit(c.shadow,cfg.gate),cap=c.shadow+extra;
    if(gap){d.action=1;c.reset++;}
    else if(guard(x,last,n)){d.action=2;c.violations++;}
    else if(age>=15){d.action=3;c.heartbeat++;}
    else if(nh==6){
      if(c.optional+1>extra||c.packets+1>cap)c.gate_blocked++;
      else {float prox=0;for(int j=0;j<n;j++)prox=std::max(prox,float(fabs(x[j]-last[j])/bound(j)));
        if(prox>=cfg.proximity){d.action=4;c.proximity++;}
        else if(n!=3)c.no_do++;
        else {c.opportunities++;float risk=float(std::max(fabs(x[2]-last[2]),fabs(x[2]-hist[0]))/.75);
          if(cfg.quota==0)c.disabled_skips++;
          else if(risk<cfg.risk)c.risk_skips++;
          else if(c.calls+1>credit(c.opportunities,cfg.quota))c.credit_skips++;
          else {double mean=0,sd=0;for(double v:hist)mean+=v;mean/=6;for(double v:hist)sd+=(v-mean)*(v-mean);sd=sqrt(sd/6);
            double f[6]={x[2],mean,sd,(x[2]-hist[0])/5.,x[2]-last[2],double(age)};
            d.called=true;d.score=infer(f);c.calls++;if(d.score>=cfg.threshold){d.action=4;c.nn_packets++;}
          }
        }
      }
    }
    if(d.action){c.packets++;if(d.action==4)c.optional++;copy(last,x,n);age=0;}
    if(c.packets>cap){c.prefix_overruns++;c.max_overrun=std::max(c.max_overrun,c.packets-cap);}
    c.optional_breaches+=c.optional>extra;c.inference_breaches+=c.calls>credit(c.opportunities,cfg.quota);return d;
  }
};
inline Config mode(int id){Config c;if(id==0){c.gate=0;c.quota=0;}else if(id==1)c.quota=0;else if(id==2){c.quota=100;c.risk=0;}else if(id==3)c.quota=100;else if(id==5){c.quota=0;c.proximity=.9f;}return c;}
}
