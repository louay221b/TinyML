/* Offline candidate search for P-UrgSync V8; not ESP32 firmware. */
#include <stdint.h>
#include <math.h>
#include <string.h>
enum {PACKETS,PRE,RESET,GUARD,HEART,OPTIONAL,PROX,LINEAR,NN,PERIOD,OPP,CALL,
 RISK_SKIP,CREDIT_SKIP,DISABLED,BLOCKED,OVERRUN,MAXOVER,OPTBREACH,NNBREACH,FINALCAP,NKEYS};
/* modes 0 reactive, 1 unguarded periodic, 2 guarded periodic, 3 proximity,
   4 proximity+linear, 5 proximity+selective NN */
void native_replay(int n,int stride,const int64_t *ts,const double *x,
 const uint8_t *reset,const uint8_t *history,const int64_t *shadow,
 const float *risk,const float *scores,const float *linear,
 int mode,int period,int gate,int quota,double prox,double risk_th,double threshold,
 int64_t *o,uint8_t *actions) {
    const double bud[3]={.5,.2,.75};
    memset(o,0,sizeof(int64_t)*NKEYS);
    int last=0;
    for(int i=0;i<n;i++){
        int64_t extra=shadow[i]*gate/100,cap=shadow[i]+extra;
        int act=0;
        if(reset[i]){act=1;o[RESET]++;}
        else{
            int64_t age=ts[i]-ts[last];int bad=0;double proximity=0;
            for(int j=0;j<3;j++){
                double e=fabs(x[3*i+j]-x[3*last+j]);
                if(e>bud[j]+1e-10)bad=1;
                double p=e/bud[j];if(p>proximity)proximity=p;
            }
            o[PRE]+=bad;
            if(mode==1){if(age>=period){act=7;o[PERIOD]++;}}
            else if(bad){act=2;o[GUARD]++;}
            else if(age>=900){act=3;o[HEART]++;}
            else if(mode>=2 && (mode==2 ? age>=period : history[i])){
                if(o[OPTIONAL]+1>extra || o[PACKETS]+1>cap)o[BLOCKED]++;
                else if(mode==2){act=7;o[PERIOD]++;o[OPTIONAL]++;}
                else if(proximity>=prox){act=4;o[PROX]++;o[OPTIONAL]++;}
                else if(mode==4){
                    int idx=i*stride+i-last;
                    if(linear[idx]>=(float)threshold){act=5;o[LINEAR]++;o[OPTIONAL]++;}
                }else if(mode==5){
                    int idx=i*stride+i-last;
                    o[OPP]++;
                    if(quota==0)o[DISABLED]++;
                    else if(risk[idx]<(float)risk_th)o[RISK_SKIP]++;
                    else if(o[CALL]+1>o[OPP]*quota/100)o[CREDIT_SKIP]++;
                    else{
                        o[CALL]++;
                        if(scores[idx]>=(float)threshold){act=6;o[NN]++;o[OPTIONAL]++;}
                    }
                }
            }
        }
        if(act){o[PACKETS]++;last=i;}
        if(actions)actions[i]=(uint8_t)act;
        if(mode!=1){
            int64_t excess=o[PACKETS]-cap;
            if(excess>0){o[OVERRUN]++;if(excess>o[MAXOVER])o[MAXOVER]=excess;}
            o[OPTBREACH]+=o[OPTIONAL]>extra;
            o[NNBREACH]+=o[CALL]>o[OPP]*quota/100;
            o[FINALCAP]=cap;
        }
    }
}
