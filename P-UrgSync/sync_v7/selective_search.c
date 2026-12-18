#include <stdint.h>
/* Output counts [sent, guard, optional, proximity sends, NN sends,
   DO opportunities, calls, risk skips, credit skips, disabled skips,
   gate-blocked eligible, no-DO skips, prefix total overrun minutes,
   max total overrun, optional prefix breaches, inference prefix breaches,
   final total cap, reset sends, heartbeat sends].
   Precomputed masks are used only by offline enumeration. */
void selective_search(int n,const uint8_t *reset,const uint8_t *guard,
 const uint8_t *eligible,const uint8_t *prox,const uint8_t *risk,
 const uint8_t *nn,const int32_t *shadow,int has_do,int gate,int quota,
 int32_t *o) {
 int last=0;
 for(int i=0;i<19;i++)o[i]=0;
 for(int t=0;t<n;t++){
    int age=t-last, ix=t*16+age, kind=0;
    int extra=shadow[t]*gate/100, cap=shadow[t]+extra;
    if(reset[t]){kind=1;o[17]++;}
    else if(guard[ix]){kind=2;o[1]++;}
    else if(age>=15){kind=3;o[18]++;}
    else if(eligible[ix]){
       if(o[2]+1>extra || o[0]+1>cap)o[10]++;
       else if(prox[ix]){kind=4;o[3]++;}
       else if(!has_do)o[11]++;
       else{
          o[5]++;
          if(quota==0)o[9]++;
          else if(!risk[ix])o[7]++;
          else if(o[6]+1>o[5]*quota/100)o[8]++;
          else{ o[6]++; if(nn[ix]){kind=4;o[4]++;} }
       }
    }
    if(kind){o[0]++;last=t;if(kind==4)o[2]++;}
    int excess=o[0]-cap;
    if(excess>0){o[12]++;if(excess>o[13])o[13]=excess;}
    if(o[2]>extra)o[14]++;
    if(o[6]>o[5]*quota/100)o[15]++;
    o[16]=cap;
 }
}
