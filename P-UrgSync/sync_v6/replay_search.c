#include <stdint.h>
/* Same 16 age slots and causal gate as V5. Search counts only. */
void replay_search(int n, const uint8_t *reset, const uint8_t *guard,
                   const uint8_t *req, const int32_t *shadow,
                   int percent, int32_t *out) {
    int last=0, sent=0, optional=0, violations=0, overruns=0, maxex=0, breaches=0, suppressed=0;
    for(int t=0;t<n;t++) {
        int age=t-last, kind=0, extra=shadow[t]*percent/100, cap=shadow[t]+extra;
        if(reset[t]) kind=1;
        else {
            if(guard[16*t+age]) { kind=2; violations++; }
            else if(age>=15) kind=3;
            else if(req[16*t+age]) {
                if(optional+1<=extra && sent+1<=cap) kind=4;
                else suppressed++;
            }
        }
        if(kind) { sent++; last=t; if(kind==4) optional++; }
        int excess=sent-cap;
        if(excess>0) { overruns++; if(excess>maxex) maxex=excess; }
        if(optional>extra) breaches++;
    }
    out[0]=sent;out[1]=violations;out[2]=optional;out[3]=overruns;out[4]=maxex;out[5]=breaches;out[6]=suppressed;
    out[7]=shadow[n-1]+shadow[n-1]*percent/100;
}
