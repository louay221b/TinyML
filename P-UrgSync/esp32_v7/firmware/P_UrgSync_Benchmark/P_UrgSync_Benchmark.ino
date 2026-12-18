#include <Arduino.h>
#include <esp_timer.h>
#include "core.h"
using namespace purg;
static Engine engine(mode(4));
static char line[256]; static size_t used=0; static bool overflow=false;
static volatile double bench_input[6]; static volatile float bench_sink=0;
void handle(char *s){
  if(strcmp(s,"PING")==0){Serial.println("READY");return;}
  if(strcmp(s,"S")==0){const auto &c=engine.c;Serial.printf("SUMMARY %llu %llu %llu %llu %llu %llu %llu %llu %llu %u %u %u %u\n",(unsigned long long)c.rows,(unsigned long long)c.packets,(unsigned long long)c.violations,(unsigned long long)c.calls,(unsigned long long)c.opportunities,(unsigned long long)c.shadow,(unsigned long long)c.optional,(unsigned long long)c.optional_breaches,(unsigned long long)c.inference_breaches,(unsigned)sizeof(Engine),(unsigned)ESP.getFreeHeap(),(unsigned)ESP.getMinFreeHeap(),(unsigned)ESP.getCpuFreqMHz());return;}
  int id; char trailing;
  if(sscanf(s,"M %d %c",&id,&trailing)==1&&id>=0&&id<=5){engine=Engine(mode(id));Serial.println("OK");return;}
  if(s[0]=='F'&&s[1]==' '){double f[6];int reps;
    if(sscanf(s,"F %d %lf %lf %lf %lf %lf %lf %c",&reps,&f[0],&f[1],&f[2],&f[3],&f[4],&f[5],&trailing)!=7||reps<1||reps>2000){Serial.println("ERR F");return;}
    for(int i=0;i<6;i++){if(!isfinite(f[i])){Serial.println("ERR F");return;}bench_input[i]=f[i];}
    const float score=infer(f); // warm-up, outside measurement
    int64_t start=esp_timer_get_time();for(int k=0;k<reps;k++){double x[6];for(int j=0;j<6;j++)x[j]=bench_input[j];bench_sink=infer(x);}int64_t elapsed=esp_timer_get_time()-start;
    Serial.printf("F %d %.9g %lld\n",reps,(double)score,(long long)elapsed);return;
  }
  int n,g;double x[3];
  if(sscanf(s,"%d %d %lf %lf %lf %c",&n,&g,&x[0],&x[1],&x[2],&trailing)!=5||n<1||n>3||(g!=0&&g!=1)||(engine.started&&engine.channels!=n)){Serial.println("ERR row");return;}
  for(int j=0;j<n;j++)if(!isfinite(x[j])){Serial.println("ERR nonfinite");return;}
  const int64_t start=esp_timer_get_time();auto d=engine.step(x,n,g!=0);const int64_t elapsed=esp_timer_get_time()-start;
  Serial.printf("D %d %d %.9g %lld\n",d.action,int(d.called),(double)d.score,(long long)elapsed);
}
void setup(){Serial.begin(115200);Serial.println("READY");}
void loop(){while(Serial.available()){char ch=(char)Serial.read();if(ch=='\r')continue;if(ch=='\n'){if(overflow)Serial.println("ERR long line");else{line[used]=0;handle(line);}used=0;overflow=false;}else if(!overflow){if(used+1<sizeof(line))line[used++]=ch;else overflow=true;}}}
