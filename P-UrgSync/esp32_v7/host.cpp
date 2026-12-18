#include "firmware/P_UrgSync_Benchmark/core.h"
#include <iostream>
#include <iomanip>
#include <string>
using namespace purg;
int main(int argc,char**argv){int id=argc>1?std::stoi(argv[1]):4;Engine e(mode(id));int n,g;double x[3];
  std::cout<<std::setprecision(9);while(std::cin>>n>>g>>x[0]>>x[1]>>x[2]){auto d=e.step(x,n,g!=0);std::cout<<d.action<<' '<<d.called<<' '<<d.score<<'\n';}
  const auto &c=e.c;
  std::cerr<<c.rows<<' '<<c.packets<<' '<<c.violations<<' '<<c.calls<<' '<<c.opportunities<<' '<<c.shadow<<' '<<c.optional<<' '<<c.optional_breaches<<' '<<c.inference_breaches<<' '<<c.prefix_overruns<<' '<<c.max_overrun<<'\n';
}
