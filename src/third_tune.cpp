// Local checks after note 103's simple search. Does the singleton really have to bind?
#define main exploratory
#include "third_search.cpp"
#undef main
namespace {
Quad mixrisk(const Plan& p,int m,double w) {
  Plan alt=p;alt.j0=3;
  Quad out;
  out.add(p.law(m),1-w);
  if(m<=64&&w)out.add(alt.law(m),w);
  return out;
}
Res solve(Plan& p,int end,double w,ostream* file=nullptr) {
  Res r;
  p.mix={0.};
  for(int m=1;m<=end;++m){
    if(m>=2)p.mix.push_back(0.);
    double lo=1.e8,save=0;
    for(int i=0;i<=(m==1?0:200);++i) {
      p.mix.back()=.005*i;
      auto [s,_]=mixrisk(p,m,w).worst(m);
      if(s<lo){lo=s;save=p.mix.back();}
    }
    p.mix.back()=save;
    Quad v=mixrisk(p,m,w);
    auto [a,t]=v.worst(m);
    if(a>r.best)r={a,m,t};
    if(file)*file<<p.L<<","<<w<<","<<m<<","<<p.J(m-1)<<","<<save<<","<<a<<","<<t<<","<<v.at(1)<<","<<v.at(.5)<<"\n";
  }
  return r;
}
}
int main(int argc,char**argv){
  assert(argc==3);string tag=argv[1],path=argv[2];assert(!ifstream(path).good());
  ofstream out(path); out<<setprecision(16);
  Plan p;p.K=900;p.rate=.125;p.add=2.5;p.root=1.45;p.taper=.05;
  if(tag=="early"){
    out<<"L,weight,m,J,lambda,risk,t,all,half\n";
    for(int L:{11000,11125,11200,11250,11300,11400})for(double w:{0.,.01,.04,.05}){
      p.L=L;
      auto early=solve(p,25,w,&out);
      cout<<L<<" "<<w<<" "<<early.best<<" "<<early.m<<" "<<early.t<<endl;
    }
  }else if(tag=="middle"){
    header(out);
    p.L=11250;
    vector<int> ms;
    for(int m=15;m<=2000;m+=5)ms.push_back(m);
    for(int m=2000;m<=4000;m+=50)ms.push_back(m);
    for(double t:{.038,.044,.05,.06,.07,.08}){
      p.taper=t;
      auto val=profile(p,ms,&out);
      cout<<t<<" "<<val.best<<" "<<val.m<<" "<<val.t<<endl;
    }
  }else if(tag=="cap"){
    header(out);
    vector<int> ms;
    for(int m=4000;m<=10500;m+=25)ms.push_back(m);
    for(int m=10500;m<=50000;m+=500)ms.push_back(m);
    for(int L:{11125,11250,11300}){
      p.L=L;
      auto val=profile(p,ms,&out);
      cout<<L<<" "<<val.best<<" "<<val.m<<" "<<val.t<<endl;
    }
  }else assert(false);
}
