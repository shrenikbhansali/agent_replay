// Exploratory numerical moments of the mixed third batch in note 103.
// No tables, training or labels are used. For certificate use integer code.
#include <bits/stdc++.h>
using namespace std;

namespace {
const int N=50000, W=2;
struct Dist {
  int lo{};
  vector<double> p;
  Dist() = default;
  // # of m hits in s of n. Sum outwards near the mode.
  Dist(int n,int m,int s) {
    assert(m>=0&&m<=n&&s>=0&&s<=n);
    int start=max(0,s+m-n),end=min(m,s);
    int mid=int((m+1LL)*(s+1)/(n+2));
    assert(start<=mid&&mid<=end);
    lo=mid;
    double z=1.,total=z;
    while(lo>start&&z>1e-30) {
      z*=double(lo)*(n-m-s+lo)/((m-lo+1.)*(s-lo+1.));
      p.push_back(z); total+=z; --lo;
    }
    reverse(p.begin(),p.end());
    p.push_back(1);
    z=1;
    for(int a=mid;a<end&&z>1e-30;++a) {
      z*=double(m-a)*(s-a)/((a+1.)*(n-m-s+a+1.));
      p.push_back(z); total+=z;
    }
    for(auto &x:p)x/=total;
  }
};
struct Quad {
  double a=0,b=0,c=0; // a+bv+cv^2
  double bias0=0,bias1=0;
  Quad& add(const Quad& v,double w){
    a+=w*v.a;b+=w*v.b;c+=w*v.c;
    bias0+=w*v.bias0;bias1+=w*v.bias1;
    return *this;
  }
  double at(double v)const{return a+v*(b+c*v);}
  pair<double,int> worst(int m)const{
    pair<double,int> best=max(make_pair(at(0),0),make_pair(at(1),m));
    if(c<0&&b>0&&b<-2*c){
      int t=clamp((int)round(-.5*m*b/c),0,m);
      best=max(best,make_pair(at(t/double(m)),t));
    }
    return best;
  }
};
struct Plan {
  int L=11200,K=500;
  double add=3.5,root=1.2,taper=.05,rate=.125;
  int j0=4;
  string label="blend";
  vector<int> prefix;
  vector<double> mix;
  int J(int k)const{
    if(k<(int)prefix.size())return prefix[k];
    if(!k)return j0;
    double q=N*double(k)/(N-L+W*k);
    q+=max(0.,add+root*sqrt(k)-taper*k);
    return min((L-1)/W,1+int(q));
  }
  double lambda(int c)const {
    if(c<1)return 0;
    if(c<(int)mix.size())return mix[c];
    if(label=="half")return 0.;
    if(label=="fraction")return 1.;
    return min(1.,rate*c);
  }
  // Handle mixed correction exactly, conditional on the observed C and k.
  Quad one(int m,int k,int j0_,int j1_,int z) const {
    int h=W*j1_,hm=W*j0_,s=L-h;
    int C=m-z,a=C-k,j=min(j1_,C);
    assert(0<=a&&a<=s&&z<=h&&s>0);
    int G=h-W*j;
    double om=double(a)/s;
    double q=C*(N/double(N-h))-k*(1-om)*(N/double(N-h)-N/double(N-hm));
    double m0=0,m1=q,v0=0,v1=0,v01=0;
    if(k<=K&&G>0&&label!="deletion"){
      // g(C) and g(C-1). If a=0 all terms involving g(C-1) will drop.
      int now=C<=j1_-2?G:0;
      int prev=a?G+W:0;
      double x=now*lambda(C),y=prev*lambda(C-1);
      double b0=((1-om)*(now-x)+om*(prev-y))*.5;
      double b1=(1-om)*x+om*y;
      double r=z/double(h);
      double var=r*(1-r)*(h-G)/(G*double(h-1));
      m0+=b0*r-.5*(prev-y)*om;
      m1+=b1*r-y*om;
      v0=b0*b0*var; v1=b1*b1*var; v01=b0*b1*var;
    }
    if(!j)assert(m1==0&&v1==0);
    double chk=(j&&m>1)?(m1*m1+v1)*(m-j)/(double(j)*(m-1)):0.;
    double d=m1-m;
    return {m0*m0+v0,2*(m0*d+v01)+chk,d*d+v1-chk,m0,d};
  }
  Quad conditional(int m,int k,int jprev,int jcurr) const {
    Dist z(L,m-k,W*jcurr);int lost=z.lo;
    Quad a;
    for(double p:z.p)a.add(one(m,k,jprev,jcurr,lost++),p);
    return a;
  }
  Quad law(int m) const {
    Quad risk;
    Dist hits(N,m,N-L);
    int k=hits.lo;
    for(double pk:hits.p){
      risk.add(conditional(m,k,J(max(k-1,0)),J(k)),pk);
      ++k;
    }
    assert(abs(risk.bias1)<3e-8&&abs(risk.bias0)<3e-8);
    Quad out;out.add(risk,(N/W)/double(1LL*m*m));
    return out;
  }
};
vector<int> grid(int cut=600,int step=75) {
  vector<int> ms;
  for(int m=1;m<=cut;++m)ms.push_back(m);
  for(int m=cut+step;m<=3000;m+=step)ms.push_back(m);
  for(int m:{3400,4000,5000,5350,5800,6000,6250,6500,6750,7000,7100,7125,7150,7250,7300,7400,7500,8000,8500,9000,10000,12000,16000,20000,25000,32000,40000,47000,49000,50000})
    if(m>cut)ms.push_back(m);
  return ms;
}
struct Res {double best=0;int m=0,t=0;};
Res profile(const Plan& p,const vector<int>& ms, ostream *print=nullptr){
  Res r;
  for(int m:ms){
    Quad q=p.law(m);
    auto [val,t]=q.worst(m);
    if(print)(*print)<<p.label<<','<<p.L<<','<<p.K<<','<<p.j0<<','<<p.add<<','<<p.root<<','<<p.taper<<','<<p.rate<<','<<m<<','<<t<<','<<val<<','<<q.a<<','<<q.b<<','<<q.c<<','<<q.at(1)<<','<<q.at(.5)<<','<<p.J(min(m,N-p.L))<<'\n';
    if(val>r.best)r={val,m,t};
  }
  return r;
}
void header(ostream& f) {
 f<<setprecision(16)<<"label,L,K,j0,add,root,taper,rate,m,t,worst,zero,linear,quadratic,all,half,j_at_m\n";
}
}

int main(int argc,char**argv) {
  assert(argc>=3);
  string mode=argv[1];
  assert(!ifstream(argv[2]).good());
  ofstream out(argv[2]);assert(out.good());header(out);
  if(mode=="basic"){
    Plan p;
    for(int L:{8250,10000,11000,11200,11500,12000,13000}){
      p.L=L;
      for(string l:{"blend","half","fraction","deletion"}){
        p.label=l;
        auto v=profile(p,grid(140,250),&out);
        cout<<L<<" "<<l<<" "<<v.best<<" "<<v.m<<" "<<v.t<<endl;
      }
    }
  }else if(mode=="small"){
    assert(argc>=4);
    Plan p;p.L=atoi(argv[3]);
    vector<int> ms(40);iota(ms.begin(),ms.end(),1);
    for(int j0=3;j0<=6;j0++){
      p.j0=j0;Res best{1.e8,0,0};Plan save;
      for(int a=0;a<=12;++a)for(int g=0;g<=15;++g)for(int q=0;q<=12;++q) {
        p.add=1.+a*.25;p.root=.25+g*.15;p.rate=.025*q;
        Res w=profile(p,ms);
        if(w.best<best.best){best=w;save=p;}
      }
      auto val=profile(save,grid(),&out);
      cout<<p.L<<" "<<j0<<" "<<save.add<<" "<<save.root<<" "<<save.rate<<" "<<best.best<<" "<<best.m<<" "<<best.t<<" grid "<<val.best<<" "<<val.m<<" "<<val.t<<endl;
    }
  }else assert(false);
}

