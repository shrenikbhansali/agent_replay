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
    if(c<1)return .5;
    if(c<(int)mix.size())return mix[c];
    if(label=="half")return 0.;
    if(label=="fraction")return 1.;
    return min(1.,.5+rate*c);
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
      double b0=((1-om)*x+om*y);
      double b1=0;
      double r=z/double(h);
      double var=r*(1-r)*(h-G)/(G*double(h-1));
      m0+=b0*r-y*om;
      m1+=0;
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


Quad combined(Plan p,int m,double w) {
    Quad result;
    p.j0=4;
    if(m>70||w==0)return p.law(m);
    result.add(p.law(m),1-w);
    p.j0=3;result.add(p.law(m),w);
    return result;
}
int main(int argc,char **argv) {
    assert(argc==3);
    string tag=argv[1],path=argv[2];
    assert(!ifstream(path).good());
    ofstream out(path);
    out<<setprecision(16)<<"L,w,rho,add,root,taper,m,t,worst,q0,q1,q2,all,half,j\n";
    Plan p;p.K=900;p.add=2.5;p.root=1.5;p.taper=.08;
    auto check=[&](const vector<int>& ms,double w,bool fine){
        Res r;
        for(int m:ms) {
            Quad q=combined(p,m,w);
            auto [val,t]=q.worst(m);
            if(val>r.best)r={val,m,t};
            if(fine)out<<p.L<<","<<w<<","<<p.rate<<","<<p.add<<","<<p.root<<","<<p.taper<<","<<m<<","<<t<<","<<val<<","<<q.a<<","<<q.b<<","<<q.c<<","<<q.at(1)<<","<<q.at(.5)<<","<<p.J(min(m,N-p.L))<<"\n";
        }
        return r;
    };
    if(tag=="choose"){
        p.L=11250;
        vector<int> ms;
        for(int m=1;m<=40;++m)ms.push_back(m);
        for(int m=41;m<=250;m+=3)ms.push_back(m);
        for(double w:{.0,.025,.05,.0625})for(double rate:{.04,.045,.05,.055,.06}){
            p.rate=rate;
            auto val=check(ms,w,true);
            cout<<w<<" "<<rate<<" "<<val.best<<" "<<val.m<<" "<<val.t<<endl;
        }
    }else if(tag=="high"){
        p.L=11250;p.rate=.05;vector<int> ms;
        for(int m=1;m<=2500;++m)ms.push_back(m);
        for(int m=2510;m<=13000;m+=10)ms.push_back(m);
        for(int m=13100;m<=50000;m+=100)ms.push_back(m);
        auto val=check(ms,.05,true);
        cout<<val.best<<" "<<val.m<<" "<<val.t<<endl;
    }else if(tag=="initial") {
        vector<int> ms(40);iota(ms.begin(),ms.end(),1);
        for(int L:{11000,11125,11200,11250,11300,11400}) for(double w:{0.,.01,.04,.05,.06}){
            p.L=L;double save=0;Res best{1e6,0,0};
            for(int i=0;i<=100;++i){
                p.rate=.002*i;
                Res cur=check(ms,w,false);
                if(cur.best<best.best){best=cur;save=p.rate;}
            }
            p.rate=save;
            Res result=check(ms,w,true);
            cout<<L<<" "<<w<<" "<<save<<" "<<result.best<<" "<<result.m<<" "<<result.t<<endl;
        }
    }else if(tag=="curve"){
        p.L=11250;
        for(double t:{.04,.05,.06,.07,.08,.09,.1,.11,.12}){
            p.rate=t;
            Res result=check(grid(900,50),.04,true);
            cout<<p.L<<" "<<t<<" "<<result.best<<" "<<result.m<<" "<<result.t<<endl;
        }
    }else if(tag=="free"){
        vector<int> ms(24);iota(ms.begin(),ms.end(),1);
        for(int L:{11150,11250,11300,11350,11400})for(double w:{0.,.04,.06,.08}) {
            p.L=L;
            p.mix={.5};
            for(int k=1;k<=24;++k) {
                double best=1.e8;int pos=-1;
                p.mix.push_back(0.);
                for(int i=50;i<=100;++i) {
                    p.mix[k]=.01*i;
                    auto [val,t]=combined(p,k+1,w).worst(k+1);
                    if(val<best){best=val;pos=i;}
                }
                p.mix[k]=.01*pos;
            }
            auto result=check(ms,w,true);
            cout<<L<<" "<<w<<" "<<result.best<<" "<<result.m<<" "<<result.t<<" choices";
            for(auto a:p.mix)cout<<" "<<a;
            cout<<endl;
        }
    }else assert(false);
}

