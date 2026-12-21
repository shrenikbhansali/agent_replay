// Exploratory floating search for B3(absolute tolerance), study 116.
// Full two-level probability sums near the suspected worst tables.
// No input or prediction data. Here W=2 and n=50000.
#include <cassert>
#include <algorithm>
#include <vector>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <array>
using namespace std;
const int n=50000,N=25000;
using Dist=vector<pair<int,double>>;
void hg(int a,int m,int s,Dist &v) {
    int k=(m+1)*(s+1LL)/(a+2),lo=max(0,m+s-a),hi=min(m,s);
    v.clear();double sum=1;
    v.emplace_back(k,1);
    double w=1;
    for(int i=k;i<hi && w>1e-21;i++) {
        w*=double(m-i)*(s-i)/((i+1.)*(a-m-s+i+1));
        v.emplace_back(i+1,w);sum+=w;
    }
    w=1;
    for(int i=k;i>lo && w>1e-21;i--) {
        w*=double(i)*(a-m-s+i)/((m-i+1.)*(s-i+1));
        v.emplace_back(i-1,w);sum+=w;
    }
    for(auto &p:v)p.second/=sum;
}
struct Plan{
    int R,b,root,cut,through,variant;
    // inflated rate in units of 1/10. Direct plug-in, if root=b=0.
    int J(int c)const{
        double v=c+(b+floor(sqrt(1.*root*root*c)))/10.;
        return min((n-R)/2,int(floor(n*v/(R+2*v))));
    }
};
struct score{
    double Q,H;
    pair<double,int> ratio(int m,double floorval=1.)const{
        vector<int> tests{0,1,m};
        auto near=[&](double t){
            if(isfinite(t)&&0<=t&&t<=m){tests.push_back(t);if(t<m)tests.push_back(int(t)+1);}
        };
        if(H>Q)near(.5*m*H/(H-Q));
        // D/(1+2m/nN) in counts. Conservatively use this for both modes.
        double sc=m/(N+2.*m/n);
        if(sc*n>=4*floorval){
            double v=2*floorval/(sc*(1+sqrt(max(0.,1-4*floorval/(sc*n)))));
            near(v);near(n-v);
        }
        pair<double,int> best{0.,0};
        for(int t:tests){
            double p=double(t)/m;
            double ratio=(Q*p*p+H*p*(1-p))/max(floorval,sc*t*(1-double(t)/n));
            if(best.first<ratio)best={ratio,t};
        }
        return best;
    }
};
score test(int m,const Plan &a) {
    int L=n-a.R;
    Dist u,z;hg(n,m,a.R,u);
    double Q=0,H=0;
    for(auto [c,p]:u){
        int J=a.J(c);
        int h=2*J,s=n-h;
        hg(L,m-c,h,z);
        double qc=0,hc=0;
        for(auto [d,w]:z) {
            int C=m-d,j=min(C,J);
            int f=c>a.through||C>=J?0:(h-2*C)/(c<=a.cut?1:3);
            bool old=c>a.cut;
            double q,qp=0,hh=0;
            if(!j){q=0;}
            else if(!f) {
                q=double(n)*C/s;
                hh=q*q*(m-j)/j;
            } else {
                double b=(1.*f*d)/h;
                double var=b*(h-d)*(h-f)/(h*(h-1.));
                // conditional mean and variance of C + fresh hits
                double r=double(n)/(s+f);
                q=r*(C+b);
                qp=r*r*var;
                if(old)hh=r*r*((C+b)*(d-b)-var);
                else hh=(qp+q*q)*d/C;
            }
            qc+=w*((q-m)*(q-m)+qp);
            hc+=w*hh;
        }
        Q+=p*qc;H+=p*hc;
    }
    return score{Q,H/max(1,m-1)};
}

int main(int argc,char**argv){
    assert(argc>=3);
    int mode=stoi(argv[1]);
    ofstream out(argv[2]);assert(out);
    out.precision(12);cout.precision(9);
    if(mode==1){
        vector<Plan> plans{{16666,0,0,0,-1,0},{16666,10,0,0,-1,0},{16666,70,20,0,-1,0},
            {47500,20,5,0,-1,0},{18000,30,20,95,-1,0},{18000,30,20,95,600,0},{18000,30,20,95,50000,0}};
        out<<"plan,m,Q,H,ratio,t\n";
        for(int i=0;i<int(plans.size());i++){
            double v=0;int y=0;
            for(int m:{1,10,50,100,145,154,158,159,162,170,175,185,190,200,205,210,215,220,225,230,240,245,250,255,260,265,270,272,275,280,285,290,295,300,310,320,335,350,375,400,450,500,550,600,700,800,900,1000,1100,1200,1400,1500,1700,1900,2200,2600,3300,4400,5500,7000,10000,16000,24000,30000,36500,42000,47000,49999,50000}){
                score c=test(m,plans[i]);auto [z,t]=c.ratio(m);
                out<<i<<","<<m<<","<<c.Q<<","<<c.H<<","<<z<<","<<t<<"\n";
                if(v<z)v=z,y=m;
            }
            cout<<i<<" peak "<<v<<" at "<<y<<endl;
        }
    } else if(mode==2){
        assert(argc>=4);
        int R=stoi(argv[3]);
        out<<"R,b,root,cut,score,m,t\n";
        double best=20;
        for(int b:{0,10,20,30,40,50,60,70,80,90,100})for(int power:{10,12,14,16,18,20,22,24})for(int shift:{200,240,260,280,300,340}){
            Plan a{R,b,power,int(1.*R*shift/n),600,0};
            double v=0;int mm=-1,tt=-1;
            for(int m:{50,100,140,156,159,165,170,175,180,185,190,200,215,230,240,250,260,270,280,290,300,310,320,340,360,380,400,450,500,580,640,750,1000,1300,1500,1650,1800,2100,3000,6000,15000,40000,49999,50000}){
                auto [z,t]=test(m,a).ratio(m);
                if(z>v)v=z,mm=m,tt=t;
                if(v>best+.01)break;
            }
            out<<R<<","<<b<<","<<power<<","<<a.cut<<","<<v<<","<<mm<<","<<tt<<"\n";
            if(v<best){
                best=v;
                cout<<R<<" b="<<b<<" p="<<power<<" limit="<<a.cut<<" val="<<v<<" m="<<mm<<" t="<<tt<<endl;
            }
        }
    } else {
        assert(argc>=10);
        Plan a{stoi(argv[3]),stoi(argv[4]),stoi(argv[5]),stoi(argv[6]),stoi(argv[7]),0};
        out<<"m,Q,H,ratio,t\n";
        double v=0;int mm=0,tt=0;
        for(int m=stoi(argv[8]);m<=stoi(argv[9]);m++){
            score r=test(m,a);
            auto [z,t]=r.ratio(m);
            if(z>v)v=z,mm=m,tt=t;
            out<<m<<","<<r.Q<<","<<r.H<<","<<z<<","<<t<<"\n";
        }
        cout<<"peak="<<v<<" m="<<mm<<" t="<<tt<<endl;
    }
}

