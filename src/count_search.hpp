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

