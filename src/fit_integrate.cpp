// Floating point checks and conditional risks only. Independent from
// integer arithmetic for the bound. Sum over the actual last purchases.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cassert>
#include <fstream>
#include <iostream>
#include <map>
#include <tuple>
#include <vector>
#include <string>
using namespace std;
using Pair=pair<int,double>;
constexpr double TINY=1.e-25;
int n,lastlook,extra;
bool calibrated;

vector<Pair> hg(int total,int hits,int sample){
    assert(0<=hits&&hits<=total && 0<=sample && sample<=total);
    int m=(int64_t(hits+1)*(sample+1))/(total+2);
    int lo=max(0,sample+hits-total),hi=min(sample,hits);
    assert(lo<=m&&m<=hi);
    vector<Pair> v;
    v.reserve(48);v.emplace_back(m,1.);
    double sum=1.,w=1.;
    for(int i=m;i<hi;++i){
        w*=double(hits-i)*(sample-i)/(double(i+1)*(total-hits-sample+i+1));
        if(w<TINY)break;
        v.emplace_back(i+1,w);sum+=w;
    }
    w=1.;
    for(int i=m;i>lo;--i){
        w*=double(i)*(total-hits-sample+i)/(double(hits-i+1)*(sample-i+1));
        if(w<TINY)break;
        v.emplace_back(i-1,w);sum+=w;
    }
    for(auto& x:v)x.second/=sum;
    return v;
}

int h_for(int L,int c,bool boot){
    int cap=1+int(53LL*n*c/(52*(n-L)+106*c));
    if(boot)cap=max(cap,c+2);
    return 2*min((L-1)/2,cap);
}

struct Cond{double prob=0,mid=0,var=0;};
struct Band{
    int p,L;
    bool boot;
    map<int,double> choices;
    map<int,Cond> cache;
    Cond get(int c){
        if(cache.count(c))return cache.at(c);
        Cond q;
        auto v=hg(n-L,c,p);
        for(auto [H,w]:v)if(choices.count(H)){
            double z=w*choices.at(H);
            q.prob+=z;q.mid+=z*(c-H);
        }
        if(q.prob>TINY){
            q.mid/=q.prob;
            for(auto [H,w]:v)if(choices.count(H)){
                double f=c-H-q.mid;
                q.var+=w*choices.at(H)*f*f/q.prob;
            }
        }
        cache[c]=q;return q;
    }
};

vector<Band> prepare(){
    vector<Band> v;int prev=0;
    for(int p:{256,1024,4096,lastlook}){
        for(int H=0;H<=min(1024,p);H++){
            if(H<64 && p<lastlook)continue;
            double good=1.;
            if(prev&&H>=64){
                good=0;
                for(auto [h,u]:hg(p,H,prev))if(h<64)good+=u;
            }
            if(good<TINY)continue;
            int a=H+7+int(sqrt(4*H));
            int den=p+2*a;
            int step=1;
            while(16*step*den<2*n*a)step*=2;
            int L=step*((2*n*a+den*step-1)/(den*step));
            L=min({L,extra,3*(n-p)/4});
            bool boost=calibrated&&(H>=9);
            if(v.empty()||v.back().p!=p||v.back().L!=L||v.back().boot!=boost)v.push_back(Band{p,L,boost,{},{}});
            v.back().choices.emplace(H,good);
        }
        prev=p;
    }
    return v;
}

int main(int argc,char**argv){
    assert(argc==5);
    n=stoi(argv[1]);int low=stoi(argv[2]),high=stoi(argv[3]);
    calibrated=n!=50000;
    assert(n==50000||(48848<=n&&n<=48850));
    lastlook=calibrated?15360:16384;
    extra=calibrated?n-16128:33600;
    assert(0<=low&&low<=high&&high<=n);
    auto bands=prepare();
    ofstream out(argv[4]);assert(out);
    out.precision(17);out<<"b,m,mass,bias,Q,H,L,unextended,verified,margin\n";
    for(int m=low;m<=high;++m){
        int l=n-m;
        long double mass=0,bias=0,Q=0,H=0,Lm=0,prior=0,ver=0,margin=0;
        for(auto& band:bands){
            const int p=band.p,R=n-p,L=band.L;
            if(band.choices.begin()->first>m||m>band.choices.rbegin()->first+R)continue;
            double center=double(m)*p/n;
            if(center+25*sqrt(center+1)+64<band.choices.begin()->first)continue;
            if(center-25*sqrt(center+1)>band.choices.rbegin()->first)continue;
            for(auto [c,w1]:hg(n,m,n-L)){
                Cond q=band.get(c);
                if(q.prob*w1<TINY)continue;
                int h=h_for(L,c,band.boot),hm=c?h_for(L,c-1,band.boot):h;
                int s=L-h;
                assert(hm<=h&&s>=1);
                for(auto [z,w2]:hg(L,m-c,h)){
                    double wt=q.prob*w1*w2;
                    if(wt<TINY)continue;
                    int C=m-z,j=min(C,h/2),a=C-c;
                    double simple=double(h)/(R-h);
                    double slope=simple-double(s-a)*R*(h-hm)/(double(s)*(R-h)*(R-hm));
                    double fit=C+a*simple+q.mid*slope,var=q.var*slope*slope;
                    assert(0<=fit&&fit<=n+1e-7);
                    assert(j||fit==0);
                    mass+=wt;
                    bias+=wt*(fit-m);
                    Q+=wt*(var+(fit-m)*(fit-m));
                    if(m>=2 && j)H+=wt*(fit*fit+var)*(m-j)/(double(j)*(m-1));
                    ver+=wt*j;
                    margin+=wt*(h-2*j);
                    if(l<2)continue;
                    double co=wt*((n-fit)*(n-fit)+var)/(l-1);
                    int omitted=h-z;
                    if(omitted<l)prior+=co*omitted/(l-omitted);
                    else assert(co<1e-11);
                    if(h==2*j){
                        if(omitted<l)Lm+=co*omitted/(l-omitted);
                    }else{
                        for(auto [x,w3]:hg(h,z,2*j)){
                            int missed=2*j-x;
                            assert(0<=missed&&missed<=omitted);
                            if(missed<l)Lm+=co*w3*missed/(l-missed);
                            else assert(co<1e-11);
                        }
                    }
                }
            }
        }
        assert(abs(mass-1)<2.e-10&&abs(bias)<1.e-7);
        assert(Lm<=prior+1.e-8L);
        out<<n<<','<<m<<','<<mass<<','<<bias<<','<<Q<<','<<H<<','<<Lm<<','<<prior<<','<<ver<<','<<margin<<'\n';
        if(m%500==0)cerr<<"through "<<m<<endl;
    }
    out.close();assert(out);
}
