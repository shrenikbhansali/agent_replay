// Nonhit MSE enclosure for study 118. Pilot masses from pilot_second.cpp.
#include <cassert>
#include <algorithm>
#include <iostream>
#include <fstream>
#include <cstdint>
#include <cstdlib>
#include <gmpxx.h>
#include <vector>
#include <utility>
using namespace std;
#ifdef NDEBUG
#error "Do not disable checking"
#endif
using U=unsigned __int128;
using I=uint64_t;
using Z=mpz_class;
static_assert(sizeof(unsigned long)==8);
constexpr I F=I(1)<<60,D=I(1)<<31,N=25000;
constexpr U INIT=U(1)<<66;
constexpr int n=50000;


Z zz(U a){return (Z(I(a>>64))<<64)+I(a);}
Z square(const Z& a){return a*a;}
I from(const Z& q){assert(mpz_fits_ulong_p(q.get_mpz_t()));return q.get_ui();}
I up(const Z& top,const Z& bottom){
    assert(top>=0 && bottom>0);
    Z r;
    mpz_cdiv_q(r.get_mpz_t(),top.get_mpz_t(),bottom.get_mpz_t());
    return from(r);
}
I rootup(I x){
    if(!x)return 0;
    I v=1;
    while(U(v)*v<x)v*=2;
    I l=v/2;
    while(l+1<v){
        I k=(l+v)/2;
        if(U(k)*k>=x)v=k;
        else l=k;
    }
    assert(U(v)*v>=x && U(v-1)*(v-1)<x);
    return v;
}

struct Mass{
    vector<pair<int,U>> at;
    U total;
    // Relative hypergeometric weights normalized by an upper bound on
    // their exact sum. Deficit at distance j from the mode <= j even
    // beyond the first zero. Products fit in at most 127 bits.
    void make(int a,int m,int k){
        assert(0<=m && m<=a && k>=0 && k<=a && a<=n);
        int lo=max(0,m+k-a),hi=min(m,k),t=int((I(m+1)*(k+1))/(a+2));
        assert(lo<=t && t<=hi);
        at.clear();at.emplace_back(t,INIT);
        total=INIT+I(hi-lo)*(hi-lo+1);
        U z=INIT;
        for(int b=t;b<hi;++b){
            I u=I(k-b)*(m-b),v=I(b+1)*(a-k-m+b+1);
            assert(u<=v && u>0);
            z=(z*u)/v;
            if(z==0)break;
            at.emplace_back(b+1,z);total+=z;
        }
        z=INIT;
        for(int b=t;b>lo;--b){
            I u=I(b)*(a-k-m+b),v=I(m-b+1)*(k-b+1);
            assert(u<=v && u>0);
            z=(z*u)/v;
            if(z==0)break;
            at.emplace_back(b-1,z);total+=z;
        }
        assert(total<(U(1)<<87));
    }
    I low(U z)const{return I((z*F)/total);}
};
constexpr int start=256,endpilot=16384,cut=64;

int Lof(int p,int H) {
    int j=int(rootup(4*H));
    if(j*j>4*H)--j;
    assert(j*j<=4*H && (j+1)*(j+1)>4*H);
    int y=H+7+j;
    int L=min(33600,3*(n-p)/4);
    for(int step=1;8*step<L;step*=2)for(int i=8;i<=15;i++){
        if(I(step)*i*(p+2*y)>=2*I(n)*y)return min(L,step*i);
    }
    return L;
}
int Jof(int L,int c) {
    return min((L-1)/2,1+int(53*I(c)*n/(52*(n-L)+106*c)));
}

struct Condition{
    I mass=0;
    U first=0,second=0;
    int J=0,prev=0;
};

struct Band {
    int p,L,l,u,lo,hi;
    vector<Condition> by;
    Band(int size,int length,int a,int b,const vector<I>& good):
        p(size),L(length),l(a),u(b),lo(n),hi(-1),by(n-L+1){
        assert(n-L>endpilot && L>2 && 4*L<=3*(n-p));
        Mass hg;
        for(int c=l;c<=n-p-L+u;++c){
            int j=Jof(L,c),jp=c>0?Jof(L,c-1):j;
            assert(1<=jp && jp<=j && 2*j<L);
            // Optional speed cut. The final all-table calculation pays
            // for every history lost here or anywhere else in the code.
            const int cen=int(I(c)*p/(n-L));
            const int range=15*int(rootup(cen+1))+30;
            if(cen+range<l || cen>u+range)continue;
            hg.make(n-L,c,p);
            U A=0,B=0,E=0;
            for(auto [H,v]:hg.at)if(l<=H && H<=u && good[H]){
                U z=(U(hg.low(v))*good[H])/F;
                A+=z;B+=z*(c-H);E+=z*(c-H)*(c-H);
            }
            assert(A<=F && B<=A*I(n) && E<=B*I(n));
            if(A){
                by[c]={I(A), B, E, j, jp};
                lo=min(lo,c);hi=max(hi,c);
            }
        }
        cerr<<"band "<<p<<" L "<<L<<" H "<<l<<".."<<u<<" c "<<lo<<".."<<hi<<endl;
    }
};

vector<Band> setup() {
    vector<Band> all;
    Mass hg;
    for(int p=start;p<=endpilot;p*=4){
        vector<I> good(p+1);
        for(int H=0;H<=p;H++){
            if(p<endpilot && H<cut)continue;
            if(p==start || H<cut){good[H]=F;continue;}
            if(H-p+p/4>=cut)continue;
            hg.make(p,H,p/4);
            for(auto [r,v]:hg.at)if(r<cut)good[H]+=hg.low(v);
            assert(good[H]<=F);
        }
        for(int a=0;a<=p;){
            int L=Lof(p,a),b=a;
            while(b<p && Lof(p,b+1)==L)++b;
            while(a<=b&&!good[a])++a;
            int k=b;while(k>=a && !good[k])--k;
            if(a<=k)all.emplace_back(p,L,a,k,good);
            a=b+1;
        }
    }
    return all;
}


I price(int m,int c,const Band& band,const Condition& a) {
    int L=band.L,p=band.p,R=n-p,r=R-L,h=2*a.J,hm=2*a.prev,s=L-h,
        k=R-h,km=R-hm,d=L-m+c,l=n-m;
    assert(hm<=h && s>=1 && k>=1 && l>=2 && m>=1 && d>=0 && d<=L);
    if(!d)return 0;
    Z A=a.mass,B=zz(a.first),E=zz(a.second);
    Z C12=((p-c)*A+B)*k*k+(r*A-B)*R*R;
    Z C3=Z(R)*R*(A*s*km*s*km+2*B*s*km*(h-hm)+E*(h-hm)*(h-hm));
    assert(C12>=0 && C3>=0);
    Z top=(C12*(L-1)*s*km*km+C3*(d-1))*d*h*N*D;
    Z bottom=A*k*k*(L-1)*s*km*km*L*(l-1)*m*l;
    return up(top,bottom);
}
int main(int argc,char**argv){
    assert(argc==4);
    int first=atoi(argv[1]),last=atoi(argv[2]);
    assert(1<=first && first<=last && last<=n-2);
    ofstream out(argv[3]);assert(out);
    auto all=setup();
    out<<"m,upper,fee,D,omitted,F\n";
    Mass hg;
    for(int m=first;m<=last;++m){
        I retained=0;U H=0;
        for(const auto& band:all){
            if(m<band.lo || m>band.hi+band.L)continue;
            int L=band.L;
            int cen=int((I(n-L)*m)/n);
            int w=15*int(rootup(min(m,n-m)+1))+10;
            if(cen+w<band.lo || cen-w>band.hi)continue;
            hg.make(n,m,n-L);
            for(auto [c,f]:hg.at){
                const auto& a=band.by[c];
                if(!a.mass)continue;
                I mass=I(U(a.mass)*hg.low(f)/F);
                if(!mass)continue;
                assert(mass<=F && retained<=F-mass);
                retained+=mass;
                H+=U(price(m,c,band,a))*mass;  // sum mass <= F and price fits uint64
            }
        }
        assert(retained>0);
        I v=I(H/F)+(H%F!=0);
        I toll=up(Z(F-retained)*D*N*n*n,Z(F)*m*(n-m));
        assert(toll<I(-1)-v);
        out<<m<<','<<v+toll<<','<<toll<<','<<D<<','<<F-retained<<','<<F<<'\n';
        if(m%2000==0)cerr<<"complete "<<m<<endl;
    }
    out.close();assert(out);
}

