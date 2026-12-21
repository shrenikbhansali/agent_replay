// Independent integer check of the stopped pilot in notes 105 and 106.
// Inputs: first and last m and an output filename.
// Requires C++17, GCC/Clang __int128 and GMP (C++ interface).
// No census or result file is an input. All final rounding is one-sided.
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

// Conditional Q from the exact variance decomposition in insert_second.
// For P use the squared correction divided by C, plus the cost of any
// shortage. Integrate the latter directly when the number of hits is small.
pair<I,I> kernel(int m,int c,int L,int R,const Condition& a){
    const int j=a.J,h=2*j,hm=2*a.prev,k=R-h,k0=R-hm,r=R-L,z=m-c,s=L-h;
    assert(0<=z && z<=L && s>0);
    Z A=a.mass, B=zz(a.first);
    Z V=A*zz(a.second)-B*B;
    assert(V>=0);
    Z g1=Z(L-z)*hm*k, g0=Z(z)*h*k0;
    Z M=B*g1-(A*r-B)*g0;
    Z T=Z(L)*k*k0*A;
    Z Vmean=square(M)+V*square(g1+g0);
    Z Vlate=Z(z)*(L-z)*h*square(Z(R))*(square(A*s*k0+B*(h-hm))+V*square(Z(h-hm)));
    Z factor=Z(L-1)*s;
    Z denominator=Z(m)*m;
    I Q=up((Vmean*factor+Vlate)*(N*D),factor*square(T)*denominator);
    I P=up(Z(h)*(M*L+R*z*T)*(N*D),Z(L)*k*T*denominator);
    if(j<m){
        I mean=I(c)*L+I(s)*z;
        int64_t gap=int64_t(mean)-int64_t(j)*L;
        I variance=(I(s)*h*z*(L-z)+L-2)/(L-1);
        U rad=U(gap<0?-gap:gap)*I(gap<0?-gap:gap)+variance;
        assert(rad<(U(1)<<64));
        int64_t hinge=c>=j?2*gap:gap+int64_t(rootup(I(rad)));
        assert(hinge>=0);
        I e=min(I(hinge),2*I(L)*(m-j));
        U loss=min(U(e)*m*L,U(e)*mean+2*variance);
        I add=up(zz(loss)*R*R*(N*D),Z(2)*k*k*j*L*L*denominator);
        if(m<=1100 && j>c && add){
            Mass late;
            late.make(L,z,s);
            I kept=0;U tot=0;
            for(auto [b,t]:late.at){
                I v=late.low(t);kept+=v;
                if(c+b>j)tot+=U(v)*(c+b)*(c+b-j);
            }
            assert(kept<=F);
            tot+=U(F-kept)*m*(m-j);
            add=min(add,up(zz(tot)*R*R*(N*D),Z(F)*k*k*j*denominator));
        }
        assert(add<(I(1)<<54) && P<(I(1)<<54));
        P+=add;
    }
    assert(P<(I(1)<<55) && Q<(I(1)<<55));
    return {P,Q};
}
I roundup(U a,I d){assert(d>0 && a<(U(1)<<119));return I((a+d-1)/d);}
pair<int,I> maximum(I P,I Q,int m){
    if(m==1 || P<=Q)return {m,Q};
    int t=int(min(U(m),(U(m)*P-Q+(P-Q))/(2*(P-Q))));
    assert(0<=t && t<=m);
    U score=U(t)*(m-t)*P;
    if(t>1)score+=U(t)*(t-1)*Q;
    return {t,roundup(score,I(m)*(m-1))};
}
int main(int argc,char**argv){
    assert(argc==4);
    int first=atoi(argv[1]),last=atoi(argv[2]);
    assert(1<=first && first<=last && last<=n);
    ofstream out(argv[3]);assert(out);
    auto all=setup();
    out<<"m,t,P,Q,omitted,fee,upper,denominator,probability_scale,Q_low\n";
    Mass hg;
    for(int m=first;m<=last;++m){
        I retained=0;U P=0,Q=0,down=0;
        for(const auto& band:all){
            if(m<band.lo || m>band.hi+band.L)continue;
            // Optional speed cut. Bound on the lost mass is still exact.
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
                auto [u,v]=kernel(m,c,L,n-band.p,a);
                assert(mass<=F && retained<=F-mass);
                retained+=mass;P+=U(u)*mass;Q+=U(v)*mass;
                if(v>0)down+=U(v-1)*mass;
            }
        }
        I b=roundup(P,F),d=roundup(Q,F);
        I fee=roundup(U(F-retained)*N*16*D,F);
        auto [t,risk]=maximum(b,d,m);
        assert(retained && I(down/F)<=d);
        out<<m<<','<<t<<','<<b<<','<<d<<','<<F-retained<<','<<fee<<','<<risk+fee<<','<<D<<','<<F<<','<<I(down/F)<<'\n';
        if(m%1000==0)cerr<<"through "<<m<<" fee "<<fee<<endl;
    }
    out.close();assert(out);
}
