// Independent integer check of the new four-batch schedules.
// Inputs: the design number 88 or 91 and an output filename.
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
constexpr I F=I(1)<<53,D=I(1)<<28,N=25000;
constexpr U INIT=U(1)<<70;
constexpr int n=50000;
int rule,p,R;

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
    // beyond the first zero. Products fit in at most 124 bits.
    void make(int a,int m,int k){
        assert(0<=m && m<=a && k>=0 && k<=a && a<=n);
        int lo=max(0,m+k-a),hi=min(m,k),t=int((I(m+1)*(k+1))/(a+2));
        assert(lo<=t && t<=hi);
        at.clear();at.emplace_back(t,INIT);
        total=INIT+I(a)*(a+1);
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
int Lof(int H){
    if(rule==88){
        if(H>250)return n-p;
        // Exact powers of two via the tabulated breakpoints, checked
        // below against the power inequality for each H.
        int L=256;
        for(int limit:{0,2,6,17,43,110,250}){if(H<=limit)return L;L*=2;}
        abort();
    }
    int L=256;
    while(I(L)*(p+2*(H+8))<2*I(n)*(H+8))L*=2;
    return min(35000,L);
}
int Jof(int L,int c){
    if(rule==91)return min((L-1)/2,1+int((I(n)*c)/(n-L+2*c)));
    if(L==n-p){
        int b=min(p,2*c);
        return int((N*b+p+b-1)/(p+b));
    }
    Z top=Z(N)*L*L*c;
    Z extra=sqrt(top);
    return min(L/4,c+1+(c*L)/(n-L)+int(from(extra)/(8*n)));
}
struct Condition{
    I mass=0;
    U first=0,second=0;
    int J=0,prev=0;
};
struct Band{
    int L,l,u;
    vector<Condition> by;
    Band(int length,int low,int high):L(length),l(low),u(high),by(n-L+1){
        Mass hg;
        for(int c=l;c<=n-L-p+u;++c){
            int j=Jof(L,c),jp=c>l && L<R?Jof(L,c-1):j;
            assert(j>=jp && jp>=1 && 2*j<L && 4*(R-2*j)>=R);
            hg.make(n-L,c,p);
            U A=0,B=0,E=0;
            for(auto [H,v]:hg.at)if(l<=H && H<=u){
                U z=hg.low(v);
                A+=z;B+=z*(c-H);E+=z*(c-H)*(c-H);
            }
            assert(A<=F && B<=A*I(n) && E<=B*I(n));
            by[c]={I(A), B, E, j, jp};
        }
    }
};

// Reparameterize by z, the number of remaining hits in L, and b, the
// number of hits observed in r=R-L. Subtracting m before squaring gives
// E[q-m | b,z] = b (L-z) hm/(L k0) - (r-b) z h/(L k).
// The other component is the exact variance of the late SRS times its
// squared coefficient. Integrate these terms using Var(b | band,c).
pair<I,I> kernel(int m,int c,int L,const Condition& a){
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
    I P=up(Z(h)*(T*m+M)*(N*D),Z(k)*T*denominator);
    if(j<m){
        // Upper bound on E[C(C-j)_+] by the minimum of two bounds.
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
        assert(add<(I(1)<<53) && P<(I(1)<<53));
        P+=add;
    }
    assert(P<(I(1)<<54) && Q<(I(1)<<54));
    return {P,Q};
}
I roundup(U a,I d){assert(d>0 && a<(U(1)<<118));return I((a+d-1)/d);}
pair<int,I> maximum(I P,I Q,int m){
    if(m==1 || P<=Q)return {m,Q};
    int t=int(min(U(m),(U(m)*P-Q+(P-Q))/(2*(P-Q))));
    assert(0<=t && t<=m);
    U score=U(t)*(m-t)*P;
    if(t>1)score+=U(t)*(t-1)*Q;
    return {t,roundup(score,I(m)*(m-1))};
}
int main(int argc,char**argv){
   if(argc!=3)return 1;
   rule=atoi(argv[1]);assert(rule==91 || rule==88);
   p=rule==91?n/16:n/8;R=n-p;
   ofstream out(argv[2]);
   assert(out);
   out<<"m,t,P,Q,omitted,fee,upper,denominator,probability_scale\n";
   vector<Band> all;
   for(int a=0;a<=p;){
       int b=a,L=Lof(a);
       while(b<p && Lof(b+1)==L)++b;
       if(rule==88 && b<=250){
           for(int H=a;H<=b;++H){
               Z X=Z(2*H+1),Y=Z(2*n);
               Z d=square(square(Y))*X*X*X;
               Z v=square(square(Z(L)))*p*p*p;
               assert(d<=v && d*16>v);
           }
       }
       all.emplace_back(L,a,b);
       cerr<<"L "<<L<<" H "<<a<<".."<<b<<endl;
       a=b+1;
   }
   Mass hg;
   I most=0;int winner=0,target=0;
   for(int m=1;m<=n;++m){
       I retained=0;U P=0,Q=0;
       for(const auto& band:all){
           if(m<band.l || m>n-p+band.u)continue;
           hg.make(n,m,n-band.L);
           for(auto [c,f]:hg.at){
               const auto& a=band.by[c];
               if(!a.mass)continue;
               I mass=I(U(a.mass)*hg.low(f)/F);
               if(!mass)continue;
               auto [u,v]=kernel(m,c,band.L,a);
               assert(mass<=F && retained<=F-mass);
               retained+=mass;P+=U(u)*mass;Q+=U(v)*mass;
           }
       }
       I b=roundup(P,F),d=roundup(Q,F);
       I fee=roundup(U(F-retained)*N*16*D,F);
       auto [t,risk]=maximum(b,d,m);
       if(risk+fee>most){most=risk+fee;winner=m;target=t;}
       out<<m<<','<<t<<','<<b<<','<<d<<','<<F-retained<<','<<fee<<','<<risk+fee<<','<<D<<','<<F<<'\n';
       if(m%2500==0)cerr<<m<<" peak "<<most<<"/"<<D<<" at "<<winner<<","<<target<<endl;
   }
   out.close();assert(out);
}
