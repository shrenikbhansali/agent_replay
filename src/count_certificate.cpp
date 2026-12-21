// Integer certificate for absolute count error, note 116.
// Probability grid and large-count kernels adapted from balanced_certificate.cpp.
#include <cassert>
#include <algorithm>
#include <array>
#include <iostream>
#include <fstream>
#include <vector>
#include <gmpxx.h>
using namespace std;
#ifdef NDEBUG
#error "keep assertions"
#endif
using U=unsigned __int128;
using I=unsigned long;
using S=long;
using Z=mpz_class;
static_assert(sizeof(I)==8);
constexpr S n=50000,N=25000;
constexpr U B=U(1)<<70;
constexpr I F=I(1)<<57,D=I(1)<<35;
I divup(U q,U d) {
    assert(d>0);
    U z=q/d+(q%d!=0);
    assert(z<=U(16*N)*D);
    return I(z);
}
I up(const Z& x,const Z& d) {
    assert(x>=0 && d>0);
    Z y;
    mpz_cdiv_q(y.get_mpz_t(),x.get_mpz_t(),d.get_mpz_t());
    assert(mpz_fits_ulong_p(y.get_mpz_t()) && y<=16*N*D);
    return y.get_ui();
}
Z sq(const Z& x){return x*x;}
I isqrt(I x){
    I l=0,h=I(1)<<32;
    while(l+1<h){I b=(l+h)>>1;if(b*b<=x)l=b;else h=b;}
    assert(l*l<=x && x<U(l+1)*(l+1));
    return l;
}

// Mode and outward ratios. Every outward floor costs at most one new unit,
// so the omitted and rounded mass is bounded by the squared support size.
struct Hg {
    vector<pair<S,U>> entries;
    U upper;
    void make(S a,S m,S s){
        assert(0<=s && s<=a && 0<=m && m<=a && a<=n);
        S l=max(0L,m+s-a),r=min(m,s),mid=(m+1)*(s+1)/(a+2);
        assert(l<=mid && mid<=r);
        entries.clear();
        entries.emplace_back(mid,B);
        upper=B+(r>l?(r-l+1)*(r-l+1):0);
        U z=B;
        for(S i=mid;i<r;i++){
            S x=(m-i)*(s-i),y=(i+1)*(a-m-s+i+1);
            assert(0<x && x<=y);
            z=z*x/y;
            if(!z)break;
            entries.emplace_back(i+1,z);upper+=z;
        }
        z=B;
        for(S i=mid;i>l;i--){
            S x=i*(a-m-s+i),y=(m-i+1)*(s-i+1);
            assert(0<x && x<=y);
            z=z*x/y;
            if(!z)break;
            entries.emplace_back(i-1,z);upper+=z;
        }
        assert(upper<(U(1)<<87));
    }
    I lower(U x)const{assert(x<=B);return I(x*F/upper);}
};

struct Risk {I q,h;};
struct Mix {
    U q=0,h=0;
    I used=0;
    void add(I w,Risk v){
        assert(w<=F-used && max(v.q,v.h)<=I(12*N)*D);
        q+=U(w)*v.q;h+=U(w)*v.h;used+=w;
    }
    Risk finish()const{
        U tax=U(F-used)*9*N*D;
        return {divup(q+tax,F),divup(h+tax,F)};
    }
};

Risk large(S m,S L,S c,S J){
    S h=2*J,t=n-h;
    assert(0<h && h<=L && t>=17600 && c<=m && m>600);
    // At the cap the second screen is empty. The cost-adjusted
    // moment integrands are bounded by 2^128 before division.
    if(h==L) {
        S j=min(c,J),delta=abs(n*c-t*m);
        U d=U(t)*t*m*m;
        return {divup(U(D)*N*delta*delta,d),
                divup(U(D)*N*n*n*c*c*(m-j),d*j*(m-1))};
    }
    S e=m*L-(m-c)*h;
    S g=(m-c)*(L-m+c)*h*(L-h);
    assert(e>0 && g>=0);
    // E C=e/L, Var C=g/(L^2 (L-1)).
    Z den=Z(L)*L*(L-1);
    Z qq=sq(Z(n)*e-Z(m)*t*L)*(L-1)+Z(n)*n*g;
    Z ca=Z(e)*(m*L-e)*(L-1)-g;
    assert(ca>=0);
    // Bound E C(C-J)_+ with a moment bound and a support bound.
    Z surplus=0;
    if(m>J){
        S a=e-L*J;
        I rad=I(a*a)+I((g+L-2)/(L-1));
        S rr=S(isqrt(rad));
        if(I(rr*rr)<rad)++rr;
        assert(rr+a>=0);
        Z mom=Z(e)*(rr+a)*(L-1)+2*Z(g);
        Z sup=Z(2)*(m-J)*e*L*(L-1);
        surplus=min(mom,sup);
    }
    Z hh=Z(n)*n*(2*ca*J+surplus*m);
    Z den1=den*t*t*m*m;
    return {up(qq*N*D,den1),up(hh*N*D,den1*2*J*(m-1))};
}

S R=19400,L=n-R,cut=108,stop=600,offset=90,power=10;
S cap(S c){
    S v=10*c+offset+isqrt(power*power*c);
    return min(L/2,n*v/(10*R+2*v));
}
Risk innerRisk(S m,S c,S J,S z) {
    S C=m-z,h=2*J,s=n-h;
    bool full=(c>cut);
    if(C==0){assert(c==0);return {N*D,0};}
    S f=max(0L,(h-2*C)/(full?3:1));
    S j=min(J,C);
    assert(j>0 && s+2*j+(full?3:1)*f<=n);
    if(!f){
        // Here m=c+z<=stop+2J. The largest numerator below
        // fits in 128 bits for m<=14000 and C<=m.
        assert(m<=14000);
        S a=abs(n*C-s*m);
        U denom=U(s)*s*m*m;
        return {divup(U(N)*D*a*a,denom),
            m==1?0:divup(U(N)*D*n*n*C*C*(m-j),denom*(m-1)*j)};
    }
    S t=s+f;
    S e=C*h+z*f;
    S v=z*(h-z)*f*(h-f);
    // The count after measuring fresh grades has mean e/h,
    // variance v/(h*h*(h-1)), with old data present iff full.
    Z rq=sq(Z(n)*e-Z(t)*m*h)*(h-1)+Z(n)*n*v;
    Z d=Z(t)*t*h*h*(h-1)*m*m;
    I out=up(rq*D*N,d);
    if(m==1)return {out,0};
    Z rh;
    if(full) {
        rh=Z(n)*n*(Z(e)*(m*h-e)*(h-1)-v);
    } else {
        rh=Z(n)*n*(Z(e)*e*(h-1)+v)*z;
        d*=C;
    }
    return {out,up(rh*N*D,d*(m-1))};
}

Risk early(S m,S c,S J,Hg& law) {
    law.make(L,m-c,2*J);
    Mix v;
    for(auto [z,p]:law.entries) {
        I w=law.lower(p); if(!w)continue;
        v.add(w,innerRisk(m,c,J,z));
    }
    return v.finish();
}

int main(int argc,char**argv) {
    assert(argc==4 || argc==5);
    if(argc==5){
        assert(string(argv[4])=="5");
        R=17600;L=n-R;cut=480;stop=2000;offset=280;power=0;
    }
    S a=stol(argv[1]),b=stol(argv[2]);
    assert(1<=a && a<=b && b<=n);
    vector<S> J;
    for(S c=0;c<=R;c++)J.push_back(cap(c));
    assert(is_sorted(J.begin(),J.end()) && J.back()==L/2 && J.front()>0 && stop+2*J[stop]<=14000);
    Hg outer,inner;
    ofstream out(argv[3]);
    assert(out);
    out<<"m,Q,H,omitted\n";
    I miss=0;
    for(S m=a;m<=b;m++){
        outer.make(n,m,R);Mix v;
        for(auto [c,p]:outer.entries) {
            I w=outer.lower(p);if(!w)continue;
            v.add(w,c<=stop?early(m,c,J[c],inner):large(m,L,c,J[c]));
        }
        auto r=v.finish();
        // With a single error no nonconstant mark is possible.
        if (m==1)r.h=0;
        if (m==n)assert(r.q==0);
        out<<m<<","<<r.q<<","<<r.h<<","<<(F-v.used)<<"\n";
        miss=max(miss,F-v.used);
        if(m%2500==0) cout<<"checked "<<m<<" max omitted "<<miss<<endl;
    }
    assert(out.good());
    cout<<"finished "<<a<<" to "<<b<<" max omitted "<<miss<<endl;
}

