// Integer all-query bound for study 114. Only 50,000 and old profile price two.
// Compile g++ -O3 -std=c++17 -Wall -Wextra src/balanced_certificate.cpp -lgmpxx -lgmp
// Arguments: component 0..3 and output CSV. All formulas with B=2^70, F=2^57, D=2^35.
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
constexpr S lengths[]={11200,14800,17800,18200}, zeroes[]={3,4,5,5}, delta[]={35,45,40,50};

I divup(U q,U d) {
    assert(d>0);
    U z=q/d+(q%d!=0);
    assert(z<=U(8*N)*D);
    return I(z);
}
I up(const Z& x,const Z& d) {
    assert(x>=0 && d>0);
    Z y;
    mpz_cdiv_q(y.get_mpz_t(),x.get_mpz_t(),d.get_mpz_t());
    assert(mpz_fits_ulong_p(y.get_mpz_t()) && y<=8*N*D);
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
// so the sum of omitted and rounded mode-scale weights is at most (a+1)^2.
struct Hg {
    vector<pair<S,U>> entries;
    U upper;
    void make(S a,S m,S s){
        assert(0<=s && s<=a && 0<=m && m<=a && a<=n);
        S l=max(0L,m+s-a),r=min(m,s),mid=(m+1)*(s+1)/(a+2);
        assert(l<=mid && mid<=r);
        entries.clear();
        entries.emplace_back(mid,B);
        upper=B+(a+1)*(a+1);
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
        assert(w<=F-used && max(v.q,v.h)<=I(5*N)*D);
        q+=U(w)*v.q;h+=U(w)*v.h;used+=w;
    }
    Risk finish()const{
        U tax=U(F-used)*4*N*D;
        return {divup(q+tax,F),divup(h+tax,F)};
    }
};

// The unexpanded estimate is the sum of verified values. The first
// two falling-factorial moments of d=m-j suffice inside a fresh batch.
Risk small(S m,S L,S c,S J,Hg& inner){
    S h=2*J;
    inner.make(L,m-c,h);
    Mix v;
    for(auto [z,b]:inner.entries){
        I w=inner.lower(b);
        if(!w)continue;
        S C=m-z;
        S den=1,E1=0,E2=0;
        if(C>J){E1=m-J;E2=E1*E1;}
        else {
            S rem=h-(h-2*C)/3;
            den=h*(h-1);
            E1=z*rem*(h-1);
            E2=E1+z*(z-1)*rem*(rem-1);
        }
        assert(0<=E1 && E1<=E2 && E2<=m*E1);
        U deno=U(den)*m*m;
        Risk point{divup(U(D)*N*E2,deno),m==1?0:divup(U(D)*N*(m*E1-E2),deno*(m-1))};
        v.add(w,point);
    }
    return v.finish();
}

Risk large(S m,S L,S c,S J){
    S h=2*J,t=n-h;
    assert(0<h && h<=L && t>=31800 && c<=m && m>32);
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

int main(int argc,char**argv){
    assert(argc==3);
    int i=stoi(argv[1]);assert(i>=0 && i<4);
    S L=lengths[i],R=n-L;
    vector<S> plan(R+1);
    plan[0]=zeroes[i];
    for(S c=1;c<=R;c++) {
        plan[c]=min(L/2,(10*n*c/(R+2*c)+S(isqrt(225*c))+delta[i])/10);
        assert(1<=plan[c] && plan[c]>=plan[c-1] && 2*plan[c]<=L);
    }
    Hg outer,inner;
    ofstream out(argv[2]);
    assert(out);
    out<<"component,m,Q,H,omitted\n";
    I maxmiss=0;
    for(S m=1;m<=n;m++){
        outer.make(n,m,R);
        Mix v;
        for(auto [c,w]:outer.entries){
            I z=outer.lower(w);if(!z)continue;
            Risk r=c<=32?small(m,L,c,plan[c],inner):large(m,L,c,plan[c]);
            v.add(z,r);
        }
        Risk r=v.finish();
        // The final all-hit count is always n, and singleton contrasts vanish.
        if(m==n){assert(plan[R]==L/2);r.q=0;}
        if(m==1)r.h=0;
        out<<i<<','<<m<<','<<r.q<<','<<r.h<<','<<F-v.used<<'\n';
        maxmiss=max(maxmiss,F-v.used);
        if(m%5000==0)cout<<i<<' '<<m<<" done, max omitted "<<maxmiss<<endl;
    }
    out.flush();assert(out);
}

