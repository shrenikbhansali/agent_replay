// Finite four-batch upper certificate, n=50,000 and W=2 (note 88).
// Standard C++17 plus GCC/Clang unsigned __int128 with checked products.
// All comparisons determining a proof or schedule use integers only.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <vector>
#include <string>
#include <cmath>
#ifdef NDEBUG
#error "Keep all certificate checks enabled"
#endif
using U = unsigned __int128;
using R = uint64_t;
constexpr int n=50000, W=2, N=n/W, p=6250;
constexpr U norm=U{1}<<68;
constexpr R prob=R{1}<<48, step=R{1}<<24;
constexpr R scale=step*N;
static_assert(n<=50000 && p*8==n && n==W*N);
U mul(U a,U b) {
    U c;
    if (__builtin_mul_overflow(a,b,&c)) std::abort();
    return c;
}
template<class... T> U prod(U a,U b,T... rest){
    if constexpr(sizeof...(T)==0) return mul(a,b);
    else return prod(mul(a,b),rest...);
}
U add(U a,U b){
    U c;
    if (__builtin_add_overflow(a,b,&c)) std::abort();
    return c;
}
R small(U x){assert(x<=std::numeric_limits<R>::max());return R(x);}
R up(U a,U b){assert(b>0);return small(add(a,b-1)/b);}
R floorroot(R x) {
    // Floating point seeds a search, with exact postconditions.
    R z=R(std::sqrt((long double)x));
    while (U(z)*z>x) --z;
    while (U(z+1)*(z+1)<=x) ++z;
    assert(U(z)*z<=x && x<U(z+1)*(z+1));
    return z;
}
R ceilroot(R x){R z=floorroot(x);return z+(U(z)*z<x);}

// Lower subdistribution including all support points with nonzero score.
// An omitted tail has pointwise deficit <= n in the original scale.
// A histogram entry is never larger than 2^68, the sum < 2^84.
// Products in the recurrence < 2^100 and normalized numerators <= 2^116.
struct Histogram {
    struct Point {int index; U mass;};
    std::vector<Point> points;
    U sum;
    void reset(int a,int m,int s){
        assert(0<=s && s<=a && 0<=m && m<=a && a<=n);
        int lo=std::max(0,m+s-a),hi=std::min(m,s);
        int k=int(R(m+1)*(s+1)/(a+2));
        assert(k>=lo && k<=hi);
        sum=norm;
        points.clear();
        points.push_back({k,norm});
        U q=norm;
        for (int i=k;i>lo;--i){
            R top=R(i)*(a-m-s+i), bot=R(m-i+1)*(s-i+1);
            assert(top<=bot && top);
            q=(q*top)/bot;
            if(!q) break;
            points.push_back({i-1,q});sum+=q;
        }
        q=norm;
        for (int i=k;i<hi;++i){
            R top=R(m-i)*(s-i),bot=R(i+1)*(a-m-s+i+1);
            assert(top<=bot && top);
            q=(q*top)/bot;
            if(!q)break;
            points.push_back({i+1,q});sum+=q;
        }
        sum+=R(a)*(a+1);
    }
    R mass(U q) const {return R((q*prob)/sum);}
};

int remaining(int H){
    assert(0<=H && H<=p);
    if(H>250)return n-p;
    int L=1;
    U top=prod(2*n,2*n,2*n,2*n,2*H+1,2*H+1,2*H+1);
    while(prod(L,L,L,L,p,p,p)<top)L*=2;
    assert(2*W<=L && L<n-p);
    return L;
}

int cap(int l,int c){
    int j;
    if(l==n-p){
        int b=std::min(p,W*c);
        j=int(up(R(N)*b,p+b));
    } else {
        R fraction=R(c)*l/(n-l);
        R extra=floorroot(small(prod(N,l,l,c)/prod(64,n,n)));
        j=int(std::min<R>(l/(2*W),c+1+fraction+extra));
    }
    assert(j>=1 && W*j<l && 3*(l-W*j)>=l);
    return j;
}

struct Kernel{R P,Q;};
Kernel bound(int m,int l,int c,int j) {
    int z=m-c,s=l-W*j,h=W*j;
    assert(0<=c && c<=n-l && 0<=z && z<=l && j>0 && s>0 && m<=n);
    // Coefficients are in units of 1/step times N/m^2.
    U P=up(prod(scale,h,z),prod(s,m,m));
    U Q=up(prod(scale,h,z,l-z),prod(s,m,m,l-1));
    if(j<m){
        int64_t delta=int64_t(c-j)*l+int64_t(s)*z;
        R d=R(std::abs(delta));
        R v=small(prod(z,s,h));
        R root=ceilroot(small(add(mul(d,d),4*v)));
        assert(root>=d && root<=(R{1}<<34));
        R e=std::min<R>(2*R(l)*(m-j),R(int64_t(root)+delta));
        U b=std::min(add(prod(e,s,z),2*v),prod(e,z,l));
        P=add(P,up(prod(scale,c,e),prod(2,l,j,m,m)));
        P=add(P,up(prod(scale,b),prod(2,s,s,j,m,m)));
        Q=add(Q,up(prod(scale,h,h,b),prod(2,l,l,s,s,j,m,m)));
    }
    return {small(P),small(Q)};
}

struct Band{
    int L,a,b;
    std::vector<R> weight;
    std::vector<int> J;
    explicit Band(int l,int first,int last):L(l),a(first),b(last),weight(n-l+1),J(n-l+1){
        Histogram h;
        assert(remaining(a)==L && remaining(b)==L);
        for (int c=a;c<=n-L && c<=b+n-L-p;++c){
            if(L==n-p){weight[c]=prob;}
            else{
                h.reset(n-L,c,p);
                for(auto x:h.points)
                    if(x.index>=a && x.index<=b) weight[c]+=h.mass(x.mass);
            }
            assert(weight[c]<=prob);
            if(weight[c])J[c]=cap(L,c);
        }
    }
};

std::pair<int,R> maximize(int m,R P,R Q) {
    if (m==1 || P<=Q) return {m,Q};
    U a=mul(m,P)-Q;
    U b=P-Q;
    U z=(a+b)/(2*b);
    int t=int(std::min<U>(z,m));
    assert(0<=t && t<=m);
    U score=add(prod(P,t,m-t),t>0?prod(Q,t,t-1):0);
    return {t,up(score,R(m)*(m-1))};
}

int main(int argc,char**argv) {
    if(argc!=2) return 1;
    std::string dir=argv[1];
    std::ofstream out(dir+"/certificate.csv");
    std::ofstream list(dir+"/bands.csv");
    assert(out && list);
    out<<"m,t,P,Q,omitted,penalty,upper,denominator,probability_scale\n";
    list<<"first,last,L\n";
    std::vector<Band> bands;
    for(int a=0;a<=p;){
        int b=a,l=remaining(a);
        while(b<p && remaining(b+1)==l) ++b;
        bands.emplace_back(l,a,b);
        std::cout<<"band "<<a<<".."<<b<<" L="<<l<<std::endl;
        list<<a<<','<<b<<','<<l<<'\n';
        a=b+1;
    }
    Histogram h;
    R worst=0,missing=0;
    int arg=0,target=0;
    for (int m=1;m<=n;++m){
        U SP=0,SQ=0;
        R total=0;
        for(const auto& d:bands){
            if(d.a>m || d.b<m+p-n)continue;
            h.reset(n,m,n-d.L);
            for(auto x:h.points){
                int c=x.index;
                if(d.weight[c]==0)continue;
                R w=R(U(h.mass(x.mass))*d.weight[c]/prob);
                if(!w)continue;
                assert(w<=prob && total<=prob-w);
                total+=w;
                Kernel v=bound(m,d.L,c,d.J[c]);
                SP=add(SP,mul(w,v.P));
                SQ=add(SQ,mul(w,v.Q));
            }
        }
        R gap=prob-total;
        R penalty=up(prod(9,scale,gap),prob);
        R P=up(SP,prob),Q=up(SQ,prob);
        auto [t,peak]=maximize(m,P,Q);
        R upper=small(add(peak,penalty));
        out<<m<<','<<t<<','<<P<<','<<Q<<','<<gap<<','<<penalty<<','<<upper<<','<<step<<','<<prob<<'\n';
        if(upper>worst){worst=upper;arg=m;target=t;}
        missing=std::max(missing,gap);
        if(m%5000==0)std::cout<<"computed "<<m<<" max "<<worst<<"/"<<step<<" at "<<arg<<","<<target<<std::endl;
    }
    out.close();list.close();
    assert(out && list);
    std::cout<<"certificate "<<worst<<'/'<<step<<" at "<<arg<<","<<target
             <<" max omission "<<missing<<'/'<<prob<<" under 2 "<<(worst<=2*step)<<std::endl;
}
