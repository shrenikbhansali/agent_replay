// Directed integer tails for note 98.  No census data, RNG, or numerical library.
// Sizes are bounded by 50,000. All recurrence factors are nonnegative and
// no larger than one moving away from a mode. Every intermediate product
// fits: mode*50001*2^46 < 2^124, mode*50001^2 < 2^94.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <utility>
#include <vector>

#ifdef NDEBUG
#error "Compile with assertions"
#endif

namespace {
using I=std::uint64_t;
using U=unsigned __int128;
constexpr I F=I(1)<<46;
constexpr I START=I(1)<<62;
struct Masses{int index; I weight;};

template<typename Visitor>
U sum_lower(int n,int m,int draw,Visitor apply){
    assert(0<=draw&&draw<=n&&n<=50000&&0<=m&&m<=n);
    int lo=std::max(0,m+draw-n),hi=std::min(m,draw);
    int mode=I(m+1)*I(draw+1)/(n+2);
    assert(lo<=mode&&mode<=hi);
    I p=START;
    U mass=p;
    apply(mode,p);
    for(int k=mode;k<hi;++k){
        I a=I(m-k)*(draw-k);
        I b=I(k+1)*(n-m-draw+k+1);
        assert(b>=a&&a>0);
        p=I(U(p)*a/b);
        if(!p)break;
        mass+=p;
        apply(k+1,p);
    }
    p=START;
    for(int k=mode;k>lo;--k){
        I a=I(k)*(n-m-draw+k);
        I b=I(m-k+1)*(draw-k+1);
        assert(b>=a&&a>0);
        p=I(U(p)*a/b);
        if(!p)break;
        mass+=p;
        apply(k-1,p);
    }
    // Mode scaled exactly. Each floor loses <1 on the next step; errors
    // contract thereafter. All omitted points after a zero also lose at
    // most the number of steps in absolute unnormalized mass.
    return mass+I(hi-lo+1)*(hi-lo+1);
}

// Lower bounds times F on P(count < left), P(count > right).
std::pair<I,I> strict_lower(int n,int m,int draw,int left,int right){
    assert(0<=draw&&draw<=n&&n<=50000&&0<=m&&m<=n);
    int lo=std::max(0,m+draw-n),hi=std::min(m,draw);
    if((left<=lo||left>hi)&&(right<lo||right>=hi))
        return {left>hi?F:0,right<lo?F:0};
    U a=0,b=0;
    U sum=sum_lower(n,m,draw,[&](int k,I z){
        if(k<left)a+=z;
        if(k>right)b+=z;
    });
    assert(a<=sum&&b<=sum);
    return {I((a*F)/sum),I((b*F)/sum)};
}
}

extern "C" I tail_bound(int n,int m,int s,int k,int upper){
    assert(upper==0||upper==1);
    auto p=strict_lower(n,m,s,k,k);
    return F-(upper?p.first:p.second);
}

// R = n-pilot. M = all hits after pilot. k first post-pilot block = R-L.
// Arrays are indexed by the realized hit count b in that block. A smaller
// second screen is valid: it must be fixed given b. Score below q_obs iff
// a<left[b], above iff a>right[b]. Returns upper bounds on inclusive tails.
extern "C" void score_bounds(int R,int M,int L,const int *screen,const int *left,
                             const int *right,I *result){
    assert(0<=M&&M<=R&&0<L&&L<=R&&R<=50000);
    U a=0,b=0;
    U sum=sum_lower(R,M,R-L,[&](int hits,I p){
        int j=screen[hits];
        assert(j>=1&&j<=L);
        auto q=strict_lower(L,M-hits,j,left[hits],right[hits]);
        a+=U(p)*q.first;
        b+=U(p)*q.second;
    });
    assert(a<=sum*F&&b<=sum*F);
    result[0]=F-I(a/sum);
    result[1]=F-I(b/sum);
}
