// Independent uniform hit and nested nonhit samples conditional on counts.
// Retaining the previous permutation is valid since all new choices are
// uniform given any starting permutation. Use the smaller side of each cut.
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

namespace {
constexpr int d=7;
constexpr int cols=9;
constexpr int stride=d*cols;
using Engine=std::mt19937_64;
struct Population{
    int n;
    std::vector<int> perm;
    const double* items;
    double total[stride]{};
    Population(int n_, const double* items_):n(n_),perm(n_),items(items_){
        std::iota(perm.begin(),perm.end(),0);
        for(int i=0;i<n;i++)
            for(int t=0;t<stride;t++) total[t]+=items[stride*i+t];
    }
    void nested(int a,int b, double* lo,double* hi,Engine& eng){
        // |A|=a, |B|=b, A subset B. Draw the two smaller pieces of
        // A, B\A and B^c, and get the largest by subtraction.
        int x[3]={a,b-a,n-b};
        double s[3][stride]{};
        int big=int(std::max_element(x,x+3)-x);
        int first=0;
        for(int i=0;i<3;i++)if(i!=big){
            for(int j=0;j<x[i];j++){
                int pos=std::uniform_int_distribution<int>(first,n-1)(eng);
                std::swap(perm[pos],perm[first]);
                const double* r=items+perm[first]*stride;
                first++;
                for(int t=0;t<stride;t++)s[i][t]+=r[t];
            }
        }
        for(int t=0;t<stride;t++){
            s[big][t]=total[t]-s[(big+1)%3][t]-s[(big+2)%3][t];
            lo[t]=s[0][t];
            if(hi)hi[t]=s[0][t]+s[1][t];
        }
    }
};
}
extern "C" int draw_moments(int n,int m, const double* plus, const double* minus,
                            int size,const int32_t* counts,uint64_t seed,double* result){
    if(m<0||m>n||size<0)return -1;
    Engine eng(seed);
    Population hit(m,plus),non(n-m,minus);
    for(int i=0;i<size;i++){
        int j=counts[3*i],k0=counts[3*i+1],k=counts[3*i+2];
        if(j<0||j>m||k0<0||k0>k||k>n-m)return i+1;
        hit.nested(j,j,result,nullptr,eng);
        non.nested(k0,k,result+stride,result+2*stride,eng);
        result+=3*stride;
    }
    return 0;
}
