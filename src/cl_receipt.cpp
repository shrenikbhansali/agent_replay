// One realized service transcript determines the other rankings' counterfactual losses.
#include <array>
#include <cmath>
#include <cassert>
namespace {
using Masks=std::array<int,9>;
std::pair<int,int> serve(int width,const int *requests,const int *actions,const double *scores,int answer) {
    int live=(1<<width)-1,err=0;
    while (true) {
        bool more=(live&(live-1));
        if (!more) break;
        int q=*requests++;
        if (q<0) return {-1,-1};
        int k=__builtin_ctz(live);
        for (int opt=live&(live-1);opt;opt&=(opt-1)){
            int j=__builtin_ctz(opt);
            if (scores[j]>scores[k])k=j;
        }
        int eq=actions[q*9+k];
        // Only the environment compares an option to the outcome.
        bool accepted=(eq&(1<<answer));
        if(accepted)live&=eq;
        else {live&=~eq;err++;}
        assert(live);
    }
    return {err,__builtin_ctz(live)};
}
}
extern "C" int retrospective(int n,int ne,int width,const int *requests,const int *actions,
        const int *actual,const double *scores,const int *chosen,int *out,int *decoded) {
    for(int i=0;i<n;++i) {
        const auto *s=scores+i*ne*width;
        const auto *r=requests+17*i;
        auto factual=serve(width,r,actions,s+chosen[i]*width,actual[i]);
        int id=decoded[i]=factual.second;
        if (id<0 || id!=actual[i])return 1;
        for (int j=0;j<ne;++j){
            auto cf=serve(width,r,actions,s+j*width,id);
            if(cf.second!=id || (chosen[i]==j && cf.first!=factual.first))return 2;
            out[i*ne+j]=cf.first;
        }
    }
    return 0;
}

