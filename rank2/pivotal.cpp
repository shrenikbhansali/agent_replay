// Fixed-size sampling with a random order and strictly prescribed first moments.
#include <algorithm>
#include <random>
#include <cmath>
#include <vector>
#include <cstdint>
extern "C" int pivotal(int n, int reps, int b, uint64_t seed, const double* p, uint8_t* out) {
    std::mt19937_64 rng(seed);
    std::vector<int> pool,ones;
    for(int i=0;i<n;++i){
        if(p[i]==1)ones.push_back(i);
        else if(p[i]>0)pool.push_back(i);
    }
    for(int r=0;r<reps;r++,out+=n){
        std::fill(out,out+n,0);
        for(int i:ones)out[i]=1;
        std::shuffle(pool.begin(),pool.end(),rng);
        int i=-1;
        long double x=0;
        for(int j:pool){
            long double y=p[j];
            if(i<0){ i=j;x=y;continue; }
            long double s=x+y;
            const long double u=std::generate_canonical<long double,64>(rng);
            if(s<=1){
                if(u*s>=x)i=j;
                x=s;
                if(s==1){ out[i]=1;i=-1;x=0; }
            }else{
                if(u*(2-s)<1-y){ out[i]=1;i=j; }
                else out[j]=1;
                x=s-1;
            }
        }
        if(i>=0){
            if(std::min(x,1-x)>1.e-8L)return 1;
            if(x>=.5L)out[i]=1;
        }
        if(std::count(out,out+n,1)!=b)return 2;
    }
    return 0;
}
