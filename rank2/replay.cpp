// Bounded-cost selection on a finite benchmark. No answers or text enter this library.
// Duplicates retain their multiplicity as a draw but share a single scalar measurement.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

using namespace std;
namespace {
constexpr int MAXT=64, MAXJ=64;
enum Method {PAIR, MATCH, CROSS, FEW, SMALL, DIRECT, EARLY, BLOCKS, LONGER, ALL,
             MIXPAIR, BLEND, CORRECT, HALVE, HALVEPAIR, HALVEEARLY, COUNT};
constexpr int MEASURED=ALL+1;
using Ids=array<int,MAXT>;
using Field=array<int,MAXJ>;
struct Random{
    mt19937_64 r;
    explicit Random(uint64_t seed):r(seed){}
    int gen(int m){
        assert(m>0);
        uint64_t a=uint64_t(m), x, stop=(-a)%a;
        do x=r();while(x<stop);
        return int(x%a);
    }
    template<typename T>
    void shuffle(T &v, int n){
        for(int i=1;i<n;i++)swap(v[i],v[gen(i+1)]);
    }
};

int rounded(int n, int w){
    int k=min(n,3), b=n/k, cut=(k-n%k)*b;
    if(w<=cut)return b*((w+b-1)/b);
    return cut+(b+1)*((w-cut+b)/(b+1));
}
struct Record {
    double *val; int32_t *cost; int j;
    void set(int m,int a,double y,int c){
        assert(y>=-1e-9 && y<1.0000001 && c>=2 && c<=MAXT);
        val[m*j+a]=y;
        cost[m*j+a]=c;
    }
};
struct Row {
    const uint8_t *y; const double *s; const int32_t *same; int t,j,k;
    int unique(const Ids &perm,int n,Ids &u) const {
        uint64_t used=0; int count=0;
        for(int i=0;i<n;i++){
            int id=same[perm[i]];
            if(!(used>>id&1)){
                u[count++]=id;
                used|=uint64_t(1)<<id;
            }
        }
        return count;
    }
    double score(int slot,int a) const {return s[slot*j+a];}
    double win(int x,int z,int a) const{
        double d=score(x,a)-score(z,a); return 0.5+0.5*((d>0)-(d<0));
    }
    // The first members of each grade in a uniform permutation are independent
    // uniform within-grade orders. The same permutation defines the deployment slate.
    void pairs(const Ids &p,Record rec) const {
        int count[2]={0,0}; Ids side[2],tmp,u;
        for(int i=0;i<t;i++){
            int g=y[p[i]];side[g][count[g]++]=p[i];
        }
        int m=min(5,min(count[1],count[0]));
        if(!m)return;
        for(int i=0;i<m;i++)for(int g=0;g<2;g++)tmp[2*i+g]=side[g][i];
        int c=unique(tmp,2*m,u);
        // One pass against up to two failures, applicable to RB2 as well.
        int f=min(2,count[0]);
        tmp[0]=side[1][0];for(int i=0;i<f;i++)tmp[1+i]=side[0][i];
        int cf=unique(tmp,1+f,u);
        for(int a=0;a<j;a++){
            double raw=0,cross=0,few=0;
            for(int i=0;i<m;i++){
                raw+=win(side[1][i],side[0][i],a);
                for(int h=0;h<m;h++)cross+=win(side[1][i],side[0][h],a);
            }
            for(int i=0;i<f;i++)few+=win(side[1][0],side[0][i],a);
            rec.set(PAIR,a,win(side[1][0],side[0][0],a),2);
            rec.set(MATCH,a,raw/m,c);
            rec.set(CROSS,a,cross/(m*m),c);
            rec.set(FEW,a,few/f,cf);
        }
    }
    void direct(const Ids &p,int m,Record rec,int mode) const {
        Ids u;
        int c=unique(p,m,u);
        int n[2]={0,0};
        for(int i=0;i<c;i++)n[y[u[i]]]++;
        if(!(n[0] && n[1]))return;
        for(int a=0;a<j;a++){
            double best[2]={-INFINITY,-INFINITY};
            int count[2]={0,0};
            for(int i=0;i<m;i++){
                double v=score(p[i],a);
                int g=y[p[i]];
                if(v>best[g]){best[g]=v; count[g]=0;}
                count[g]+=int(v==best[g]);
            }
            double utility=best[1]==best[0]?double(count[1])/(count[0]+count[1]):double(best[1]>best[0]);
            rec.set(mode,a,utility,c);
            if(mode!=DIRECT)continue;
            int exact=c,block=c;
            if(best[1]!=best[0]){
                int g=best[1]>best[0],w=0;
                // Fixed order given by the first occurrence in p. A first
                // decisive item exists, and the losing side must be read fully.
                for(int i=0;i<c;i++)if(y[u[i]]==g){
                    ++w;
                    if(score(u[i],a)>best[1-g])break;
                }
                exact=n[1-g]+w;
                block=n[1-g]+rounded(n[g],w);
            }
            rec.set(EARLY,a,utility,exact);
            rec.set(BLOCKS,a,utility,block);
        }
    }
    void integrate(const Ids &p,int m,Record rec,int mode,const double *mass) const {
        if(m==k){direct(p,m,rec,mode);return;}
        Ids u,o;
        int c=unique(p,m,u);
        int h=0;
        for(int i=0;i<m;i++)h+=y[p[i]];
        if(h==0 || h==m)return;
        for(int a=0;a<j;a++){
            copy_n(p.begin(),m,o.begin());
            sort(o.begin(),o.begin()+m,[&](int x,int z){return score(x,a)<score(z,a);});
            double v=0;
            for(int l=0,r;l<m;l=r){
                int pos=y[o[l]];r=l+1;
                while(r<m && score(o[l],a)==score(o[r],a)){pos+=y[o[r]];++r;}
                v+=(mass[r]-mass[l])*pos/(r-l);
            }
            rec.set(mode,a,v,c);
        }
    }
    void fill(const Ids &p,Record rec,const double *mass) const {
        pairs(p,rec);
        direct(p,min(4,k),rec,SMALL);
        direct(p,k,rec,DIRECT);
        int m=min(2*k,t);
        integrate(p,m,rec,LONGER,mass+(t+1)*m);
        integrate(p,t,rec,ALL,mass+(t+1)*t);
    }
};
}
extern "C" int methods(){return COUNT;}
extern "C" int measures(){return MEASURED;}
// If the caller provides an explicit set of permutations, do not randomize.
extern "C" void bank(int n,int t,int j,int k,int reps,uint64_t seed,const uint8_t *y,const double *s,
    const int32_t *same,const double *mass,const int32_t *permutations,double *vals,int32_t *cost){
    assert(t<=MAXT && j<=MAXJ && k>=2 && k<=t && n>0 && reps>0);
    Random rng(seed);
    for(int i=0;i<n;i++){
        Row r{y+i*t,s+i*t*j,same+i*t,t,j,k};
        for(int a=0;a<t;a++){
            int q=r.same[a]; assert(q>=0 && q<=a && r.y[q]==r.y[a]);
            for(int b=0;b<j;b++)assert(r.score(a,b)==r.score(q,b));
        }
        for(int d=0;d<reps;d++){
            Ids p;
            if(permutations)copy_n(permutations+(i*reps+d)*t,t,p.begin());
            else{iota(p.begin(),p.begin()+t,0);rng.shuffle(p,t);}
            size_t base=size_t(i*reps+d)*MEASURED*j;
            r.fill(p,{vals+base,cost+base,j},mass);
        }
    }
}

namespace {
using Totals=array<double,MAXJ>;
struct Selector {
    int j,n;
    int budget; // One hard sum cap across all models.
    const vector<size_t> &offset;
    const double *v; const int32_t *c;
    const Field &priority;

    void run(int method, int32_t *out) const {
        int position=0,spent=0,unfinished=0,num=0,nextra=0,left=j;
        Field field=priority;
        int stages=1;
        if(method>=HALVE)for(int a=j;a>2;a=(a+1)/2)stages++;
        Totals totals{},extra{},shadow{};
        // CORRECT starts with an independent set of inexpensive paired rows.
        // Cheap x_i and direct y_i on the second sample share the first
        // positive and negative of a mixed slate. Their scores are already cached.
        if(method==CORRECT){
            while(position<n && spent+2*j<=budget/3){
                size_t off=offset[position++];
                if(c[off+DIRECT*j]==0)continue;
                spent+=2*j; nextra++;
                for(int a=0;a<j;a++)extra[a]+=v[off+PAIR*j+a];
            }
        }
        int op=(method==MIXPAIR || method==HALVEPAIR)?PAIR:method==HALVE?DIRECT:
            (method==HALVEEARLY || method==BLEND || method==CORRECT)?EARLY:method;
        assert(op>=0 && op<MEASURED);
        for(int stage=1;stage<=stages;stage++){
            int cap=stage*budget/stages;
            while(position<n && spent<cap){
                size_t off=offset[position++];
                if(method==MIXPAIR && c[off+DIRECT*j]==0)continue;
                size_t begin=off+op*j;
                if(c[begin]==0)continue;
                int need=0;
                for(int h=0;h<left;h++)need+=c[begin+field[h]];
                if(spent+need>cap){
                    // Begin reading, interrupt at the cap and discard the
                    // incomplete row. Only the observed costs determine stopping.
                    unfinished+=cap-spent;spent=cap;break;
                }
                spent+=need;num++;
                for(int h=0;h<left;h++){
                    int a=field[h];totals[a]+=v[begin+a];
                    if(method==CORRECT || method==BLEND)shadow[a]+=v[off+PAIR*j+a];
                }
            }
            if(stage==stages && num){
                for(int a=0;a<j;a++){
                    if(method==BLEND)totals[a]=(totals[a]+shadow[a])/2;
                    if(method==CORRECT)totals[a]+=.5*((extra[a]+shadow[a])*num/(nextra+num)-shadow[a]);
                }
            }
            // Stable tie break by a single independent uniform judge order.
            // Grid coarsening at 1e-10 count units avoids floating summation ties.
            Field tie{};
            for(int a=0;a<j;a++)tie[priority[a]]=a;
            sort(field.begin(),field.begin()+left,[&](int a,int b){
                int64_t aa=llround(totals[a]*1.e10),bb=llround(totals[b]*1.e10);
                return aa>bb || (aa==bb && tie[a]<tie[b]);
            });
            left=(stage==stages ? 1 : (left+1)/2);
        }
        assert(spent<=budget && left==1);
        out[0]=field[0];out[1]=spent;out[2]=num;out[3]=unfinished;out[4]=nextra;
    }
};
}
// Each row of rosters is a fixed population of prompt indices. Permute its
// entries, draw one slate per entry and compute all requested policies on it.
extern "C" void evaluate(int n,int j,int reps,int trials,int pop,int groups,int budget,
    uint64_t seed, const int32_t *rosters,const double *v,const int32_t *cost,
    int nmethods,const int32_t *selected,int32_t *out){
    assert(j>1 && j<=MAXJ && n>0 && reps>0 && pop>0 && budget>0);
    vector<size_t> ids(pop); Field priority;
    Random rng(seed);
    for(int g=0;g<groups;g++){
        for(int h=0;h<trials;h++){
            iota(priority.begin(),priority.begin()+j,0); rng.shuffle(priority,j);
            for(int i=0;i<pop;i++){
                int r=rosters[g*pop+i];
                assert(r>=0 && r<n);
                ids[i]=size_t(r*reps+rng.gen(reps))*MEASURED*j;
            }
            rng.shuffle(ids,pop);
            Selector x{j,pop,budget*j,ids,v,cost,priority};
            for(int m=0;m<nmethods;m++){
                assert(selected[m]>=0 && selected[m]<COUNT);
                x.run(selected[m],out);out+=5;
            }
        }
    }
}
