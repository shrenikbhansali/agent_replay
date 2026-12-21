// Simulation kernel. See revisable_policy.py for the independent one-step policy.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>
using namespace std;
namespace {
constexpr int N=20, K=4, D=9, M=512, L=64, POL=6, MET=16;
constexpr double INF=1e80, EPS=1e-8;
using Row=array<double,N>;
using Costs=array<Row,N>;
using Index=array<int,N>;
constexpr int WILD=N;

// Maximum-weight matching by shortest augmenting paths, using potentials.
double hungarian(const Costs &w, Index &p){
    array<double,N+1> u{},v{},gap{};
    array<int,N+1> who{},via{};
    for(int i=1;i<=N;i++){
        who[0]=i;
        array<bool,N+1> in{};
        gap.fill(INF);
        int j=0;
        do{
            in[j]=true;
            int h=who[j],nxt=0;
            double shift=INF;
            for(int a=1;a<=N;a++) if(!in[a]){
                double price=-w[h-1][a-1]-u[h]-v[a];
                if(price<gap[a]){gap[a]=price;via[a]=j;}
                if(gap[a]<shift){shift=gap[a];nxt=a;}
            }
            assert(nxt && isfinite(shift));
            for(int a=0;a<=N;a++){
                if(in[a]){u[who[a]]+=shift;v[a]-=shift;}
                else gap[a]-=shift;
            }
            j=nxt;
        }while(who[j]!=0);
        do{
            int b=via[j];
            who[j]=who[b];j=b;
        }while(j);
    }
    double s=0;
    for(int a=1;a<=N;a++)p[who[a]-1]=a-1;
    for(int i=0;i<N;i++)s+=w[i][p[i]];
    assert(abs(s-v[0])<1e-6);
    return s;
}
// Best global score for each edge subject to all observations so far.
double score_forced_assignment(const Costs &w,Costs &scores,Index &p){
    double s=hungarian(w,p);
    Costs d{},edge{};
    for(int i=0;i<N;i++)for(int k=0;k<N;k++)d[i][k]=edge[i][k]=w[i][p[i]]-w[i][p[k]];
    for(int h=0;h<N;h++)for(int i=0;i<N;i++){
        double f=d[i][h];
        for(int j=0;j<N;j++)d[i][j]=min(d[i][j],f+d[h][j]);
    }
    for(int i=0;i<N;i++){
        assert(d[i][i]>=-1e-6);
        for(int h=0;h<N;h++)scores[i][p[h]]=s-edge[i][h]-d[h][i];
    }
    return s;
}

struct Choice {double loss;int c;};
struct Table {
    Choice best[N][K][N+1][M];
    double base[N][K][N+1];
    int center[N][K][M];
};
struct Agent{
    const Table &tbl;
    const Index &col;
    const int *size;
    const int *catalog;
    const int *freq;
    int person,mode,locked;
    Row total;
    int active[K];
    double top;
    int pick;
    Agent(const Table &tbl,const Index &col,const int *size,const int *catalog,const int *freq,
          int person,int mode,int fixed,const Row &scores):
          tbl(tbl),col(col),size(size),catalog(catalog),freq(freq),person(person),mode(mode),
          locked(fixed),total(scores) {
        for(int t=0;t<K;t++)active[t]=(1<<size[t])-1;
        top=*max_element(total.begin(),total.end());
        pick=0;
        while(pick<N-1 && total[pick]+EPS<top)pick++;
        if(mode==2||mode==3)pick=locked;
    }
    int issue(int t)const{
        int mask=active[t],j=col[pick];
        if(mode==5){ // Frequency among available copies, then canonical order.
            int x=-1;
            for(int c=0;c<size[t];c++)if((mask>>c)&1){
                if(x<0||freq[t*D+c]>freq[t*D+x])x=c;
            }
            return x;
        }
        if(mode==4)return tbl.center[person][t][mask];
        if(mode==3){ // Use one frozen proposal until refuted, then center.
            int first=tbl.best[person][t][j][(1<<size[t])-1].c;
            return (mask&(1<<first))?first:tbl.center[person][t][mask];
        }
        return tbl.best[person][t][j][mask].c;
    }
    void learn(int t,int equivalent,bool accepted){
        int before=active[t];
        int after=accepted?(before&equivalent):(before&~equivalent);
        assert(after);
        if(after==before)return;
        active[t]=after;
        if(mode>1)return;
        for(int j=0;j<N;j++){
            const auto &x=tbl.best[person][t][col[j]];
            total[j]-=x[after].loss-x[before].loss;
        }
        top=*max_element(total.begin(),total.end());
        pick=0;while(pick<N-1 && total[pick]+EPS<top)pick++;
    }
};
}
extern "C" void assignment_check(double *table,double *all){
    Costs w,z;Index p;
    for(int i=0;i<N;i++)copy_n(table+N*i,N,w[i].begin());
    score_forced_assignment(w,z,p);
    for(int i=0;i<N;i++)copy_n(z[i].begin(),N,all+N*i);
}

// Compact precomputed tables contain no information about past or present truth.
extern "C" void simulate_visits(
    int r,int held,double penalty,const int *size,const int *catalog,const double *score,
    const int *distance,const int *service,const int *answers,const int *orders,const int *visitors,
    const int *records,const int *old,const int *present,double *results,double *accounting){
    assert(0<=held&&held<=N&&r>0&&penalty>0);
    auto table=make_unique<Table>();
    for(int u=0;u<N;u++)for(int t=0;t<K;t++){
        int n=size[t];assert(0<n&&n<=D);
        const double *z=score+(u*K+t)*D;
        int full=(1<<n)-1;
        for(int m=1;m<=full;m++){
            int c=__builtin_ctz(m);
            for(int h=c+1;h<n;h++)if(((m>>h)&1)&&z[h]>z[c]+EPS)c=h;
            table->center[u][t][m]=c;
        }
        for(int j=0;j<=N;j++){
            int b=j==WILD?-1:catalog[j*K+t];
            double base=b<0?*max_element(z,z+n):z[b];
            table->base[u][t][j]=base;
            auto &opt=table->best[u][t][j];
            double value[D];
            for(int c=0;c<n;c++){
                value[c]=-INF;
                for(int a=0;a<n;a++)if(b<0||b==a){
                    value[c]=max(value[c],z[a]-penalty*distance[(t*D+a)*D+c]);
                }
            }
            for(int m=1;m<=full;m++){
                int winner=__builtin_ctz(m);
                for(int c=winner+1;c<n;c++)if(((m>>c)&1)&&value[c]>value[winner]+EPS)winner=c;
                opt[m]={base-value[winner],winner};
            }
            assert(abs(opt[full].loss)<1e-7);
        }
    }
    for(int q=0;q<r;q++){
        Index col;
        int freq[K*D]{};
        for(int j=0;j<N;j++){
            col[j]=j<held?records[q*N+j]:WILD;
            assert(col[j]>=0&&col[j]<=N);
            if(col[j]!=WILD)for(int t=0;t<K;t++)freq[t*D+catalog[col[j]*K+t]]++;
        }
        Costs w{},frozen{},online{};
        Index chosen{},permutation{};
        for(int i=0;i<N;i++)for(int j=0;j<N;j++)for(int t=0;t<K;t++){
            w[i][j]+=table->base[i][t][col[j]];
        }
        double initial=score_forced_assignment(w,frozen,chosen);
        double current=initial,charged=0;
        for(int v=0;v<N;v++){
            int u=visitors[q*N+v];assert(u>=0&&u<N);
            if(v==0)online=frozen;
            else {
                double start=score_forced_assignment(w,online,permutation);
                assert(abs(start-current)<1e-6);
            }
            const int *previous=old+u*K,*today=present+(q*N+u)*K;
            for(int method=0;method<POL;method++){
                Agent a(*table,col,size,catalog,freq,u,method,chosen[u],method==0?online[u]:frozen[u]);
                double *y=results+((q*N+v)*POL+method)*MET;
                fill_n(y,MET,0.);
                int j0=col[a.pick];
                y[11]=(j0==WILD);y[12]=j0;
                y[13]=col[chosen[u]];
                for(int t=0;t<K;t++){
                    int c=a.issue(t);
                    y[7]+=c==previous[t];
                    y[8]+=c==today[t];
                }
                y[3]=y[8]==K;y[4]=y[7]==K;
                for(int b=0;b<L;b++){
                    int question=orders[q*L+b],t=service[question];
                    int c=a.issue(t);
                    assert(0<=c&&c<size[t]&&((1<<c)&a.active[t]));
                    int equal=answers[question*D+c];
                    bool bit=(equal>>today[t])&1;
                    int before=a.active[t],j=a.pick;
                    double max_before=a.top;
                    a.learn(t,equal,bit);
                    assert(a.active[t]&(1<<today[t]));
                    if(!b)y[1]=bit;
                    if(!bit){y[0]++;y[today[t]==previous[t]?6:5]++;}
                    if(before!=a.active[t])y[15]=b+1;
                    if(method<=1){
                        double drop=max_before-a.top;
                        assert(drop>-1e-6);
                        if(bit)assert(abs(drop)<1e-6);
                        else y[9]+=drop;
                        if(col[j]!=col[a.pick])y[10]++;
                    }
                }
                for(int t=0;t<K;t++)assert(a.active[t]==1<<today[t]);
                y[2]=y[0]==0;
                y[14]=col[a.pick];
                if(!method){
                    charged+=y[9];
                    current=a.top;
                    for(int j=0;j<N;j++)for(int t=0;t<K;t++)
                        w[u][j]-=table->best[u][t][col[j]][a.active[t]].loss;
                }
            }
        }
        double end=hungarian(w,permutation);
        assert(abs(end-current)<1e-6 && abs(initial-end-charged)<1e-5);
        accounting[3*q]=initial;
        accounting[3*q+1]=end;
        accounting[3*q+2]=charged;
    }
}
