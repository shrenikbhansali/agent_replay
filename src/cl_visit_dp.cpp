// Exact Bayes risk when customer arrivals are exchangeable and a visit reveals a full profile.
// State is a set of profile copies. No access to names or model outputs.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <vector>
using namespace std;
using Mask=uint32_t;
using Cost=uint16_t;

int main() {
    ios::sync_with_stdio(false);
    int cases;
    cin>>cases;
    for(int run=0;run<cases;++run){
        int n,k,paths;
        cin>>n>>k>>paths;
        assert(cin && 1<=n && n<=20 && 1<=k && k<=64 && paths>=0);
        const Mask top=1u<<n, full=top-1;
        vector<vector<Mask>> test(k);
        vector<Mask> equiv(n,full);
        for(auto &row:test){
            int r;
            cin>>r;
            assert(0<r && r<=n);
            Mask sum=0;
            row.resize(r);
            for(auto &w:row){
                cin>>w;
                assert(w && w<=full && !(sum&w));
                sum|=w;
                for(int i=0;i<n;i++)if(w&(1u<<i))equiv[i]&=w;
            }
            assert(sum==full);
        }
        vector<Cost> next(top,0), out(top,0);
        vector<uint8_t> pop(top,0);
        for(Mask i=1;i<top;++i)pop[i]=pop[i>>1]+(i&1);
        vector<vector<uint8_t>> action(k);
        for(int t=k-1;t>=0;--t){
            const auto &rules=test[t];
            if(rules.size()==1)continue;
            if(paths)action[t].resize(top);
            for(Mask s=1;s<top;++s){
                int best=9999, take=-1;
                for(size_t a=0;a<rules.size();++a){
                    const Mask pos=s&rules[a], neg=s^pos;
                    if(!pos)continue;
                    int c=next[pos]+next[neg]+pop[neg];
                    if(c<best){best=c;take=int(a);}
                }
                assert(0<=best && best<=n*k && take>=0);
                out[s]=Cost(best);
                if(paths)action[t][s]=uint8_t(take);
            }
            swap(next,out);
        }
        vector<uint64_t> counts(n+1),loss(n+1);
        for(Mask s=1;s<top;++s){counts[pop[s]]++;loss[pop[s]]+=next[s];}
        cout<<run;
        for(int j=1;j<=n;++j)cout<<' '<<counts[j]<<' '<<loss[j];
        cout<<'\n';
        for(int p=0;p<paths;++p){
            Mask remaining=full, seen=0;
            cout<<run<<' '<<p;
            for(int i=0;i<n;++i){
                int truth;
                cin>>truth;
                assert(cin && truth>=0 && truth<n && !(seen&(1u<<truth)));
                seen|=1u<<truth;
                int errors=0, first=0;
                Mask state=remaining;
                assert((equiv[truth]&remaining)!=0);
                int turn=(state&~equiv[truth])?k+1:0;
                for(int t=0;t<k;++t){
                    const int a=action[t].empty()?0:action[t][state];
                    const Mask same=test[t][a];
                    bool ok=(same&(1u<<truth));
                    if(!ok)errors++;
                    if(!t)first=int(ok);
                    state&=ok?same:~same;
                    assert(state && (state&equiv[truth]));
                    if(!(state&~equiv[truth]) && turn==k+1)turn=t+1;
                }
                // The policy can infer the behavioral profile from the responses.
                // Removing the lowest possible copy is independent of its hidden copy ID.
                assert(turn<=k && state==(remaining&equiv[truth]));
                remaining^=(state & -state);
                cout<<' '<<errors<<' '<<first<<' '<<turn;
            }
            assert(seen==full && remaining==0);
            cout<<'\n';
        }
        cout.flush();
    }
}
