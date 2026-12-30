// Exact 6-gram Jaccard join. Input: UTF-8 lines. Output: row pairs at >= 4/5.
// Order by frequency sketch then by actual grams. Sketch collisions affect only
// speed. A match needs at least ceil(0.8 * length) shared grams on BOTH sides,
// so the first common gram must lie in both indexed prefixes.
#include <algorithm>
#include <codecvt>
#include <iostream>
#include <locale>
#include <numeric>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
using namespace std;
using Gram = u32string_view;
struct Word { Gram gram; unsigned frequency; };
bool before(const Word& a, const Word& b) {
    return a.frequency == b.frequency ? a.gram < b.gram : a.frequency < b.frequency;
}
int main() {
    ios::sync_with_stdio(false);
    wstring_convert<codecvt_utf8<char32_t>,char32_t> decode;
    vector<u32string> rows;
    string line;
    while (getline(cin,line)) rows.push_back(decode.from_bytes(line));
    vector<unsigned> freq(1u<<24);
    auto bucket = [&](Gram x){return hash<Gram>{}(x) % freq.size();};
    for (auto& s: rows)
        for(size_t i=5; i<s.size(); ++i) ++freq[bucket(Gram(s.data()+i-5,6))];
    vector<vector<Word>> docs(rows.size());
    vector<int> order(rows.size()), seen(rows.size(),-1);
    iota(order.begin(),order.end(),0);
    for (int id:order) {
        auto& doc=docs[id];
        auto& s=rows[id];
        doc.reserve(s.size());
        for(size_t i=5; i<s.size(); ++i) {
            Gram g(s.data()+i-5,6);
            doc.push_back({g,freq[bucket(g)]});
        }
        sort(doc.begin(),doc.end(),before);
        doc.erase(unique(doc.begin(),doc.end(),[](Word a,Word b){return a.gram==b.gram;}),doc.end());
    }
    stable_sort(order.begin(),order.end(),[&](int a,int b){return docs[a].size()<docs[b].size();});
    unordered_map<Gram,vector<int>> index;
    for (int id:order) {
        auto& x=docs[id];
        int nx=x.size();
        if (!nx) continue;
        int prefix=nx-(4*nx+4)/5+1;
        for (int g=0;g<prefix;g++) {
            auto& post=index[x[g].gram];
            for(auto it=post.rbegin(); it!=post.rend(); ++it) {
                int j=*it;
                auto& y=docs[j];
                int ny=y.size();
                if(5*ny<4*nx) break;
                if(seen[j]==id) continue;
                seen[j]=id;
                int need=(4*(nx+ny)+8)/9;
                int a=0,b=0;
                while(need>0 && nx-a>=need && ny-b>=need) {
                    if(x[a].gram==y[b].gram) { ++a; ++b; --need; }
                    else if(before(x[a],y[b])) ++a;
                    else ++b;
                }
                if (!need) cout << id << ' ' << j << '\n';
            }
            post.push_back(id);
        }
    }
    return 0;
}
