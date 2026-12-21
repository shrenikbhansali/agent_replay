// Independent brute-force check for both integer certificates, study 116.
// No interval roots, vertices or floating-point arithmetic.
#include <cassert>
#include <iostream>
#include <algorithm>
#include <string>
#include <vector>
#include <fstream>
#include <filesystem>
#include <regex>
#ifdef NDEBUG
#error "assertions required"
#endif
using namespace std;
using Wide=unsigned __int128;
using Long=unsigned long long;
constexpr Long n=50000,N=n/2,D=1ULL<<36;
constexpr Wide top=~Wide(0);
struct Row{Long q=0,h=0;bool present=false;};
vector<Row> input(string d,string name,Long factor) {
    vector<Row> all(n+1);
    regex match(name+"_[0-9]+[.]csv");
    for(const auto& e:filesystem::directory_iterator(d))if(regex_match(e.path().filename().string(),match)) {
        ifstream f(e.path());
        string header;getline(f,header);
        assert(header.find("m,Q,H,omitted")==0);
        Long m,q,h,miss;
        char c,b,k;
        while(f>>m>>c>>q>>b>>h>>k>>miss){
            assert(c==','&&b==','&&k==',');
            assert(m>0&&m<=n&&!all[m].present);
            assert(miss<10000&&q<(1ULL<<57)&&h<(1ULL<<57));
            all[m]={factor*q,factor*h,true};
        }
        assert(f.eof());
    }
    for(Long m=1;m<=n;m++)assert(all[m].present);
    return all;
}
int main(int argc,char**argv){
    assert(argc==2);
    Long delta=stoul(argv[1]);
    assert(delta==1||delta==5);
    string d=string("results/absolute")+(delta==5?"/five":"");
    auto a=input(d,"independent",1),b=input(d,"proof",2);
    Long p=delta==1?1135232:1047146,den=1000000;
    Long count=0;
    for(Long m=1;m<=n;m++){
        // Componentwise max of both enclosures in a common denominator.
        Long q=max(a[m].q,b[m].q),h=max(a[m].h,b[m].h);
        Long v=n*N+2*m;
        Wide c=Wide(den)*v;
        Wide r=Wide(D)*N*p;
        assert(Wide(max(q,h))*m*m < top/c);
        assert(r<top/max(m*n*n,v*delta*delta));
        for(Long t=0;t<=m;t++){
            Wide lhs=(Wide(q)*t+Wide(h)*(m-t))*t*c;
            Wide rhs=r*max(v*delta*delta,m*t*(n-t));
            if(!(lhs<rhs)){cerr<<m<<" "<<t<<endl;return 2;}
        }
        count+=m+1;
    }
    cout<<"floor "<<delta<<" both bounds < "<<p<<"/"<<den<<" on all "<<count<<" count pairs"<<endl;
}
