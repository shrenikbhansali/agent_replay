// Sensitivity to a nonzero absolute error tolerance, using the same risk evaluator.
#include "count_search.hpp"
int main(int argc,char**argv){
    assert(argc>=4);
    int R=stoi(argv[1]);
    double delta=stod(argv[2]);
    double pivot=delta*sqrt(N*3.);
    ofstream out(argv[3]);assert(out);
    out.precision(12);cout.precision(10);
    vector<int> counts{50000,49999};
    for(double t:{1.,.9,1.1,.75,.65,.58,1.25,1.5,1.8,2.,2.5,3.,3.5,4.,4.5,.5,.3,.2,.1,5.,6.,7.,8.,10.,15.,20.,25.}){
        if(int(t*pivot)<n)counts.push_back(int(t*pivot));
    }
    double best=5.;
    out<<"R,b,root,cut,through,score,m,t\n";
    int through=min(14000,int(4*pivot*R/n));
    for(int b:{100,40,160,70,130,190,220,250,280,310,340})for(int power:{9,6,12,15,3,0,18}){
        for(double shift:{1.,.93,1.07}){
            Plan a{R,b,power,int(R*pivot*shift/n),through,0};
            double v=0;int mm=-1,tt=-1;
            for(int m:counts){
                auto [z,t]=test(m,a).ratio(m,delta*delta);
                if(z>v)v=z,mm=m,tt=t;
                if(v>best+.002)break;
            }
            out<<R<<","<<b<<","<<power<<","<<a.cut<<","<<a.through<<","<<v<<","<<mm<<","<<tt<<"\n";
            if(v<best) {
                best=v;cout<<R<<" b="<<b<<" p="<<power<<" cutoff="<<a.cut<<" end="<<a.through
                        <<" val="<<v<<" m="<<mm<<" t="<<tt<<endl;
            }
        }
    }
}

