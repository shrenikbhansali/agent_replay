// Note 105. Floating point exploration of a stopped pilot. No labels.
#include <bits/stdc++.h>
using namespace std;
constexpr int n=50000,W=2,N=n/W,P=16384,MaxL=33600;
double sq(double x){return x*x;}
template<typename F>
inline void hist(int a,int m,int s,F f){
   int lo=max(0,s+m-a),hi=min(m,s);
   int k=int((int64_t(m+1)*(s+1))/(a+2));
   double z=1.,v=1.;f(k,1.);
   for(int j=k;j>lo;--j){
      v*=double(j)*(a-m-s+j)/(double(m-j+1)*(s-j+1));
      if(v<1e-24)break;
      z+=v;f(j-1,v);
   }
   v=1.;
   for(int j=k;j<hi;++j){
      v*=double(m-j)*(s-j)/(double(j+1)*(a-m-s+j+1));
      if(v<1e-24)break;
      z+=v;f(j+1,v);
   }
   f(-1,z);
}


int step=2;
struct D {
    int small,T,g,f,grid;
    int length(int p,int H) const {
        int v=H+g+int(sqrt(H*double(f*f)));
        int z=(2*n*v+(p+2*v)-1)/(p+2*v);
        int d=1;while(2*d*grid<z)d*=2;
        return min({MaxL,3*(n-p)/4,d*((z+d-1)/d)});
    }
    string name() const {
        return to_string(small)+"_"+to_string(T)+"_"+to_string(g)+"_"+to_string(f)+"_"+to_string(grid);
    }
};
struct J {
    int d,rate,type;
    int cap(int L,int c) const {
        long long r=n-L+2*c;
        if(type==3)return min((L-1)/2,1+int(1LL*n*(d+1)*c/(d*(n-L)+2*(d+1)*c)));
        int est=1+int((n*1LL*c)/r);
        int s=type==0 ? L:max(0,L-2*est);
        int extra=d?min(c/d,int(sqrt(c*double(s)*rate*rate/(n-L)))):0;
        if(type==4)extra=min(c/d,int(sqrt(c*double(s)*rate*rate/(n-L))*sq((n-L)/double(r))));
        if(type==2) extra=d?min(c/d,int(sqrt(c*double(s)*rate*rate/(n-L))*(n-L)/r)):0;
        return min((L-1)/2,est+extra);
    }
    string name() const {return to_string(d)+"_"+to_string(rate)+"_"+to_string(type);}
};
struct Point {double mass=-1,mean=0,var=0;};
struct Band {
    int p,l,a,b;
    vector<double> prior;
    vector<Point> table;
    Band(int len,int ps,int first,int last,D d):p(ps),l(len),a(first),b(last),
        prior(last-first+1),table(n-l+1) {
        for(int H=a;H<=b;++H) {
            if(p==d.small || H<d.T)prior[H-a]=1.;
            else if(H<d.T+p-p/step){
                double z=0;
                hist(p,H,p/step,[&](int x,double w) {
                    if(x<0)prior[H-a]=z/w;
                    else if(x<d.T)z+=w;
                });
            }
        }
    }
    Point value(int c){
        if(table[c].mass>=0)return table[c];
        double mass=0,s=0,q=0;
        int center=int((int64_t(c+1)*(p+1))/(n-l+2));
        // Purely to speed up the exploration. Check the total mass.
        double far=20*sqrt(center+10);
        if(center+far<a || center-far>b || c<a || c>n-l-p+b)return table[c]={0,0,0};
        hist(n-l,c,p,[&](int x,double w){
            if(x<0){
                if(mass>1e-22)table[c]={mass/w,c-center-s/mass,max(0.,q/mass-sq(s/mass))};
                else table[c]={0,0,0};
            } else if(x>=a && x<=b){
                w*=prior[x-a];
                mass+=w;s+=w*(x-center);q+=w*sq(x-center);
            }
        });
        return table[c];
    }
};
struct Risk{
    double P=0,Q=0,bias=0,miss=0,hinge=0,full=0,cap=0;
    void add(const Risk& r,double v){
        P+=r.P*v;Q+=r.Q*v;bias+=r.bias*v;miss+=r.miss*v;
        hinge+=r.hinge*v;full+=r.full*v;cap+=r.cap*v;
    }
};
Risk one(int m,int c,int L,int p,double b,double Vb,int j,int jm,int exact) {
    int h=j*W,s=L-h,z=m-c,R=n-p;
    assert(j>0 && h<L && jm>0 && z>=0 && z<=L);
    double w=double(R)/(R-h);
    double wm=double(R)/(R-jm*W);
    double a=double(s)*z/L;
    double Va=a*(L-z)*h/(double(L)*(L-1));
    double coef=wm-1+double(z)*(w-wm)/L;
    double mean=c+w*a+b*coef;
    double q=sq(mean-m)+Va*sq(w+b*(w-wm)/s)+Vb*(sq(coef)+Va*sq((w-wm)/s));
    double u=0,v=0,term=0;
    double miss=h*double(z)/L;
    double first=(max(w,wm)-1)*(mean-c-a)+miss;
    if(j<m){
        double y=c+a,t=y-j;
        u=min(double(m-j),.5*(t+sqrt(t*t+Va)));
        if(c>=j)u=t;
        else if(j>=c && j-c<=35) {
            int need=j-c+1;
            double zeta=1.;
            if(need>min(s,z))zeta=0;
            else for(int r=0;r<need;r++)zeta*=double(s-r)*(z-r)/((r+1.)*(L-r));
            u=min(u,zeta);
        }
        v=min(u*m,u*y+Va);
        if(m<=exact && c<j && v>0){
            double wsum=0;
            hist(L,z,s,[&](int u,double wt){
                if(u<0){v=min(v,wsum/wt);return;}
                wsum+=wt*(c+u)*max(0,c+u-j);
            });
        }
        term=sq(max(w,wm))*v/j;
    }
    return {first+term,q,mean-m,miss,term,first,double(c>=j)};
}
vector<int> counts(int full){
    vector<int> res;
    for(int m=1;m<=n;++m)if(full || m<=170 || m>=n-2 || m%(m<500?5:m<1100?12:m<2500?40:m<5000?75:m<10000?160:m<20000?400:1000)==0)res.push_back(m);
    return res;
}
struct Stats{
    double maxP=0,maxQ=0,maxQ0=0,maxK=0;
    int bestP=0,bestQ=0,bestQ0=0,bestK=0;
};
void update(double v,int m,double& mx,int& a){if(v>mx)mx=v,a=m;}
void study(D d,vector<J> jobs,ostream& out,int full,int details,int exact) {
    vector<Band> bands;
    for(int p=P;p>=d.small;p/=step){
        int lim=p==d.small?p:min(p,p-p/step+d.T-1);
        for(int a=p==P?0:d.T;a<=lim;){
            int L=d.length(p,a),b=a;
            while(b<lim&&d.length(p,b+1)==L)++b;
            bands.emplace_back(L,p,a,b,d);
            a=b+1;
        }
    }
    const int count=(int)jobs.size();
    vector<Stats> peak(count);
    vector<Risk> current(count),value(count);
    for(int m:counts(full)){
        double total=0;
        fill(value.begin(),value.end(),Risk());
        for(auto& band:bands){
            if(band.a>m || band.b<m+band.p-n)continue;
            int L=band.l;
            double mass=0;
            if(band.p*double(m)/n>band.b+20*sqrt(band.b+80))continue;
            if(band.p*double(m)/n<band.a-20*sqrt(band.a+80))continue;
            fill(current.begin(),current.end(),Risk());
            hist(n,m,n-L,[&](int c,double f){
                if(c<0){
                    total+=mass/f;
                    if(mass>0)for(int i=0;i<count;++i)value[i].add(current[i],1/f);
                    return;
                }
                auto point=band.value(c);
                double weight=f*point.mass;
                if(weight<1e-21)return;
                mass+=weight;
                for(int i=0;i<count;++i){
                    int j=jobs[i].cap(L,c),jm=c==band.a?j:jobs[i].cap(L,c-1);
                    Risk v=one(m,c,L,band.p,point.mean,point.var,j,jm,exact);
                    current[i].add(v,weight);
                }
            });
        }
        if(abs(total-1.)>2e-11)cerr<<m<<" "<<total-1<<endl;
        assert(abs(total-1.)<2e-11);
        for(int i=0;i<count;++i){
            auto v=value[i];auto& S=peak[i];
            assert(abs(v.bias)<1e-7);
            double sc=N/sq(m);
            double P=m==1?0:v.P*sc,Q0=v.Q*sc,Q=m==n?0:Q0*n/(n-m);
            double K=Q0;
            if(P>Q0&&m>1) {
                double t=clamp(round((m*P-Q0)/(2*(P-Q0))),0.,double(m));
                K=max(K,t*((m-t)*P+(t-1)*Q0)/(m*(m-1.)));
            }
            update(P,m,S.maxP,S.bestP);update(Q,m,S.maxQ,S.bestQ);
            update(Q0,m,S.maxQ0,S.bestQ0);update(K,m,S.maxK,S.bestK);
            if(details)out<<d.name()<<"_"<<jobs[i].name()<<','<<m<<','<<P<<','<<Q<<','<<Q0<<','<<K<<','<<v.miss*sc<<','<<v.full*sc<<','<<v.hinge*sc<<','<<v.cap<<','<<v.bias<<'\n';
        }
    }
    if(!details)for(int i=0;i<count;++i) {
        auto S=peak[i];
        out<<d.name()<<"_"<<jobs[i].name()<<','<<max(S.maxP,S.maxQ)<<','<<S.maxP<<','<<S.bestP<<','<<S.maxQ<<','<<S.bestQ<<','<<S.maxQ0<<','<<S.bestQ0<<','<<S.maxK<<','<<S.bestK<<','<<bands.size()<<'\n';
    }
    out.flush();
    cerr<<d.name()<<" "<<jobs.size()<<" done "<<bands.size()<<" bands"<<endl;
}
int main(int argc,char**argv){
    vector<J> designs;
    for(int d:{26,28,30,32,34,36,38,40,42,44,48,52,56,60,64})designs.push_back({d,0,3});
    for(int k:{2,4})for(int r:{3,4,5})for(int d:{26,30,34,38,42})designs.push_back({d,r,k});
    if(argc>5)step=atoi(argv[5]);
    assert(argc>=4);
    int T=atoi(argv[1]),exact=atoi(argv[2]);
    ofstream out(argv[3]);assert(out);out<<setprecision(15);
    if(argc<=6){
        out<<"design,max,maxP,mP,maxQ,mQ,maxQ0,mQ0,maxK,mK,bands\n";
        int small=argc==4?512:atoi(argv[4]);
        for(int g:{6,7,8})for(int f:{1,2,3})for(int grid:{2,4,8})study({small,T,g,f,grid},designs,out,0,0,exact);
    }else{
        assert(argc==13);step=atoi(argv[12]);
        out<<"design,m,P,Q,Q0,K,miss,first,hinge,cap,bias\n";
        D d={atoi(argv[4]),T,atoi(argv[5]),atoi(argv[6]),atoi(argv[7])};
        J j={atoi(argv[8]),atoi(argv[9]),atoi(argv[10])};
        study(d,{j},out,atoi(argv[11]),1,exact);
    }
}
