// Offline search for a finite schedule. Floating point, not a proof.
// Exact Q, analytic upper Hinge bound for P. Certified separately.
#include <cstdint>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <map>
#include <vector>
#include <array>
using namespace std;

constexpr int n=50000,W=2,N=25000;
int p,R;
double sq(double x){return x*x;}

struct Design {
   int g,step,margin,sd;
   bool fixed=false;
   string key() const {
      if(fixed)return "88";
      return to_string(p)+"_"+to_string(g)+"_"+to_string(step)+"_"+to_string(margin)+"_"+to_string(sd);
   }
   int length(int H) const {
      if(fixed) {
         const int a[]={0,2,6,17,43,110,250};
         int L=256;
         for(int i:a){if(H<=i)return L; L*=2;}
         return n-p;
      }
      int D=p+2*(H+g);
      int reach=(2*n*(H+g)+D-1)/D;
      for(int l=32;l<=32768;l*=2){
         if(reach<=l)return l;
         if(step==2 && reach<=(l*3)/2 && l<32768)return l*3/2;
      }
      return 35000;
   }
   int cap(int L,int c) const {
      if(fixed){
         if(L==R){
            int b=min(p,2*c);
            return (N*b+p+b-1)/(p+b);
         }
         return min(L/4,c+1+(c*L)/(n-L)+int(sqrt(double(N)*c)*L/(8*n)));
      }
      int j=int((int64_t(n)*c)/(n-L+2*c))+1;
      int extra=margin?min(c/margin,int(sqrt(double(sd*sd)*c*L/(n-L)))):0;
      return min((L-1)/2,j+extra);
   }
};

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

struct Point { double mass,mean,var; };
struct Band {
   int l,a,b;
   vector<Point> table;
   Band(int len,int first,int last):l(len),a(first),b(last),table(n-l+1){
      for(int c=a;c<=n-l && c<=n-l-p+b;++c){
         if(l==R){table[c]={1.,0.,0.};continue;}
         int center=int((int64_t(c+1)*(p+1))/(n-l+2));
         double mass=0,s=0,q=0;
         hist(n-l,c,p,[&](int x,double w){
            if(x<0){
               if(mass>1e-22)table[c]={mass/w,c-center-s/mass,max(0.,q/mass-sq(s/mass))};
            } else if(x>=a && x<=b){
               mass+=w;s+=w*(x-center);q+=w*sq(x-center);
            }
         });
      }
   }
};

struct Risk{double P=0,Q=0,mu=0,cap=0,ptail=0;};

Risk one(int m,int c,int L,double b,double Vb,int j,int jm){
    int h=j*W,s=L-h,z=m-c;
    assert(j>0 && h<L && j>=jm && z>=0 && z<=L);
    double w=double(R)/(R-h);
    double wm=double(R)/(R-jm*W);
    double a=double(s)*z/L;
    double Va=a*(L-z)*h/(double(L)*(L-1));
    double coef=wm-1+double(z)*(w-wm)/L;
    double mean=c+w*a+b*coef;
    double q=sq(mean-m)+Va*sq(w+b*(w-wm)/s)+Vb*(sq(coef)+Va*sq((w-wm)/s));
    double term=0;
    if(j<m){
       double y=c+a,t=y-j;
       double u=min(double(m-j),.5*(t+sqrt(t*t+Va)));
       if(c>=j)u=t;
       double v=min(u*m,u*y+Va);
       term=w*w*v/j;
    }
    return {(w-1)*mean+term,q,mean,double(j),term};
}

pair<int,double> maximize(int m,double P,double Q) {
    if(m==1 || P<=Q)return {m,Q};
    int t=int(round((m*P-Q)/(2*(P-Q))));
    t=max(0,min(m,t));
    return {t,double(t)*((m-t)*P+(t-1)*Q)/(double(m)*(m-1))};
}

void study(const vector<Design>& V,ofstream& out,bool full){
    auto d=V[0];
    vector<Band> bands;
    for(int a=0;a<=p;){
        int L=d.length(a),b=a;
        while(b<p && d.length(b+1)==L)++b;
        bands.emplace_back(L,a,b);
        a=b+1;
    }
    for(int m=1;m<=n;++m){
        if(!full && m>200 && m!=1779 && m%(m<1000?10:m<3000?50:m<10000?200:1000)!=0)continue;
        double total=0;
        vector<Risk> value(V.size());
        for(const auto& D:bands){
            if(D.a>m || D.b<m+p-n)continue;
            int L=D.l;
            double mass=0;
            vector<Risk> current(V.size());
            hist(n,m,n-L,[&](int c,double f){
                if(c<0){
                    total+=mass/f;
                    for(size_t i=0;i<V.size();++i){
                       auto a=current[i];
                       auto& v=value[i];
                       v.P+=a.P/f;v.Q+=a.Q/f;v.mu+=a.mu/f;v.cap+=a.cap/f;v.ptail+=a.ptail/f;
                    }
                    return;
                }
                const auto& point=D.table[c];
                double weight=f*point.mass;
                if(weight<=1e-22)return;
                mass+=weight;
                for(size_t i=0;i<V.size();++i){
                    int j=V[i].cap(L,c),jm=(c==D.a || L==R)?j:V[i].cap(L,c-1);
                    Risk r=one(m,c,L,point.mean,point.var,j,jm);
                    auto& v=current[i];
                    v.P+=weight*r.P;v.Q+=weight*r.Q;v.mu+=weight*r.mu;
                    v.cap+=weight*r.cap;v.ptail+=weight*r.ptail;
                }
            });
        }
        assert(abs(total-1.)<1e-10);
        for(size_t i=0;i<V.size();++i){
            auto v=value[i];
            assert(abs(v.mu-m)<1e-7);
            auto [t,loss]=maximize(m,v.P,v.Q);
            double scale=N/sq(m);
            out<<V[i].key()<<','<<m<<','<<t<<','<<v.P*scale<<','<<v.Q*scale<<','<<loss*scale<<','
               <<v.ptail*scale<<','<<v.mu-m<<','<<v.cap<<','<<bands.size()<<'\n';
        }
        if(full && m%10000==0)cerr<<d.key()<<" through "<<m<<endl;
    }
}

int main(int argc,char**argv){
   if(argc!=3)return 1;
   p=atoi(argv[1]);
   R=n-p;
   ofstream out(argv[2]);
   assert(out);
   out<<setprecision(14)<<"design,m,t,P,Q,bound,tail,bias,cap,bands\n";
   if(p==6250){study({Design{0,0,0,0,true}},out,true);return 0;}
   for(int g:{3,4,6,8})for(int step:{1,2}){
      vector<Design> tests={{g,step,0,0},{g,step,64,1},{g,step,32,1},{g,step,32,2},{g,step,16,2}};
      study(tests,out,false);
      cerr<<p<<" done "<<g<<","<<step<<endl;
   }
}
