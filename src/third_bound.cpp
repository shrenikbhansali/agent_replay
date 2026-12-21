// Integer upper certificate, 50k three-round rule. No model inputs.
// g++ -std=c++17 -O3 -Wall -Wextra third_bound.cpp -lgmpxx -lgmp -o bound
// ./bound 1 50000 result.csv
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <gmpxx.h>
#include <vector>
#include <ctime>
using namespace std;
#ifdef NDEBUG
#error "Leave assertions enabled"
#endif
using U=unsigned __int128;
using T=__int128;
using I=unsigned long;
using S=long;
using Z=mpz_class;
static_assert(sizeof(I)==8);
constexpr S n=50000,L=11250,N=25000,R=n-L,CUT=900;
constexpr I F=I(1)<<57,D=I(1)<<35;
constexpr U B=U(1)<<70;
struct Score{S a,b,c;};
S up(const Z &u,const Z &v){
    assert(v>0);
    Z z;mpz_cdiv_q(z.get_mpz_t(),u.get_mpz_t(),v.get_mpz_t());
    assert(mpz_fits_slong_p(z.get_mpz_t()));return z.get_si();
}
S divup(T v,I d) {
    assert(d);
    T u=(v>0?v+(d-1):v)/d;
    assert(u>-(T(1)<<62)&&u<(T(1)<<62));
    return S(u);
}
I rt(I u){
    I l=0,r=I(1)<<32;
    while(l+1<r){I a=(l+r)>>1;if(a*a<=u)l=a;else r=a;}
    assert(U(l)*l<=u&&U(l+1)*(l+1)>u);
    return l;
}
Z sq(const Z& x){return x*x;}
S plan[R+1];
void setup(){
    for(S k=1;k<=R;++k) {
        S d=R+2*k;
        U z=U(k)*75*75*d*d;assert(z<(U(1)<<63));
        S t=max(S(0),(125-4*k)*d+S(rt(I(z))));
        plan[k]=min((L-1)/2,1+(50*n*k+t)/(50*d));
        assert(plan[k]>=4&&plan[k]>=plan[k-1]);
        if(k<=CUT)assert(4*plan[k]<=L);
    }
}
struct Mass {
    vector<pair<S,U>> data;
    U total;
    void make(S a,S m,S s){
        assert(0<=s&&s<=a&&0<=m&&m<=a&&a<=n);
        S lo=max(0L,m+s-a),hi=min(m,s),mid=(m+1)*(s+1)/(a+2);
        assert(lo<=mid&&mid<=hi);
        data.clear();
        data.emplace_back(mid,B);
        // Each outward recursion loses < 1 extra unit. The included
        // upper allowance covers errors even after the first zero.
        total=B+I(a+1)*I(a+1);
        U z=B;
        for(S i=mid;i<hi;++i){
            S top=(m-i)*(s-i),bot=(i+1)*(a-m-s+i+1);
            assert(0<top&&top<=bot);
            z=z*top/bot;
            if(!z)break;
            data.emplace_back(i+1,z);total+=z;
        }
        z=B;
        for(S i=mid;i>lo;--i){
            S top=i*(a-m-s+i),bot=(m-i+1)*(s-i+1);
            assert(0<top&&top<=bot);
            z=z*top/bot;
            if(!z)break;
            data.emplace_back(i-1,z);total+=z;
        }
        assert(total<(U(1)<<87));
    }
    I lower(U z)const{return I(z*F/total);}
};
struct Acc {
    T a=0,b=0,c=0;I sum=0,states=0;
    void add(I pr,Score p) {
        assert(pr<=F-sum && p.a>=0&&p.c>=0);
        assert(p.a<S(32*N*D)&&p.c<S(32*N*D)&&p.b<S(32*N*D)&&p.b>-S(32*N*D));
        // score is a (1-v)^2 + 2b v(1-v) + c v^2.
        sum+=pr;states++;
        a+=T(pr)*p.a;b+=T(pr)*p.b;c+=T(pr)*p.c;
    }
};
// Condition first on k, then on z, the number of hits in the final h positions.
// Compute E(error^2) at fixed k,z via conditional moments of the extra count
// and the verified marks. Their randomness is conditionally independent.
Score low(S m,S k,S z,S J,S P){
    S h=2*J, hm=2*P,s=L-h,C=m-z,a=C-k,j=min(C,J),G=h-2*j;
    assert(0<=a&&a<=s&&0<=z&&z<=h&&2*h<=L&&hm<=h&&hm>0);
    S g0=C+2<=J?min(20L,10+C)*G:0;
    S gm=a>0&&C+1<=J?min(20L,9+C)*(G+2):0;
    S u=(s-a)*g0+a*gm;
    assert(G||(!g0&&!gm));
    S k0=n-h, k1=n-hm;
    // All means have common denominator y=20*s*h*k0*k1.
    Z y=Z(20)*s*h*k0*k1;
    Z t0=(Z(u)*z-a*gm*h)*k0*k1;
    Z q=Z(n)*(C*k1*s-k*(s-a)*(h-hm))*20*h;
    Z t1=t0+q-y*m;
    assert(q>=0&&q<=2*y*m);
    assert(j>0||q==0);
    Z vtop=sq(Z(u)*k0*k1)*z*(h-z)*(h-G);
    S vd=G?G*(h-1):1;
    Z mt=sq(q)*(m-j);
    S md=j&&m>1?2*j*(m-1):1;
    Z scale=Z(D)*N;
    Z den=sq(y)*vd*m*m;
    Z out0=(sq(t0)*vd+vtop)*scale;
    Z out1=(sq(t1)*vd+vtop)*scale;
    Z mid=((t0*t1*vd+vtop)*md+mt*vd)*scale;
    return {up(out0,den),up(mid,den*md),up(out1,den)};
}
// For k above the cutoff the imputation is zero. q is affine in a.
// Compute Q=E(q-m)^2 directly. Bound P=E(q^2/j-2q+m) using positive parts.
Score high(S m,S k,S J,S P) {
    S z=m-k,h=2*J,hm=2*P,s=L-h,K=n-h,Km=n-hm;
    assert(k>CUT&&m>=k&&z<=L&&P<=J&&P>0&&0<s);
    S d=K*Km*L;
    S v=n*(h-hm);
    Z x=Z(z)*(s*n*Km-d)+Z(k)*(hm*K*L+v*z);
    S y=n*Km*s+v*k,V=z*h*(L-z);
    Z mean=Z(m)*d+x;
    assert(mean>=0&&mean<=Z(2)*m*d);
    Z qt=(L-1)*s*sq(x)+V*sq(Z(y));
    Z qd=sq(Z(d))*(L-1)*s;
    S moment=0;
    if(J<m){
        S Y=k*L+z*s, dif=Y-J*L;
        S vv=(V*s+L-2)/(L-1);
        S e;
        if(J<=k)e=2*dif;
        else{
            S root=S(rt(I(dif*dif+vv)));
            e=min(2*L*(m-J),dif+root+(root*root<dif*dif+vv));
        }
        moment=min(m*L*e,Y*e+2*vv);
        assert(moment>=0);
    }
    // P <= (n/K - 2) E q + m + n^2 E[C(C-J)+]/(K^2 J)
    Z pt1=(n-2*K)*mean+Z(m)*K*d;
    Z pd1=Z(K)*d;
    Z pt2=Z(n)*n*moment;
    Z pd2=Z(2)*K*K*J*L*L;
    Z pt=pt1*pd2+pt2*pd1,pd=pd1*pd2;
    assert(pt>=0);
    Z scale=Z(D)*N;
    // 2b = (m P - Q)/(m-1); it suffices to use mP/(m-1).
    return {0,up(scale*pt,pd*2*(m-1)*m),up(scale*qt,qd*m*m)};
}
pair<S,S> certify(S m,ostream& out){
    static Mass first,second;
    first.make(n,m,R);
    Acc acc;
    for(auto [k,weight]:first.data) {
        I prob=first.lower(weight);
        if(!prob)continue;
        if(k>CUT){
            acc.add(prob,high(m,k,plan[k],plan[k-1]));
            continue;
        }
        for(S coin=3;coin<=(k<2?4:3);++coin){
            S J=k==0?coin:plan[k],P=k<2?coin:plan[k-1];
            I p=k<2?I(U(prob)*(coin==3?1:19)/20):prob;
            second.make(L,m-k,2*J);
            for(auto [z,w]:second.data) {
                I pr=I(U(p)*second.lower(w)/F);
                if(pr)acc.add(pr,low(m,k,z,J,P));
            }
        }
    }
    S a=divup(acc.a,F),b=divup(acc.b,F),c=divup(acc.c,F);
    I lost=F-acc.sum;
    S fee=divup(T(lost)*16*N*D,F);
    S worst=-1,tstar=0;
    auto test=[&](S t) {
        assert(t>=0&&t<=m);
        S val=divup(T(a)*(m-t)*(m-t)+T(2)*b*t*(m-t)+T(c)*t*t,I(m*m));
        if(val>worst){worst=val;tstar=t;}
    };
    test(0);test(m);
    if(b>max(a,c)){
        S root=S(T(m)*(b-a)/(2*b-a-c));
        test(root);test(root+1);
    }
    out<<m<<","<<tstar<<","<<a<<","<<b<<","<<c<<","<<lost<<","<<fee<<","<<(worst+fee)<<","<<D<<","<<F<<","<<acc.states<<"\n";
    return {worst+fee,tstar};
}
int main(int argc,char**argv) {
    assert(argc==4);
    S first=atol(argv[1]),last=atol(argv[2]);
    assert(1<=first&&first<=last&&last<=n&&!ifstream(argv[3]).good());
    setup();
    ofstream out(argv[3]);assert(out.good());
    out<<"m,t,A,B,C,missing,fee,total,D,F,atoms\n";
    S hi=-1,at=0,t0=0;
    for(S m=first;m<=last;++m){
        auto [v,t]=certify(m,out);
        if(v>hi){hi=v;at=m;t0=t;}
        if(m%500==0)cout<<"step "<<m<<" "<<hi/double(D)<<" "<<at<<" "<<clock()/double(CLOCKS_PER_SEC)<<endl;
    }
    out.close();assert(out.good());
    cout<<"bounded "<<first<<" "<<last<<" "<<at<<" "<<t0<<" "<<hi<<"/"<<D<<endl;
}

