"""364. Compare logical inference to a direct latent enumeration, and check selector derivatives."""
from retune import *
from versiontests import simulate
def main():
    rng=np.random.default_rng(364)
    for width in (2,3,4):
        eq=[];y=[]
        for j in range(111):
            u=rng.integers(-1,10,size=width+1)
            eq.append([u,u//2]);y.append(int(u[-1]>=0 and rng.random()<.6))
        t=possibilities(eq,y);q=rng.normal(size=(len(y),width))
        for mode in METHODS:
            L,g=obj(q,t,mode);err=0
            if mode.startswith('set'):
                vals=[]
                for i,(x,a) in enumerate(zip(q,t.valid)):
                    states=set(t.code[i,t.ok[i]])
                    mass={0:1.}
                    for j in np.where(a)[0]:
                        for sense in range(2):
                            mask=sum(2**k for k,v in enumerate(eq[i][sense][:-1])if v==eq[i][sense][j])
                            mass[mask]=mass.get(mask,0.)+.5*math.exp(x[j])/sum(a)
                    vals.append(-math.log(sum(v for k,v in mass.items()if k in states)/sum(mass.values()))*int(mode=='set'or y[i]))
                assert abs(sum(vals)-L)<1.e-10
            for i in range(12):
                d=rng.normal(size=q.shape);h=1.e-5
                delta=(obj(q+d*h,t,mode)[0]-obj(q-d*h,t,mode)[0])/(2*h)
                err=max(err,abs((g*d).sum()-delta))
            assert err<5.e-7
            print('gradient',width,mode,round(L,4),err)
        b=NS(t=t,x=rng.normal(size=(len(y),width,12)),z=rng.normal(size=(len(y),width,19)),eq=t.eq,valid=t.valid,
             n=len(y),v='toy',tag=ALL[:width],g=np.array(eq))
        a,bounds=additions(b)
        for k in METHODS:a[k]=fit(b,k)
        for k,c in a.items():
            z=deploy(b,k,c)
            assert z.shape==(len(y),)and (z>=0).all()and (z<width).all()
            if k in METHODS and not k.startswith('before'):
                assert (b.valid[np.arange(len(y)),z]|~b.valid.any(1)).all()
        print('verified',width,len(a),max(r.get('grad',0.)for r in a.values()))
if __name__=='__main__':simulate();main()
