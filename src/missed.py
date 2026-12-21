"""Two competing failure rates for an ordinal prediction.

The leading constants depend on the frozen predictions alone, before inspecting
either grade. The optional evaluation routines work on fixed released grades.
"""
from stats_io import *
import math
from dataclasses import dataclass
from functools import lru_cache
import human
import wmt_data as wd
import menu
import rubric_data as rd
import judgment_data as jd

DIRECTIONS=(-1,1,0)
ACTIVE=np.array([[1.,0.],[0.,1.],[1.,1.]])


@dataclass(frozen=True)
class Study:
    key:dict
    p:np.ndarray         # predicted grade probabilities on each endpoint
    pair:np.ndarray      # released labels
    D:np.ndarray         # predicted direction, always measured at q=3

    def __post_init__(self):
        n=self.n
        assert self.p.shape==(n,2,self.q) and self.pair.shape==(n,2)
        assert np.all((self.pair>=0)&(self.pair<self.q)) and np.isin(self.D,DIRECTIONS).all()
        assert self.p.min()>=0 and np.allclose(self.p.sum(2),1.)

    @property
    def n(self):return len(self.D)
    @property
    def q(self):return self.p.shape[-1]
    @property
    def edge(self):return self.pair[:,0]*self.q+self.pair[:,1]
    @property
    def index(self):return np.where(self.D<0,0,np.where(self.D>0,1,2))
    @property
    def count(self):return np.bincount(self.index,minlength=3)
    @property
    def law(self):
        table=np.bincount(self.index*self.q**2+self.edge,minlength=3*self.q**2).reshape(3,-1)
        return table/self.count.clip(1)[:,None]
    @property
    def scores(self):
        x,y=self.pair.T
        return ACTIVE[self.index]*np.column_stack((x<y,x>y))

    def describe(self):
        x,y=self.pair.T
        p_hat=self.p.argmax(2)
        change=np.sign(y-x)
        subset=self.scores
        return dict(**self.key,q=self.q,n=self.n,**dict(zip(['minus','plus','tie'],self.count)),
              x_acc=(p_hat[:,0]==x).mean(),y_acc=(p_hat[:,1]==y).mean(),both_acc=(self.pair==p_hat).all(1).mean(),
              pred_dir_acc=(change==self.D).mean(),recorded_up=(x<y).mean(),recorded_down=(x>y).mean(),
              missed_up=subset[:,0].mean(),missed_down=subset[:,1].mean(),
              **{'T'+str(i)+str(j):np.mean((x==i)&(y==j)) for i in range(self.q) for j in range(self.q)})


def make(key,p,y,cut=None):
    p=human.normalize(p)
    assert p.shape[-1]==3
    D=np.sign(np.diff(p.argmax(2),axis=1).ravel())
    if cut is not None:
        z=p[:,:,cut:].sum(2).clip(0.,1.)
        yield Study(key,human.binary(z),(y>=cut).astype(int),D)
    yield Study(key,p,y,D)


def stream(dataset='wmt',model='olmo1',seeds=(11,23,47),splits=None):
    splits=splits or (wd.SPLITS if dataset=='wmt' else ('development','validation'))
    for seed in seeds:
        base=dict(dataset=dataset,model=model,seed=seed)
        if dataset=='wmt':
            path,=[p.parent for p in RUNS.glob(f'wmt_{model}_{seed}_*/complete.json')]
            for split in splits:
                rows=wd.load_inputs(split)
                assert load(path/'complete.json')['evals'][split]['digest']==digest(wd.DATA/split/'inputs.jsonl.gz')
                with np.load(path/f'{split}.npz') as z:p=z['p']
                grades=wd.labels(split)['y'].sum(1)
                for old,new in wd.PAIRS[split[:2]]:
                    i,j,_=wd.pair_idx(rows,old,new)
                    key=dict(**base,split=split,change=old+'-to-'+new)
                    yield from make(key,np.stack([p[i],p[j]],axis=1),np.stack([grades[i],grades[j]],axis=1),2)
        elif dataset in ('rubric','utility','judgment'):
            path=human.finished(dataset,model,seed)['one']
            for split in splits:
                with np.load(path/f'{split}.npz') as z:p=human.normalize(z['p'])
                if dataset=='rubric':
                    key=dict(**base,split=split,change='helpfulness-to-correctness')
                    y=rd.labels(split)['y'][:,:2]
                    p=p[:,:2]
                    p=np.concatenate([p[:,:,:3].sum(2,keepdims=True),p[:,:,3:]],axis=2)
                    yield from make(key,p,np.maximum(y-2,0),1)
                else:
                    key=dict(**base,split=split,change='pointwise-to-comparative')
                    yield from make(key,p,jd.labels(split)['pair'])
        else:raise ValueError(dataset)


@lru_cache(None)
def instance(q):
    x,y=np.indices((q,q)).reshape(2,-1)
    A=menu.pair_channel(np.ones((q,q),bool))
    labels=np.column_stack((x<y,x>y)).astype(float)
    f=labels[None,:,:]*ACTIVE[:,None,:]
    z=(y-x)%q
    both=np.stack((z,(-z)%q),1)
    g=(both>0)*(1-both/q)
    h0=(2*np.arange(q)-q+1)/q
    h=np.r_[-h0,h0][:,None]*np.array([[1.,-1.]])
    assert np.allclose(A.T@h+g,labels)
    r=(q-1)/(2*q)
    h_batch=(h+r)[None,:,:]*ACTIVE[:,None,:]
    assert np.allclose(abs(f-A.T@h_batch).max(1),ACTIVE*r)
    return A,f,g,h,h_batch


def radius(q,lam):
    lam=np.asarray(lam)
    if q==2:return np.full_like(lam,.25,dtype=float)
    assert q==3
    p=lam*(1-lam);u=np.maximum(lam,1-lam)
    return np.sqrt(np.where(u>=2/3,(1+3*u)/36,(4+9*p)/(324*p.clip(1e-30))))


def value(weights,q,theta):
    a,b,c=weights
    return (q-1)/(2*q)*(a*np.cos(theta)+b*np.sin(theta))+c*radius(q,np.cos(theta)**2)


def certify(count,q,L=16384,scale=10**14):
    """Enclose C for every mixture, using integer arithmetic before decimal formatting.

    Rational quarter-circle grid tangent(theta/2)=i/L. For points in an arc
    the sublinear objective is bounded by the larger endpoint value times
    sec(arc/2) <= sqrt(1+L^-2) <= 1+1/(2L^2).
    """
    a,b,c=map(int,count)
    n=a+b+c
    assert n>0 and q in (2,3)
    # Q = (c+sqrt(a*a+b*b)) / den / n
    den=4 if q==2 else 3
    z=math.isqrt((a*a+b*b)*scale**2)
    bot=scale*n
    qlo=(c*scale+z)//den
    qhi=qlo+1
    if q==2 or not a*b*c:
        # A coordinate alone maximizes if either a or b is zero.
        lo=qlo;hi=qhi
        lmb=a*a/(a*a+b*b) if a+b else 1.
    else:
        lo=0
        for i in range(L+1):
            d=L*L+i*i
            x=L*L-i*i;y=2*i*L
            xx=x*x;yy=y*y;d2=d*d
            # sqrt(lambda)=x/d, sqrt(1-lambda)=y/d
            if 3*max(xx,yy)>=2*d2:
                rn=d2+3*max(xx,yy);rd0=36*d2
            else:
                rn=4*d2*d2+9*xx*yy;rd0=324*xx*yy
            rscaled=math.isqrt((scale*c)**2*rn//rd0)
            v=(scale*(a*x+b*y))//(den*d)+rscaled
            if v>lo:
                lo=v
                lmb=xx/d2
        hi=min(qhi,(lo+2)*(2*L*L+1)//(2*L*L)+1)
    assert lo<=hi and lo<=qhi
    if q==3 and a*b*c and not hi<qlo:
        # The analytic strictness proof need not be numerically visible on a coarse grid.
        assert L>0
    return dict(C_lo=lo/bot,C_hi=hi/bot,Q_lo=qlo/bot,Q_hi=qhi/bot,
                lambda_up=lmb,exact_equal=int(q==2 or not a*b*c),
                multiplier_low=max(1.,(qlo/hi)**2),multiplier_high=(qhi/lo)**2,
                C_num_lo=lo,C_num_hi=hi,Q_num_lo=qlo,Q_num_hi=qhi,den=bot)


def constants():
    rows=[];laws=[]
    for name in ('wmt','rubric','judgment','utility'):
        for model in ('olmo1','olmo7'):
            for case in stream(name,model,(11,) if model=='olmo7' else (11,23,47)):
                info=case.describe()
                v=certify(case.count,case.q)
                assert v['C_hi']-v['C_lo']<1e-8
                rows.append(dict(**info,**v))
                if name=='wmt' and 'MBR' in info['change']:
                    print(model,info['seed'],info['split'],case.q,case.count,'missed',case.scores.mean(0),
                          'C Q multiplier',*[round(v[k],6) for k in ('C_lo','Q_lo','multiplier_low')])
                for t,D in enumerate(DIRECTIONS):
                    for i,p in enumerate(case.law[t]):
                        laws.append(dict(**case.key,q=case.q,dir=D,x=i//case.q,y=i%case.q,
                                         count=round(p*case.count[t]),mass=p))
    write('ordinal_constants.csv',rows)
    write('ordinal_laws.csv',laws)
    print('rows',len(rows),'nontrivial',sum(not z['exact_equal'] for z in rows))


if __name__=='__main__':constants()
