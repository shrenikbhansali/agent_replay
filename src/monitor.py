"""376-377. Exact simulation of a fresh one-answer audit on the original 368 panels.
The public calculation receives only the proposed equivalences and frozen choices.
The separate grading step uses unobserved worlds to validate the collection design."""
from matrix368 import dst,read,write,sha,KEYS,DEPLOY,ROOT
from refreshscore import lookup,csvfile
from leastfav import layout,best,design,offsets,coverage,exact_bias
import functools,csv,collections,numpy as np,sys,itertools,math
PAIRS=(('M','D'),('X','D'),('M','X'))
METRICS=('union','miss','chosen','single','after','before','selectA','selectB')
def programs(a,x,z):
    u,v=coverage(a,range(3)),coverage(a,range(3,6))
    m=a.lift[:,:3].sum(1)-a.lift[:,3:].sum(1)
    sel=np.column_stack([a.lift,np.zeros(len(u),int)])
    s,t=sel[:,x],sel[:,3+z if z>=0 else -1]
    base=dict(union=u-v,miss=(u-s)-(v-t),chosen=s-t,single=m,after=u,before=v,selectA=s,selectB=t)
    return {k:best(a,w)for k,w in base.items()}
def laws(a,b,x,z):
    if a.k==0:return dict(uniform=[],focus=[],protect=[])
    u=np.full(a.k,1/a.k)
    rank=[a.col[q]for q in [3+z if z>=0 else -1,x]if q>=0]
    backup=next((v for v in rank if v>=0),0)
    safe=np.eye(a.k)[backup]
    c=np.abs(b.coeff);assert not np.any((c>0)&(c<1.e-9)),c
    want=c/c.sum()if c.sum()else safe
    return dict(uniform=u,focus=want,protect=.25*want+.75*safe)
def experiment(a,b,p):
    if not a.k:
        assert np.all(b.coeff==0)and len(b.values)==1
        return dict(returned=np.zeros(1),zero=np.zeros(1),half=np.zeros(1),optimal=np.zeros(1),eff=0)
    r=design(a,b,p)
    q=p>0
    u=dict(returned=a.worlds@p,eff=1/(p@p))
    for key,z in offsets(a,b,p).items():
        vals=b.intercept+z[q]+(a.worlds[:,q]*b.coeff[q])/p[q]
        assert np.max(abs(vals@p[q]-b.mean))<1.e-8
        u[key]=np.square(vals-b.mean[:,None])@p[q]
    assert abs(u['optimal'].max()-r.upper)<1.e-8
    for key in ('zero','half'):assert u[key].max()>=r.lower-1.e-8
    return u
@functools.lru_cache(maxsize=100000)
def public(orders,bags,x,z):
    a=layout(orders,bags)
    vals=programs(a,x,z)
    assert np.array_equal(vals['union'].rho,exact_bias(a,range(3),range(3,6)))
    assert np.array_equal(vals['miss'].rho,vals['union'].rho)
    assert vals['chosen'].bias==vals['single'].bias==0
    exp={m:{tag:experiment(a,b,p)for tag,p in laws(a,b,x,z).items()}for m,b in vals.items()}
    return a,vals,exp
def row(a,b,v,x,scale):
    return dict(classes=a.k,certain=int(np.ptp(b.values)==0),unbiased=int(b.bias==0),
        exact1=int(b.bias==0 and np.count_nonzero(b.coeff)<=1),
        support=int(np.count_nonzero(b.coeff)),ambig=int(len(a.buckets)>0),
        truth=b.values[x]/scale,estimate=b.mean[x]/scale,error=(b.mean[x]-b.values[x])/scale,
        bias=b.bias/scale,take=int(a.k>0),**{k+'_'+q:t for k,h in v.items()for q,t in
            [('return',h['returned'][x]),('effective',h['eff'])]+
            [(j+s,(h[j].max()if s=='_worst'else h[j][x])/scale**2)
                for j in ['optimal','zero','half']for s in ['_real','_worst']]})
def canon(v):
    where={}
    return tuple(-1 if x<0 else where.setdefault(x,len(where)) for x in v)
def one(s):
    d=dst(s)
    src=read(d/'scores.json')
    assert all(sha(d/k)==v for k,v in src['data'].items())
    r=read(d/'observed.json');sel=read(d/'selection.json')['panels'];tags=r['keys']
    assert tags==KEYS and list(DEPLOY)==list('DMX')
    fp=read(d/'seal.json')['fp'];gold,_=lookup('7',4)
    cases={z['uid']:z for z in csv.DictReader(open(d/'cases.csv'))}
    assert list(cases)==r['dev']and len(cases)==1244 and len(r['probe'])==1436
    out=d/'monitor377';out.mkdir(exist_ok=True)
    assert not (out/'check.json').exists()
    sums=[]
    for L,R in PAIRS:
        cols=[tags.index(h+'.'+t)for h in [L,R]for t in DEPLOY]
        tab=collections.defaultdict(list)
        for i,u in enumerate(r['probe']+r['dev']):
            x,z=[sel['w'+h]['choices']['set'][i]for h in [L,R]]
            assert -1<=x<=2 and -1<=z<=2
            g=np.array(r['obs'][u]['eq'])[:,cols]
            a,vals,exp=public(canon(g[0]),canon(g[1]),x,z)
            t=gold[u]
            y=np.array([int(t is not None and f is not None and f[t[0]]==t[1])for f in fp[u]])[cols]
            [real]=np.flatnonzero((a.lift==y).all(1))
            if u in cases:
                c=cases[u]
                assert [int(c[tags[j]])for j in cols]==list(y)
                for side,h in enumerate([L,R]):
                    assert vals[('selectA','selectB')[side]].values[real]==int(c['w'+h+'_set'])
                    assert vals[('after','before')[side]].values[real]==int(c['w'+h+'_ceiling'])
            for m,b in vals.items():
                obj=row(a,b,exp[m],real,3 if m=='single'else 1)
                obj['cancel']=int(b.bias==0 and vals['after'].bias>0 and vals['before'].bias>0)
                obj['onehard']=int(vals['after'].bias>0 or vals['before'].bias>0)
                tab[('dev'if u in cases else'probe',m)].append(dict(uid=u,**obj))
        with (out/(L+R+'.csv')).open('w',newline='')as f:
            h=csv.DictWriter(f,['split','metric']+list(next(iter(tab.values()))[0]));h.writeheader()
            for (part,m),rows in tab.items():
                h.writerows(dict(split=part,metric=m,**row)for row in rows)
                t=dict(size=s,pair=L+'-'+R,split=part,metric=m,n=len(rows))
                for k in rows[0]:
                    if k=='uid':continue
                    val=np.mean([row[k]for row in rows])
                    if k.endswith(('_worst','_real')):val=math.sqrt(val/len(rows))
                    t[k]=val
                sums.append(t)
                if part=='dev'and m in ('union','miss','chosen','single'):
                    print('effect',s,L,R,m,*[round(100*t[k],4)for k in ('truth','certain','unbiased','bias','error','cancel',
                        'focus_optimal_real','focus_optimal_worst','focus_zero_worst','protect_optimal_real','focus_return','protect_return')],flush=True)
    csvfile(out/'summary.csv',sums)
    print('verified',s,public.cache_info(),write(out/'check.json',dict(src=sha(d/'scores.json'),
        files={p.name:sha(p)for p in out.glob('*.csv')},
        code={k:sha(ROOT/'src'/(k+'.py'))for k in ['onebit','leastfav','monitor','queryoracle']})),flush=True)
if __name__=='__main__':one(sys.argv[1])
