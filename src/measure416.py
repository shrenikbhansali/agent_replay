"""416. One-verdict experiment layouts. Only public executions and commitments are loaded."""
from solver_data import ROOT,sha,write,read
from onebit import layout
from cone415 import binary,variance,certificate,waterfloor,NS,np
from functools import lru_cache
import itertools,sys,collections
HOME=ROOT/'results'/'skills'/'spider'/'learn348'/'refresh363'/'reps373'
DEST=HOME/'design416'
NAMES=('D_DMX','M_DMX','D_MCE','M_MCE')
COEF={'primary':np.array([[-1.,1.,1.,-1.]]).T,
        'joint':np.array([[-1.,1.,-1.,1.],[-1.,-1.,1.,1.],[-1.,1.,1.,-1.]]).T/2}
ALPHA=1./16;BETA=1./12
SETTINGS=('free','learning','safe')
DESIGNS=('class','agent','focus','mixture','optimal')
def seeds(s):
    assert s in ('1','7','13')
    return [4131,4132,4133] if s=='13' else [3731,3732,3733]
def panel(s,k):
    assert k in seeds(s)
    if s=='13':return HOME/'scale413'/f'panels413_{s}_{k}'
    if k==3731:return HOME/'sample380'/f'panels380_{s}'
    return HOME/'sample390'/f'panels390_{s}_{k}'
def path(s):return DEST/('public_'+s+'.json')
def inputs(s):
    files=[ROOT/'src'/(v+'.py')for v in ('cone415','measure416','leastfav','onebit','solver_data')]
    files+=[ROOT/'notes'/'416_shared_pre.md',ROOT/'env'/'convex415.txt']
    for k in seeds(s):files.extend([panel(s,k)/v for v in ('public.json','policy.json')])
    return {str(f.relative_to(ROOT)):sha(f)for f in files}
def normalize(v):
    rank={}
    return tuple(-1 if x<0 else rank.setdefault(x,len(rank))for x in v)
def cases(s,k):
    d=panel(s,k);a=read(d/'public.json');policy=read(d/'policy.json')
    assert policy['data']==sha(d/'public.json')and policy['inputs']==a['inputs']
    z=policy['panels'];keys=a['keys']
    assert len(a['dev'])==1244 and len(a['probe'])==1436
    rows=[]
    for j,u in enumerate(a['dev'],len(a['probe'])):
        actions=[]
        for name in NAMES:
            row=z[name];b=row['choices']['set'][j]
            assert 0<=b<len(row['keys'])==3
            actions.append(row['keys'][b])
        idx=[keys.index(g)for g in actions]
        order,bag=a['obs'][u]['eq']
        key=tuple(normalize([r[i]for i in idx])for r in (order,bag))
        rows.append((u,actions,key))
    return rows
def lookup(key):
    a=layout(*key)
    keep=[];seen=set()
    for v in a.groups:
        b=key[1][v[0]]
        keep.append(b not in seen);seen.add(b)
    a.keep=np.array(keep,bool)
    assert not len(keep)or keep[0]
    assert ((a.worlds@a.keep)<=1).all()
    return a
def floor(a,setting):
    low=np.zeros(a.k)
    if setting!='free'and a.k:
        low[0]=.75 if setting=='safe'else ALPHA
        low[1:]=BETA*a.keep[1:]
    assert low.sum()<=1+1.e-11
    return low
def records(a,p,setting):
    # Columns are no write, W alone by class, M alone by class and both by class.
    Y=a.worlds;n,m=Y.shape
    ideal=np.zeros((n,1+3*m));ideal[:,0]=1.
    joint=np.zeros_like(ideal)
    if not m:return ideal
    for j in range(m):
        w,r=0.,0.
        if a.keep[j]and setting!='free':
            w=ALPHA;r=BETA if j else 0.
        assert p[j]>=max(w,r)-1.e-10
        both=min(w,r)
        col=[1+j,1+m+j,1+2*m+j]
        probs=np.array([w-both,r-both,both])
        ideal[:,col]=Y[:,j,None]*probs
        ideal[:,0]-=Y[:,j]*probs.sum()
        joint[:,0]+=p[j]
        if p[j]<=0:continue
        # Evaluate the actual one-answer kernel independently of the ideal law.
        conditional=np.array([max(0.,(w-r)/p[j]),max(0.,(r-w)/p[j]),min(w/p[j],r/p[j])])
        assert conditional.sum()<=1+1.e-8
        joint[:,col]=p[j]*(Y[:,j,None]*conditional)
        joint[:,0]-=joint[:,col].sum(1)
    assert np.max(abs(joint-ideal))<1.e-9 and ideal.min()>-1.e-9
    return ideal
def choices(a,C,low):
    weight=np.linalg.norm(C,axis=1)
    base=np.eye(a.k)[0]
    if not weight.any():
        p=low+max(0.,1-low.sum())*base
        z=binary(a.worlds,C,p)
        return {h:z for h in DESIGNS}
    target=waterfloor(weight,low)
    P={'class':waterfloor(np.ones(a.k),low),'agent':waterfloor(np.array(list(map(len,a.groups))),low),
       'focus':target,'mixture':.75*(low+max(0.,1-low.sum())*base)+.25*target}
    ans={};cache={}
    for g,p in P.items():
        key=tuple(p)
        if key not in cache:cache[key]=binary(a.worlds,C,p)
        ans[g]=cache[key]
    ans['optimal']=binary(a.worlds,C,low)
    return ans
def key_tag(key):return '/'.join(','.join(map(str,g))for g in key)
def menu(key):
    a=lookup(key);Y=a.worlds
    if not a.k:return {}
    out={}
    for case,W in COEF.items():
        C=np.stack([W[j].sum(0)for j in a.groups])
        assert np.array_equal(Y@C,a.lift@W)
        for setting in SETTINGS:
            low=floor(a,setting)
            opts=choices(a,C,low)
            for name,z in opts.items():
                assert abs(z.p.sum()-1)<1.e-9 and min(z.p-low)>-1.e-9
                assert z.p.min()>=0 and z.gap<1.e-5*(1+z.upper)
                assert z.lower<=z.upper+1.e-8 and opts['optimal'].lower<=z.upper+1.e-7
                assert np.max(abs(z.B.sum(0)))<1.e-8
                assert np.all(C[z.p==0]==0)and np.all(z.B[z.p==0]==0)
                records(a,z.p,setting)
                out[case+'_'+setting+'_'+name]=dict(p=z.p.tolist(),B=z.B.tolist(),nu=z.nu.tolist(),upper=float(z.upper),lower=float(z.lower))
    return out
def create(s):
    DEST.mkdir(exist_ok=True)
    assert not path(s).exists()
    rows={};catalog={}
    for k in seeds(s):
        rows[str(k)]=[]
        for u,actions,key in cases(s,k):
            tag=key_tag(key)
            if tag not in catalog:catalog[tag]=menu(key)
            rows[str(k)].append([u,actions,tag])
        print('checked',s,k,len(catalog),flush=True)
    print('frozen',s,write(path(s),dict(inputs=inputs(s),rows=rows,plans=catalog)))
if __name__=='__main__':create(sys.argv[1])
