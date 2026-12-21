"""400. Freeze switch rankings without access to grades. Grading is a separate invocable step."""
from quality398 import cache,folder,ROOT,OUT,compute,read,sha,write,np,SETS,COMBOS,feat
from edits396 import path
from querystats import dump,csvfile
from gategrade import assess
from skills399 import table
import sys,hashlib,collections,itertools
BUDGET=(5,10,20,40,80)
D=OUT/'matched400'
def key(z):return hashlib.sha256(('400|'+z).encode()).hexdigest()
def inputs(a):
    d=folder(a)
    return {p.name:sha(p)for p in [d/'learned.json',a.d/'complete.json',ROOT/'notes'/'400_controls_pre.md',ROOT/'src'/'switch400.py',ROOT/'src'/'quality398.py']}
def ranks(a,model):
    U=a.ids[a.n:];n=len(U)
    assert model['which']=='edits'and model['inputs']==a.proof
    keys=SETS['edits'];J=[a.keys.index(k)for k in keys]
    W=np.array([model['learned'][k]['w']for k in COMBOS])
    raw=np.full((n,len(keys),len(W)),-np.inf);new=np.zeros(raw.shape[:2],bool)
    for i,u in enumerate(U):
        o=a.public['obs'][u];g=o['eq'][1]
        for j,c in enumerate(J):
            if g[c]<0:continue
            vec=feat(a.w['work'][u]['q'],[a.body[keys[j]][u]['sql'],o['meta'][c]])
            raw[i,j]=W@vec
            new[i,j]=(j>=3 and g[c]not in [g[x]for x in J[:3]])
    B=np.array(a.result['base']['action'][a.n:])
    rank={}
    counts=np.flatnonzero(new.any(1))
    assert len(counts)>=max(BUDGET)
    for i,k in enumerate(COMBOS):
        orig=raw[:,:3,i].max(1)
        alt=np.where(new,raw[:,:,i],-np.inf)
        j=alt.argmax(1);m=alt.max(1)
        assert np.isfinite(orig[counts]).all()
        delta=np.where(m>-np.inf,m,0)-np.where(orig>-np.inf,orig,0)
        assert np.where(np.isfinite(m)&(m>orig+np.log(5)+1.e-8),j,B).tolist()==model['actions'][k+'_gate']
        ids=sorted(map(int,counts),key=lambda t:(-round(float(delta[t]),10),key(U[t])))
        rank[k]=[[t,int(j[t]),round(float(delta[t]),10)]for t in ids]
    return dict(base=B.tolist(),rank=rank,inputs=inputs(a))
def source(s,v,k):return D/f'public_{s}_{v}_{k}.json'
def plan(s):
    D.mkdir(exist_ok=True)
    for v in 'DM':
        for k in (3731,3732,3733):
            a=cache(s,v,k);file=source(s,v,k)
            assert not file.exists()
            res=ranks(a,read(folder(a)/'learned.json'))
            print('frozen',s,v,k,len(res['rank']['joint']),write(file,res),flush=True)
def grade(s):
    cases=[];fx={};ref=None;codes={}
    for v in 'DM':
        for k in (3731,3732,3733):
            a=cache(s,v,k);file=source(s,v,k);r=read(file)
            codes[file.name]=sha(file)
            assert r==ranks(a,read(folder(a)/'learned.json'))
            uid,_,proof=table(s,v,k);codes[v+str(k)]=proof
            if ref is None:ref=uid
            assert ref==uid
            base=np.array(r['base']);acts={}
            for mode,row in r['rank'].items():
                p=base.copy()
                for i,j,_ in row:p[i]=j
                acts[mode]=p.tolist()
            U,db,effects=assess(a,'edits',acts)
            assert list(zip(U,db))==ref
            for mode,row in r['rank'].items():
                order=np.array([x[0]for x in row])
                change=effects[mode+'_gain']
                prefix=np.r_[0,np.cumsum(change[order])]
                assert np.sum(change!=0)<=len(order)
                for b in BUDGET:
                    arr=np.zeros(len(U));arr[order[:b]]=change[order[:b]]
                    assert arr.sum()==prefix[b]
                    cases.append(dict(size=s,training=v,k=k,mode=mode,budget=b,gain=int(arr.sum()),
                        fixed=int(sum(arr>0)),broken=int(sum(arr<0)),hindsight=int(prefix.max()),best=int(prefix.argmax())))
                    fx[v,k,mode,b]=arr
    out=D/('scores_'+s)
    out.mkdir(exist_ok=True);assert not (out/'manifest.json').exists()
    csvfile(out/'cases.csv',cases)
    for block in [[3732,3733],[3731,3732,3733]]:
        z={}
        for v,b,mode in itertools.product('DM',BUDGET,COMBOS):
            test=np.mean([fx[v,k,mode,b]for k in block],0)
            j=np.mean([fx[v,k,'joint',b]for k in block],0)
            z[f'{v}_{mode}_{b}']=test
            z[f'{v}_vs_{mode}_{b}']=j-test
            if b in [20,40] and len(block)==2:
                print('matched',s,v,b,mode,round(test.sum(),2),round((j-test).sum(),2))
        dump(out,'average'+str(len(block)),db,np.ones(len(db),bool),z)
    print('frozen',s,write(out/'manifest.json',dict(inputs=codes,files={p.name:sha(p)for p in out.glob('*.csv')})))
if __name__=='__main__':dict(plan=plan,grade=grade)[sys.argv[1]](sys.argv[2])
