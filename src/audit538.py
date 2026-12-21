"""Offline paired effects with cluster, episode and leave-group-out sensitivities. Reads only graded runs."""
import sqlite3,csv,collections,sys,os
from trace499 import ROOT,Path,sha,hx,put,json
from shop_world import norm
from audit514 import sheet,write
import numpy as np
FOLDER=ROOT/'results/program/536'
OUT=ROOT/'results/program/538'
PLAN=ROOT/'notes/538_pre.md'
NAMES={'home':120,'grid':336,'shop':384}
FIELDS=('win','reward','area','calls','steps','native','tokens','decode','automated','invalid','stuck','examples')
SUMMARY=('win','reward','area','calls','tokens','invalid')
def read(p):return json.loads(p.read_text())
def runfile(d,m,v,draw,mode):
    tag=v+draw if m!='fixed'else 'N0'
    base=FOLDER/d/m/tag
    files=list(p for p in base.glob('*/graded.json')if mode in p.parent.name)
    if len(files)!=1:raise FileNotFoundError((d,m,v,draw,mode,files))
    f=files[0];p=f.parent
    z=read(f)
    assert z['grad']==sha(ROOT/'src/check536.py')and z['verifier']==sha(ROOT/'src/seal511.py')
    assert all(sha(p/k)==h for k,h in z['files'].items())
    j=z['source'];v=tag[0]
    name='_'.join(['agent536',d,m,v,tag[1:],p.name,j])
    orig=ROOT/'runs'/name
    receipt=orig/'complete.json'
    assert sha(receipt)==z['report']
    lock=read(receipt)
    assert lock['job']==j and sha(orig/'rollouts.jsonl')==lock['traces']
    if m!='fixed':
        ids=read(orig/'hashes.json')
        assert 'read536.py'in ids and all(sha(orig/'code'/u)==h for u,h in ids.items())
        arg=read(orig/'args.json')
        if v!='F':
            train=ROOT/'runs'/('_'.join(['practice535',m,v,draw,arg['trained']]))/'complete.json'
            assert lock['training']==sha(train)
        else:assert lock['training']is None and arg['trained']=='0'
    rows=[r for r in sheet(p/'episodes.csv')if r['mode']==mode]
    assert len(rows)==NAMES[d] and len(set(x['case']for x in rows))==NAMES[d]
    assert hx([[r['case'],r['mission'],r['initial']]for r in rows])==z['frame']
    a=np.array([[float(x[q])for q in FIELDS]for x in rows])
    [total]=[r for r in sheet(p/'summary.csv')if r['mode']==mode and r['group']=='all']
    assert np.isfinite(a).all()and all(abs(a[:,i].mean()-float(total[k]))<1.e-7 for i,k in enumerate(FIELDS))
    assert np.array_equal(a[:,0],a[:,0].astype(int))and set(a[:,0])<={0,1}
    return a,rows,dict(file=str(f.relative_to(ROOT)),sha=sha(f),job=j,frame=z['frame'],wall=lock['elapsed'],training=lock['training'])
def membership(d,rows):
    names=[x['case']for x in rows]
    if d=='shop':
        ref=read(ROOT/'results/program/521/split.json')
        f='.bench/shop/corpus_full/train_goals.json'
        assert sha(ROOT/f)==ref['sources'][f]
        src=read(ROOT/f)
        codes={hx(k):hx(norm(src[k]['query']))for k in (ref['groups']['probe']+ref['groups']['bank'])}
        assert names==list(map(hx,ref['groups']['probe']))
        cluster=[codes[i]for i in names];old={codes[hx(k)]for k in ref['groups']['bank']}
        assert len(set(cluster))==154 and len(old&set(cluster))==115
        novel=[g not in old for g in cluster]
    elif d=='home':
        ref=read(ROOT/'results/program/518/split.json')
        def room(k):return k.split('/')[2].split('-')[-1]
        assert names==list(map(hx,ref['groups']['probe']))
        old={room(k)for k in ref['groups']['bank']}
        cluster=[r['room']for r in rows]
        assert cluster==[room(k)for k in ref['groups']['probe']]
        assert len(set(cluster))==46 and len(old&set(cluster))==40
        novel=[g not in old for g in cluster]
    else:
        assert d=='grid'
        cluster=[r['family']for r in rows]
        assert len(set(cluster))==28 and all(cluster.count(t)==12 for t in cluster)
        novel=[bool(int(r['new']))for r in rows]
        # Membership is defined from the full acquisition frame, before success filtering.
    return np.asarray(cluster),np.asarray(novel,dtype=bool)
def load_domain(d,m,draw,arms,modes):
    data={};members={};frame=None
    raw=['NT','NP','NH']+(['NX']if d=='shop'else[])+[v+x for v in arms for x in modes]
    for who in raw:
        v,mode=who
        a,rows,proof=runfile(d,m if v!='N'else 'fixed',v,draw,mode)
        signature=hx([[r[k]for k in ('case','mission','initial','family','room','new','unseen_success')]for r in rows])
        if frame is None:
            frame=signature;groups,novel=membership(d,rows)
            splits={'all':np.ones(len(groups),bool),'novel':novel,'familiar':~novel,
                    'new_text':np.array([int(x['new'])for x in rows],bool),
                    'absent_success':np.array([int(x['unseen_success'])for x in rows],bool)}
        assert frame==signature
        members[who]=proof;data[who]=a
    for v in arms:
        assert len(set(members[v+x]['training']for x in modes))==1
    return data,groups,splits,members
def effects(data,arms,modes):
    pairs={}
    def diff(name,*names):
        if set(names)<=set(data):pairs[name]=sum((1 if i%2==0 else -1)*data[n]for i,n in enumerate(names))
    for x in modes:
        for v,w in [('R','U'),('R','C'),('U','C'),('R','A'),('U','A'),('A','F'),('U','F'),('R','F'),('C','F')]:
            diff(v+'-'+w+'_'+x,v+x,w+x)
        for v in arms:diff(v+x+'-T',v+x,'NT')
        if x in 'PH':
            for v in arms:diff(v+x+'-hash'+x,v+x,'N'+x)
    for v in arms+'N':
        for x,y in ('HP','BM','MP','BH'):
            diff(v+'_'+x+'-'+y,v+x,v+y)
    for v,w in [('R','U'),('R','C'),('U','C'),('R','A'),('U','A'),('A','F'),('U','F'),('R','F')]:
        for x,y in ('HP','BM','MP','BH'):
            diff(v+'-'+w+'_'+x+'-'+y,v+x,w+x,w+y,v+y)
        diff(v+'-'+w+'_three',v+'B',w+'B',w+'M',v+'M',w+'H',v+'H',v+'P',w+'P')
    return pairs
def summarise(d,data,clusters,splits):
    out=[]
    for k,mask in splits.items():
        if not mask.any():continue
        for arm,a in data.items():
            values=a[mask]
            out.append(dict(domain=d,group=k,arm=arm,n=len(values),clusters=len(set(clusters[mask])),wins=int(values[:,0].sum()),
                       **dict(zip(FIELDS,values.mean(0)))))
    return out
def clustermeans(cluster,values,rng):
    tags,idx=np.unique(cluster,return_inverse=True)
    membership=np.eye(len(tags))[idx]
    totals=membership.T@values
    n=membership.sum(0)
    W=rng.multinomial(len(tags),np.ones(len(tags))/len(tags),10000)
    boot=W@totals/(W@n)[:,None]
    drop=(totals.sum(0)-totals)/(n.sum()-n)[:,None]
    return boot,drop
def analyze(d,eff,groups,modes):
    cols=SUMMARY
    # Use one set of draws for every coupled comparison, with independent draws across domains.
    X=np.column_stack([a[:,FIELDS.index(k)]for a in eff.values()for k in cols])
    seed=10538+11*list(NAMES).index(d)
    boot,drop=clustermeans(groups,X,np.random.default_rng(seed))
    independent,_=clustermeans(np.arange(len(groups)),X,np.random.default_rng(seed+1))
    out={}
    for i,name in enumerate(eff):
        for j,metric in enumerate(cols):
            pos=i*len(cols)+j
            out[name,metric]=(X[:,pos].mean(),boot[:,pos],independent[:,pos],drop[:,pos].min(),drop[:,pos].max())
    return out
def report(records):
    out=[]
    if len(records)==len(NAMES):
        combined={}
        for k in records['grid']:
            if not all(k in s for s in records.values()):continue
            v=[z[k]for z in records.values()]
            m,b,e=[np.mean(x,axis=0)for x in list(zip(*v))[:3]]
            lo=m+min(x[3]-x[0] for x in v)/len(v)
            hi=m+max(x[4]-x[0] for x in v)/len(v)
            combined[k]=(m,b,e,lo,hi)
        records['mean']=combined
    for d,M in records.items():
        for (name,metric),(val,b,e,lower,upper)in M.items():
            low,high=np.quantile(b,[.025,.975]);il,ih=np.quantile(e,[.025,.975])
            out.append(dict(domain=d,contrast=name,metric=metric,estimate=val,lo=low,hi=high,
                iid_low=il,iid_high=ih,drop_low=lower,drop_high=upper))
    return out
def evaluate(m,draw,arms,modes,which='all'):
    assert arms in ('UR','URF','URAF','URACF')and modes in ('PH','PMHB','H','P','B','M')
    now=OUT/m/('bank'+draw)/(arms+'_'+modes+'_'+which)
    domains=list(NAMES)if which=='all'else [which]
    proofs={};results={};sums=[];groupset=[];basis=[]
    for d in domains:
        data,clusters,splits,claims=load_domain(d,m,draw,arms,modes)
        proofs[d]=claims
        sums.extend(summarise(d,data,clusters,splits))
        diffs=effects(data,arms,modes)
        # Algebraic check on the named treatment contrast.
        if 'H'in modes and 'P'in modes:
            assert np.allclose(diffs['R-U_H-P'],diffs['R-U_H']-diffs['R-U_P'])
        if modes=='PMHB':
            assert np.allclose(diffs['R-U_three'],diffs['R-U_B-M']-diffs['R-U_H-P'])
        results[d]=analyze(d,diffs,clusters,modes)
        for t in sorted(set(clusters)):
            mask=clusters==t
            for v,D in data.items():
                Y=D[mask]
                groupset.append(dict(domain=d,cluster=hx(t),arm=v,n=len(Y),**dict(zip(FIELDS,Y.mean(0)))))
        for name,E in diffs.items():
            for s,mask in splits.items():
                if not mask.any():continue
                a=E[mask]
                basis.append(dict(domain=d,group=s,contrast=name,n=len(a),positive=int((a[:,0]>0).sum()),
                    negative=int((a[:,0]<0).sum()),**dict(zip(FIELDS,a.mean(0)))))
    intervals=report(results)
    now.mkdir(exist_ok=False,parents=True)
    files={k:write(now/k,v)for k,v in [('comparisons.csv',intervals),('means.csv',sums),('breakdown.csv',basis),('groups.csv',groupset)]}
    pins={str(p.relative_to(ROOT)):sha(p)for p in [Path(__file__),PLAN,ROOT/'src/audit514.py',ROOT/'src/shop_world.py',
        ROOT/'src/trace499.py',ROOT/'results/program/521/split.json',ROOT/'results/program/518/split.json']}
    print('audit',put(now/'receipt.json',dict(proofs=proofs,files=files,pins=pins,job=os.environ['SLURM_JOB_ID'])))
    for x in intervals:
        if x['metric']=='win'and x['contrast']in ('R-U_H-P','R-U_H','R-U_P','R-U_B-M','R-U_three','R-U_B','R-U_M'):
            print(x['domain'],x['contrast'],*[round(100*x[k],2)for k in ('estimate','lo','hi')],flush=True)
if __name__=='__main__':
    os.umask(0o077);evaluate(*sys.argv[1:])

