"""Test matching prior practice to the deployment bank without observing a query's skill."""
import sqlite3,csv,os,sys,time,collections,itertools,math,functools
import serve813 as fitted
from serve813 import ROOT,Path,hx,sha,put,load,plan,orig,t,study,config,AGENTS,FITS,POLICIES,PAIRS,controls
import compare809 as ref
from compare809 import write,syntax,np
OUT=ROOT/'results/program/814'
RULES=plan.RULES
MODELS=('aligned','reverse')+AGENTS
FIELDS=tuple(ref.FIELDS)+('read','right','inside')
DRAWS=10000
def forms(p):
    return ('D','RE','RW','GE','GW')+(('LE','LW','HE','HW')if p.startswith('L')else())
CONDS=tuple(p+'.'+v for p in MODELS for v in forms(p))
@functools.lru_cache(None)
def source(p,bank):
    return bank if p=='aligned'else plan.reverse(bank)if p=='reverse'else p
def deployment(v,queries):
    if v=='D':return 'D'
    if v.startswith(('G','H')):
        if not queries[v[-1]]['show']:return 'D'
        return ('R'if v[0]=='G'else'L')+v[-1]
    return v
def seal(m):
    choices,policy,doc=plan.read()
    stamps={};runs={};cost=[]
    for p in POLICIES:
        a=config(m,p);trials,info,r,stamp=fitted.access(a)
        runs[p]=trials;stamps[p]=stamp
        env=load(fitted.folder(a,info['job'])/'environment.json')
        old=info['parent']
        bill=dict(model=m,history=p,training=old['job'],training_device=old['device'],
                  serving=info['job'],serving_device=env['gpu'],elapsed=info['elapsed'])
        for v in ('inputs','outputs','steps','padded'):bill['practice_'+v]=sum(x[v]for x in old['bills'])
        for v in ('distinct','inputs','outputs','padded','width'):bill['evaluation_'+v]=info['served'][v]
        cost.append(bill)
        assert len(trials['routes'])==800*len(study.plans(study.family(p)))
    assert len(stamps)==13 and {q['practice_steps']for q in cost}=={264}
    assert len({q['practice_outputs']for q in cost})==1
    pins={str(f.resolve().relative_to(ROOT)):sha(f)for f in (Path(__file__),Path(ref.__file__),Path(fitted.__file__),Path(syntax.__file__))}
    return (choices,policy),runs,cost,dict(runs=stamps,release=doc,scripts=pins)
def make_cases(choices,policy,truth):
    mem,requests=plan.available()
    assert set(truth)==set(requests)and len(truth)==800
    taught={orig.call(x)for x in orig.old.state(3)[1]}
    records=[];index=[]
    for bank in PAIRS:
        keep={u:mem[u]for u in policy['policies'][bank]['ids']}
        methods={x['action']for x in keep.values()}
        archived={orig.call(x)for x in keep.values()}
        assign=plan.design.assignments(bank)
        assert len(keep)==64 and len(methods)==32
        stats=[]
        for k in sorted(requests):
            g=truth[k];a=g['action'];api=hx(a);at=g['at'];y=orig.call(g)
            paired=api in assign;inside=a in methods
            assert (not paired and inside)or (paired and inside==(assign[api]['sign']==1))
            grp='incoming'if at==3 else'paired'if paired else'unpaired'
            cluster='p%d_%d'%(at,assign[api]['pair'])if paired else('u'if at<3 else'i'+api)
            z=dict(bank=bank,key=k,api=api,start=at+1,group=grp,cluster=cluster,inside=int(inside),
                   exact=int(y in archived),repeat=int(y in taught),empty=int(not g['args']),
                   novel=int(bool(g['args'])and y not in taught))
            for rule in RULES:
                x=choices[bank][rule][k];neighbors=[keep[w]for w in x['keys']]
                hit=any(u['action']==a for u in neighbors);same=any(orig.call(u)==y for u in neighbors)
                assert not hit or inside
                z[rule+'_read']=int(x['show'])
                z[rule+'_hit']=int(hit);z[rule+'_same']=int(same)
                z[rule+'_similarity']=x['similarity']
            records.append(z);stats.append(z)
        assert collections.Counter(q['group']for q in stats)==dict(incoming=208,paired=576,unpaired=16)
        assert sum(z['inside']for z in stats)==512 and sum(z['novel']for z in stats)==158
        for rule in RULES:
            for group in ('all','inside','outside','paired','incoming','unpaired','novel'):
                rows=[x for x in stats if group=='all'or group==x['group']or (group=='novel'and x['novel'])or
                      (group=='inside'and x['inside'])or(group=='outside'and not x['inside'])]
                n=len(rows)
                sent=sum(x[rule+'_read']for x in rows);hit=sum(x[rule+'_hit']for x in rows)
                both=sum(x[rule+'_read']*x[rule+'_hit']for x in rows)
                index.append(dict(bank=bank,rule=rule,group=group,n=n,shows=sent,contains=hit,both=both,
                      rate=sent/n,coverage=hit/n,precision=both/sent if sent else None,
                      sensitivity=both/hit if hit else None,
                      specificity=(n-hit-sent+both)/(n-hit)if n>hit else None,
                      threshold=policy['policies'][bank]['policy'][rule]['threshold']))
    return records,index
def collect(m):
    # All 13 trials must be sealed before any grading label is read.
    (choices,policy),runs,cost,proof=seal(m)
    syntax.test();truth=syntax.tape()
    mem,requests=plan.available()
    records,index=make_cases(choices,policy,truth)
    archive={p:{orig.call(mem[w])for w in v['ids']}for p,v in policy['policies'].items()}
    scores=[];checks={}
    for z in records:
        k=z['key'];bank=z['bank'];path=bank+'|'+k;g=truth[k]
        q={w:choices[bank][w][k]for w in RULES}
        targets={w:{orig.call(mem[i])for i in q[w]['keys']}for w in RULES}
        seen={};values=[]
        for p in MODELS:
            agent=source(p,bank)
            r=runs[agent];route=r['routes'][path]
            for v in forms(p):
                w=deployment(v,q)
                key=route[w];x=r['proposals'][key]
                assert seen.setdefault(w,(key,x['digest']))==(key,x['digest'])
                if w=='D':
                    assert checks.setdefault((agent,k),key)==key
                show=int(w!='D')
                vals=ref.metrics(x,g,archive[bank],targets[w[-1]]if show else set())
                values.append(vals+[show,z[w[-1]+'_hit']if show else 0,z['inside']])
        scores.append(values)
    assert len(checks)==800*len(POLICIES)
    return records,index,np.asarray(scores,dtype=np.float64),cost,proof
def boot(rows):
    blocks=sorted({z['cluster']for z in rows})
    assert len(blocks)==32 and 'u'in blocks
    rng=np.random.default_rng(11811)
    w=np.ones((DRAWS,len(blocks)),dtype=np.float64)
    for k in ('p0','p1','p2','i'):
        idx=[i for i,v in enumerate(blocks)if v.startswith(k)]
        n=len(idx);assert n==(13 if k=='i'else 6)
        w[:,idx]=rng.multinomial(n,[1/n]*n,size=DRAWS)
    assert np.all(w.sum(axis=1)==32)
    return np.array([blocks.index(z['cluster'])for z in rows]),w
def contrasts():
    comp={}
    def diff(name,x,y):
        assert x in CONDS and y in CONDS and x!=y
        comp[name]=(x,y)
    for v in forms('aligned'):
        diff('alignment.'+v,'aligned.'+v,'reverse.'+v)
    for k in ('aligned','reverse','BE','BW','RE','RW'):
        for v in ('GE','GW','RE','RW'):
            diff(k+'.benefit.'+v,k+'.'+v,k+'.D')
        for v in RULES:
            diff(k+'.gate.'+v,k+'.G'+v,k+'.R'+v)
        diff(k+'.upgrade','%s.GE'%k,'%s.GW'%k)
    for q in ('D.D','BW.D','BE.D','RW.RW','RE.RE','LW.LW','LE.LE','LE.HE','LW.HW','RW.RE','RW.GE','RE.GE',
              'BW.RW','BW.RE','BW.GW','BW.GE','BE.RW','BE.RE','BE.GW','BE.GE'):
        for v in ('GE','RE'):
            diff('target.'+v+'-'+q,'aligned.'+v,q)
    return comp
def report(m,rows,raw):
    assert raw.shape==(4800,len(CONDS),len(FIELDS))
    assert np.isfinite(raw).all()
    comp=contrasts()
    c1=[CONDS.index(x)for x,y in comp.values()]
    c2=[CONDS.index(y)for x,y in comp.values()]
    cols=[FIELDS.index(x)for x in ('joint','method','arguments','valid','tokens','read')]
    metrics=[FIELDS[i]for i in cols]
    effects=[];means=[];per=[];api=[]
    labels,weights=boot(rows)
    tab=collections.defaultdict(list);groups=collections.defaultdict(list)
    for i,x in enumerate(rows):
        g=x['group'];ps='supported'if x['inside']else'unsupported'
        cats=['all',g,ps]
        if g!='incoming':cats.append('earlier')
        if g=='paired':cats.append('paired_'+ps)
        if x['novel']:cats+=['novel',g+'_novel']
        cats+=['shown'if x['E_read']else'withheld']
        if x['E_read']:cats+=['correct_read'if x['E_hit']else'incorrect_read']
        for name in cats:groups[name].append(i)
        tab[(x['bank'],x['api'])].append(i)
    assert len(tab)==300 and len(groups['novel'])==6*158
    def record(dest,base,y):
        for c,u in zip(CONDS,y,strict=True):
            dest.append(dict(**base,system=c,**dict(zip(FIELDS,u,strict=True))))
    for (p,a),idx in sorted(tab.items()):
        entry=rows[idx[0]];assert len(idx)==16
        record(api,dict(model=m,bank=p,api=a,start=entry['start'],group=entry['group'],cluster=entry['cluster'],
                         retained=entry['inside'],n=len(idx)),raw[idx].mean(axis=0))
    for name,idx in groups.items():
        if not idx:continue
        n=len(idx)
        q=dict(model=m,group=name,n=n,queries=len({rows[i]['key']for i in idx}),apis=len({rows[i]['api']for i in idx}))
        y=raw[idx];center=y.mean(axis=0)
        record(means,q,center)
        for p in list(PAIRS)+list('123'):
            sub=[i for i in idx if rows[i]['bank'].endswith(p)]
            if sub:record(per,dict(model=m,group=name,plan=p,n=len(sub)),raw[sub].mean(axis=0))
        # Sum repeats within one API or paired cluster before applying shared counts.
        w=labels[idx];cnt=np.bincount(w,minlength=weights.shape[1])
        ratio=weights@cnt;ok=ratio>0
        assert ok.all()or name.endswith('_novel')
        mass=weights[ok]/ratio[ok,None]
        sums=np.zeros((len(cnt),len(CONDS),len(cols)),dtype=np.float64)
        np.add.at(sums,w,y[:,:,cols])
        samples=(mass@sums.reshape(len(cnt),-1)).reshape(len(mass),len(CONDS),len(cols))
        for t,(code,(x,y))in enumerate(comp.items()):
            i,j=c1[t],c2[t]
            vals=center[i,cols]-center[j,cols]
            if code=='alignment.D'and name in ('all','paired','unpaired','earlier','incoming','novel'):
                assert np.abs(vals).max()<1e-8
            delta=samples[:,i]-samples[:,j]
            ci=np.percentile(delta,[2.5,97.5],axis=0)if np.count_nonzero(cnt)>1 else None
            for k,h in enumerate(metrics):
                effects.append(dict(**q,contrast=code,high=x,low=y,metric=h,value=vals[k],
                              lo=ci[0,k]if ci is not None else None,hi=ci[1,k]if ci is not None else None,
                              draws=len(mass)if ci is not None else 0))
    return dict(means=means,effects=effects,plans=per,api=api)
def main(m):
    tic=time.monotonic()
    rows,index,raw,cost,proof=collect(m)
    stats=report(m,rows,raw)
    p=OUT/m;p.mkdir(exist_ok=False,parents=True)
    results={name:write(p/(name+'.csv'),data)for name,data in dict(**stats,training=cost,routing=index,cases=rows).items()}
    np.save(p/'scores.npy',raw,allow_pickle=False)
    results['scores']=sha(p/'scores.npy')
    print('sealed',put(p/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],model=m,inputs=proof,elapsed=time.monotonic()-tic,
                         results=results,conditions=CONDS,metrics=FIELDS,seed=11811,draws=DRAWS)))
if __name__=='__main__':os.umask(0o077);main(*sys.argv[1:])
