"""Identical pre-update cohorts, intervention effects, access contrasts and conditional transitions."""
import sqlite3,os,sys,collections,itertools,functools
import fork774 as fork
import grade712 as grade
from fork774 import design,src,hx,sha,put,load,config,ROOT,Path,frozen
from grade712 import write,np
from set774 import GROUPS
OUT=ROOT/'results/program/775'
SIZES=[12,13,12,13]
DRAWS=10000
def arms(m,key):
    assert key in ('all','main')
    return GROUPS[key]
def score(pred,g,archive):
    op,z=grade.check(pred,g)
    copied=0
    if z['valid']:
        args=grade.parse(pred)[1]
        copied=int(src.call(dict(action=op,args=args))in archive)
    return dict(joint=z['joint'],method=z['method'],args=z['arguments'],valid=z['valid'],copied=copied,
                inputs=pred['inputs'],outputs=pred['outputs'])
def collect(m,branches):
    assert all((fork.dest(config(m,u))/'checked.json').exists()for u in branches)
    prior,root,origin=frozen.access(design.base.parent(m))
    grades=grade.tape();grade.test()
    receipts=dict(before=origin);rows=[];fees=[];audit=[]
    sources={}
    for v in branches:
        after,z,ref=fork.access(config(m,v));receipts[v]=ref
        assert z['history']==origin and len(after)==3
        sources[v]=after
        for i,q in enumerate(z['bills'],start=1):
            assert q['start']==root['adapters'][i-1]
            fees.append(dict(model=m,arm=v,before=q['start'],after=z['adapters'][i-1],original=q['original'],
                  identical=int(q['matches']),**q['train'],**{'eval_'+j:k for j,k in q['ask'].items()}))
    for i in range(1,4):
        views={'before':prior[i-1],**{v:s[i-1]for v,s in sources.items()}}
        _,expected=design.questions(i)
        assert set(expected)=={k for k,g in grades.items()if g['at']<=i}
        calls={src.call(x)for x in src.old.state(i)[1]}
        retained={src.call(x)for x in src.memory(i)}
        assert retained<=calls
        for key,mapping in sorted(expected.items()):
            g=grades[key];gold=src.call(g)
            base=dict(model=m,release=i+1,key=key,api=hx(g['action']),source=g['at']+1,incoming=int(g['at']==i),
                     empty=int(not g['args']),known=int(gold in calls),stored=int(gold in retained))
            digests={};flags={}
            for v,stage in views.items():
                info={}
                for u,k in mapping.items():
                    assert u in design.VIEWS and stage['routes'][key][u]==k
                    x=stage['proposals'][k]
                    assert digests.setdefault(u,x['digest'])==x['digest']
                    for f,z in score(x,g,retained).items():info[u+'_'+f]=z
                    if i==3 and v=='B':
                        y=prior[-1]['proposals'][k]
                        assert y['digest']==x['digest']
                        audit.append(dict(key=key,view=u,same=int(x['text']==y['text']),samehash=int(x['digest']==y['digest']),
                                   original=score(y,g,retained)['joint'],branch=info[u+'_joint']))
                state=info['D_joint']+2*info['R_joint']
                if v=='before':base['witness']=state
                flags[v]=dict(**base,arm=v,state=state,**info)
            rows.extend(flags.values())
    assert len(rows)==1792*(1+len(branches))
    return rows,fees,receipts,audit
def metrics(r):
    d=r['D_joint'];t=r['R_joint']
    return dict(D=d,R=t,V=t-d,V_method=r['R_method']-r['D_method'],V_args=r['R_args']-r['D_args'],both=d*t,neither=(1-d)*(1-t),Donly=d*(1-t),Ronly=t*(1-d),
      D_method=r['D_method'],R_method=r['R_method'],D_args=r['D_args'],R_args=r['R_args'],D_copy=r['D_copied'],R_copy=r['R_copied'],
      D_valid=r['D_valid'],R_valid=r['R_valid'],D_tokens=r['D_inputs']+r['D_outputs'],R_tokens=r['R_inputs']+r['R_outputs'])
def contrasts(branches):
    names=('before',)+tuple(branches)
    diff=[('A','M'),('V','U'),('A','B'),('M','B'),('V','B'),('U','B')]
    z={x+'-'+y:{x:1,y:-1}for x,y in diff if x in names and y in names}
    for v in branches:z[v+'-before']={v:1,'before':-1}
    if all(k in names for k in 'AMUV'):z['role']=dict(A=1,M=-1,U=1,V=-1)
    return z
def groups(r):
    cell='incoming'if r['incoming']else'earlier'
    out=['all',cell]
    sub='empty'if r['empty']else'repeated'if r['known']else'novel'
    for name in ('all',cell):
        out.extend([name+'_'+sub,name+('_stored'if r['stored']else'_absent')])
    return out
def analyze(m,branches,records):
    tabs=collections.defaultdict(dict)
    for r in records:
        t=(r['release'],r['key'])
        assert r['arm']not in tabs[t]
        tabs[t][r['arm']]=r
    assert len(tabs)==1792
    cohort=collections.defaultdict(set);flat=[];cells=collections.defaultdict(lambda:collections.defaultdict(lambda:collections.defaultdict(list)))
    transitions=collections.Counter()
    names=('before',)+tuple(branches)
    measures=list(metrics(records[0]))
    for (i,k),block in sorted(tabs.items()):
        assert set(block)==set(names)
        x=block['before'];api=x['api'];cohort[x['source']].add(api)
        mat=np.asarray([list(metrics(block[v]).values())for v in names],float)
        for g in groups(x):
            cells[g][i][api].append(len(flat))
            for v in names:transitions[g,v,x['witness'],block[v]['state']]+=1
        flat.append(mat)
    flat=np.stack(flat)
    assert all(len(cohort[i+1])==n for i,n in enumerate(SIZES))
    keys=sorted(set.union(*cohort.values()))
    assert len(keys)==50
    idx={k:j for j,k in enumerate(keys)}
    rng=np.random.default_rng(11759)
    freq=np.zeros((DRAWS,50))
    for i,n in enumerate(SIZES,1):
        freq[:,[idx[k]for k in sorted(cohort[i])]]=rng.multinomial(n,[1/n]*n,DRAWS)
    comp=contrasts(branches)
    means=[];effects=[];individual=[];change=[]
    labels=['neither','direct','retrieve','both']
    metrics_id={s:j for j,s in enumerate(measures)}
    k0=[metrics_id[k]for k in ('D','R','V','both','neither','D_method','R_method','V_method','D_args','R_args','V_args','D_valid','R_valid')]
    plans={};blocks={}
    for group,stages in sorted(cells.items()):
        api=np.zeros((50,len(names),len(measures)));mass=np.zeros(50)
        count=0
        for i,split in sorted(stages.items()):
            ids=sorted(split);w=1/(len(split)*len(stages))
            total=sum(map(len,split.values()));count+=total
            center=[]
            for op in ids:
                h=flat[split[op]].mean(axis=0)
                api[idx[op]]+=h*w;mass[idx[op]]+=w;center.append(h)
            avg=np.mean(center,axis=0)
            for j,name in enumerate(names):
                individual.append(dict(model=m,group=group,release=i,n=total,apis=len(split),arm=name,**dict(zip(measures,avg[j]))))
        assert abs(mass.sum()-1)<1e-8
        base=dict(model=m,group=group,apis=int((mass>0).sum()),n=count,stages=len(stages))
        val=api.sum(0)
        for j,v in enumerate(names):
            means.append(dict(**base,arm=v,**dict(zip(measures,val[j])),worst=float(min(val[j,:2]))))
            for u,y in enumerate(labels):
                counts=[transitions[group,v,u,vv]for vv in range(4)]
                pop=sum(counts)
                for vv,t in enumerate(labels):
                    change.append(dict(**base,arm=v,before=y,after=t,original=pop,count=counts[vv],
                              proportion=counts[vv]/pop if pop else''))
        blocks[group]=base
        if group in ('all','incoming','earlier'):
            assert np.allclose(freq@mass,1)
            assert count=={'all':1792,'incoming':608,'earlier':1184}[group]
            plans[group]=api[:,:,k0]
    plans['earlier-incoming']=plans['earlier']-plans['incoming']
    blocks['earlier-incoming']=dict(blocks['all'],group='earlier-incoming')
    for group,data in plans.items():
        for contrast,terms in comp.items():
            aligned=sum(data[:,names.index(v)]*r for v,r in terms.items())
            s=aligned.sum(0);lo,hi=np.quantile(freq@aligned,[.025,.975],axis=0)
            for j,k in enumerate(k0):
                effects.append(dict(**blocks[group],contrast=contrast,metric=measures[k],value=s[j],lo=lo[j],hi=hi[j]))
    return dict(means=means,effects=effects,stage=individual,transitions=change)
def pins():
    return {p.name:sha(p)for p in map(Path,[__file__,fork.__file__,design.__file__,design.DOC,grade.__file__,fork.loss774.__file__,ROOT/'src/set774.py'])}
def records(m,branches):
    result=[]
    for v in branches:
        a=config(m,v)
        r=load(fork.dest(a)/'checked.json')
        d,z=fork.origin(a,r['job'])
        for i,rec in enumerate(load(d/'results.json')):
            rows=rec['trace'];norm=[q['grad']for q in rows]
            for j in range(8):
                t={key:sum(x[key][j]for x in rows)for key in ('raw','weighted','mass','size')}
                result.append(dict(model=m,arm=v,release=i+2,arrival='incoming'if j>=4 else'earlier',
                    view='R'if j%4>=2 else'D',part='continuation'if j%2 else'method',steps=len(rows),
                    clipped=sum(x>1 for x in norm),mean_norm=sum(norm)/len(norm),zero=sum(x['zero']for x in rows),**t))
            if v=='B':
                import fork760 as original
                q,old,proof=original.access(original.config(m,'B'))
                print('original repeat',i,old['adapters'][i]==z['adapters'][i],flush=True)
    return result
def main(m,key):
    sig=pins();branches=arms(m,key)
    rows,fees,certs,audit=collect(m,branches)
    tables=analyze(m,branches,rows)
    docs=dict(cases=rows,fees=fees,updates=records(m,branches),**tables)
    if audit:
        assert len(audit)==1600
        docs['repeat']=audit
        print('repeat',sum(x['same']for x in audit),sum(x['original']!=x['branch']for x in audit),flush=True)
    assert sig==pins()
    loc=OUT/m/key;loc.mkdir(exist_ok=False,parents=True)
    files={k:write(loc/(k+'.csv'),v)for k,v in docs.items()}
    print('verified',put(loc/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],pins=sig,models=certs,files=files,branches=branches,draws=DRAWS)))
if __name__=='__main__':
    os.umask(0o077);main(*sys.argv[1:])
