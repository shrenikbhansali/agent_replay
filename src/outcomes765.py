"""Deployment during a new service release with paired dialogue resampling."""
import sqlite3,sys,os,collections,itertools,functools
import service764 as fit
import answers693 as earlier
from service764 import ROOT,Path,hx,put,load,sha,config,design,src
from answers693 import score,write,np,seq,canonical,released
OUT=ROOT/'results/program/765'
CONDITIONS=tuple(itertools.product(fit.STATES,design.VIEWS))
METRICS=('joint','method','arguments','valid','declared','copy','anycopy','match','closest_service','shared','repeated',
         'new_payload','new_value','inputs','outputs','eos','strict')
DRAWS=10000
def extract(m,orders,arms):
    # Require every fitted and checked record in the specified reporting block.
    for o,v in itertools.product(orders,arms):
        assert (fit.dest(config(m,o,v))/'checked.json').is_file()
    earlier.test()
    seen={};rows=[];fees=[];proof={};overlap=[]
    for o in orders:
        methods,history,questions,gold=earlier.outcomes(o)
        stream=seq(o)
        for v in arms:
            a=config(m,o,v)
            records,z,proof[o+v]=fit.access(a)
            old=v in design.KNOWN
            if old:
                _,orig,z0,ref=design.source(m,o,v)
                assert ref==z['parent']and z0['adapters']==z['adapters']
                priorview={'M':'F','L':'L'}[v]
            assert len(records)==7
            for i,bill in enumerate(z['bills']):
                fees.append(dict(m=m,order=o,job=z['job'],weight=bill['weight'],**bill['train']))
                if not i:continue
                group=records[i-1]
                shown=stream[:i+1]
                bank,items,new,mem=src.state(o,i)
                archive={x['key']:x for x in mem}
                allowed={q for q in methods if methods[q].intersection(shown)}
                assert allowed=={f.split('(')[0]for f in bank}
                ever={canonical(x)for x in items}
                assert ever==set.union(*(history[s]for s in shown))
                values={u for x in items for u in x['args'].values()}
                expected={k for k,y in gold.items()if y['source']in shown}
                assert expected==group['routes'].keys()==group['near'].keys()
                assert seen.setdefault((o,i),hx([group['routes'],group['near']]))==hx([group['routes'],group['near']])
                for k,r in group['routes'].items():
                    g=gold[k];s=g['source'];query=questions[k];di=query['dialogue'];want=canonical(g)
                    demos=[archive[dk]for dk in group['near'][k]]
                    assert len(demos)==2 and s in shown and set(r)==set(design.VIEWS)
                    start=stream.index(s)
                    copies={canonical(x)for x in demos}
                    meta=dict(m=m,order=o,release=i+1,service=s,arrival=start+1,dialogue=di,decision=k,incoming=int(i==start),
                          first=int(query['first']),gap=int(bool(g['gap'])),goal=g['method'],
                          new_payload=int(want not in ever and bool(g['args'])),new_value=int(any(x not in values for x in g['args'].values())),
                          anycopy=int(want in copies),match=int(any(x['method']==g['method']for x in demos)),
                          closest_service=int(demos[0]['at']==start),shared=int(len(methods[g['method']])>1),
                          repeated=int(any(q in shown[:start]for q in methods[g['method']])))
                    assert not meta['new_value']or meta['new_payload']
                    if meta['new_payload']:assert not meta['anycopy']
                    for when,w in CONDITIONS:
                        p=group['answers'][when][r[w]]
                        assert seen.setdefault((o,i,k,w),p['digest'])==p['digest']
                        op,args,out=score(p,g,allowed)
                        candidate=canonical(dict(method=op,args=args))if args is not None else ''
                        rows.append(dict(**meta,policy=v,phase=when,view=w,guess=op,copy=int(w=='L'and candidate in copies),
                                inputs=p['inputs'],outputs=p['outputs'],digest=p['digest'],**out))
                        if old and w==priorview and when=='after'and k in orig[i]['routes']:
                            rr=orig[i]['routes'][k];q=orig[i]['proposals'][rr['prompt']]
                            assert r[w]==rr['prompt']and p['digest']==q['digest']and p['inputs']==q['inputs']
                            assert w!='L'or group['near'][k]==rr['examples']
                            op0,args0,out0=score(q,g,allowed)
                            overlap.append(dict(m=m,order=o,policy=v,release=i+1,view=w,decision=k,
                                 texts=int(p['text']==q['text']),calls=int((op,args)==(op0,args0)),
                                 change=out['joint']-out0['joint'],initial=out0['joint'],current=out['joint']))
                if old:assert set(orig[i]['routes'])=={k for k in expected if i==7 or gold[k]['source']==shown[-1]}
            print('read',m,o,v,len(rows),len(overlap),flush=True)
    return rows,fees,proof,overlap
def group(x):
    labels=['mixed','incoming'if x['incoming']else 'earlier']
    if x['release']==8:labels+=['last','last_incoming'if x['incoming']else'last_earlier']
    for label in labels:
        yield label,'all'
        if x['new_payload']:yield label,'novel'
        if x['new_value']:yield label,'value'
@functools.lru_cache(None)
def weights(s,ids):
    assert len(ids)==32
    rng=np.random.default_rng(int(hx(['765draw',s,ids])[:14],16))
    return np.vstack([np.ones((1,len(ids))),rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=DRAWS)])
def state(vals):
    return ('neither','L','F','both')[int(vals[0])*2+int(vals[1])]
def point(x):
    finite=np.isfinite(x[1:]);n=int(finite.sum())
    # Show how many replicates have the complete scheduled set of eligible service means.
    lo,hi=np.quantile(x[1:][finite],[.025,.975])if n>=.95*DRAWS else ('','')
    return dict(value=float(x[0]),lo=lo,hi=hi,valid_draws=n)
def contrasts(arms,x):
    out={}
    for v in arms:
        a,b,c,d=x[v].T
        out.update({v+'.pre':b-a,v+'.post':d-c,v+'.withdraw':(b-a)-(d-c),v+'.Fgain':c-a,v+'.Lgain':d-b})
        for idx,(when,w)in enumerate(CONDITIONS):out[v+'.'+w+'.'+when]=x[v][:,idx]
    if set('LP')<=set(arms):
        for when in ('pre','post','withdraw'):out['L-P.'+when]=out['L.'+when]-out['P.'+when]
    if set('MLBP')<=set(arms):
        for k,ix,jx in [('before',1,0),('after',3,2)]:
            out['L.L-M.F.'+k]=x['L'][:,ix]-x['M'][:,jx]
            for u,y in [('M',jx),('L',ix)]:
                out['B.'+u+'-'+u+'.'+k]=x['B'][:,y]-x[u][:,y]
            for v in ('M','P','B'):
                out[v+'.L-L.L.'+k]=x[v][:,ix]-x['L'][:,ix]
    return out

def aggregate(m,orders,arms,rows):
    # One cell comprises all policy histories, both views and both checkpoints at one decision time.
    cases=collections.defaultdict(dict);panels=collections.defaultdict(lambda:collections.defaultdict(list))
    service_ids=collections.defaultdict(set);meta={};combo=list(itertools.product(arms,CONDITIONS))
    assert METRICS[0]=='joint'
    for r in rows:
        o,i,s,d,k=r['order'],r['release'],r['service'],r['dialogue'],r['decision']
        cell=o,i,s,d,k
        cond=r['policy'],(r['phase'],r['view'])
        if cell not in meta:
            meta[cell]=r
            for label in group(r):panels[label][o,i,s].append((d,k))
        assert meta[cell]['new_payload']==r['new_payload']and meta[cell]['new_value']==r['new_value']
        service_ids[s].add(d)
        assert cond not in cases[cell]
        cases[cell][cond]=[r[x]for x in METRICS]
    assert all(len(xx)==len(combo)for xx in cases.values())and len(service_ids)==8
    assert all(len(v)==32 for v in service_ids.values())
    arr={k:np.asarray([v[c]for c in combo],dtype=float)for k,v in cases.items()}
    summaries=[];estimates=[];transitions=[];pairs=[];within={};blocks=[]
    def report(base,means,joint):
        assert np.allclose(means[:,0],joint[0])
        for (v,(t,w)),q in zip(combo,means,strict=True):
            summaries.append(dict(**base,policy=v,phase=t,view=w,**dict(zip(METRICS,q,strict=True))))
        z=contrasts(arms,{v:joint[:,4*j:4*j+4]for j,v in enumerate(arms)})
        for label,x in z.items():
            estimates.append(dict(**base,contrast=label,**point(x)))
        if base['panel']in ('incoming','earlier'):within[base['panel'],base['part'],base['order']]=z
    for (panel,part),tasks in sorted(panels.items()):
        order_steps=collections.defaultdict(lambda:collections.defaultdict(list));cnt=collections.Counter()
        ncases=collections.defaultdict(set);ndiag=collections.defaultdict(set)
        for (o,i,s),units in sorted(tasks.items()):
            raw=collections.defaultdict(list);cross=collections.Counter()
            for d,k in units:
                x=arr[o,i,s,d,k]
                raw[d].append(x);cnt[o]+=1
                ncases[o].add(k);ndiag[o].add(d)
                for j,v in enumerate(arms):
                    pre,post=x[4*j:4*j+2,0],x[4*j+2:4*j+4,0]
                    cross[v,state(pre),state(post)]+=1
            details=dict(m=m,panel=panel,part=part,order=o,release=i,service=s,n=len(units),dialogues=len(raw))
            for (v,b,a),n in sorted(cross.items()):
                transitions.append(dict(**details,policy=v,before=b,after=a,count=n))
            ids=tuple(sorted(service_ids[s]));mask=np.array([d in raw for d in ids])
            keep=weights(s,ids)[:,mask]
            denom=keep.sum(1,keepdims=True)
            values=np.asarray([np.mean(raw[d],0)for d in ids if d in raw])
            boot=(keep@values[:,:,0])/np.where(denom>0,denom,np.nan)
            means=values.mean(0)
            assert np.allclose(means[:,0],boot[0])
            for (v,(when,w)),vec in zip(combo,means,strict=True):
                blocks.append(dict(**details,policy=v,phase=when,view=w,**dict(zip(METRICS,vec,strict=True))))
            order_steps[o][i].append((means,boot))
        def avg(cells):
            assert cells
            return tuple(np.mean([x[j]for x in cells],0)for j in range(2))
        def scope(order):
            t=[order]if order!='pool'else sorted(order_steps)
            return dict(m=m,panel=panel,part=part,order=order,n=sum(cnt[k]for k in t),
                        unique=len(set().union(*(ncases[k]for k in t))),dialogues=len(set().union(*(ndiag[k]for k in t))),
                        releases=sum(len(order_steps[k])for k in t),services=sum(len(p)for k in t for p in order_steps[k].values()))
        grand=[]
        for o,steps in sorted(order_steps.items()):
            if part=='all':
                assert len(steps)==(1 if 'last'in panel else 7)
                for i,z in steps.items():
                    assert len(z)==(1 if 'incoming'in panel else i-1 if 'earlier'in panel else i)
            m0,x0=avg([avg(z)for z in steps.values()]);report(scope(o),m0,x0);grand.append((m0,x0))
        if part=='all':
            assert set(order_steps)==set(orders)
            if panel=='last':assert scope('pool')['unique']==520
        report(scope('pool'),*avg(grand))
        print('grade',panel,part,scope('pool')['n'],flush=True)
    for (_,part,o),q in within.items():
        if ('incoming',part,o)not in within or ('earlier',part,o)not in within:continue
        if q is not within['incoming',part,o]:continue
        for label,x in q.items():
            y=within['earlier',part,o][label]
            pairs.append(dict(m=m,part=part,order=o,contrast=label,**point(x-y)))
    return dict(levels=summaries,effects=estimates,changes=pairs,cross=transitions,blocks=blocks)
def run(m,orders,arms):
    assert m in ('olmo1','olmo7')and orders in ('1','12345')and arms in ('B','MLBP')
    dest=OUT/m/(orders+'_'+arms)
    assert not dest.exists()
    rows,fees,proof,overlap=extract(m,orders,arms)
    tables=aggregate(m,orders,arms,rows)
    if overlap:tables['overlap']=overlap
    dest.mkdir(exist_ok=False,parents=True)
    files={name:write(dest/(name+'.csv'),values)for name,values in dict(cases=rows,fees=fees,**tables).items()}
    code={str(p.relative_to(ROOT)):sha(p)for p in [Path(q).resolve()for q in (__file__,earlier.__file__,fit.__file__,design.__file__)]}
    print('verified',put(dest/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],history=proof,code=code,files=files)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
