"""Matched displays in dialogue. Aggregate repeated presentations within the service curricula."""
import sqlite3,sys,os,collections,itertools,functools
import pair867 as fit
import answers693 as grade
import outcomes765 as old
from pair867 import ROOT,Path,hx,put,sha,load,config,design
from answers693 import score,write,np,seq,canonical
from join866 import ALL,CELLS
OUT=ROOT/'results/program/868'
METRICS=('joint','method','arguments','valid','declared','copy','eos','strict','inputs','outputs')
MODES=list(itertools.product(ALL,CELLS))
def read(m,orders):
    assert orders in ('1','12345')
    # Score only after every expected model in a block has received independent token checks.
    assert all((fit.dest(config(m,o,v))/'checked.json').is_file()for o,v in itertools.product(orders,ALL))
    grade.test()
    proof={};meta={};results={};fees=[];duplicates=[]
    for o in orders:
        data={};agent={}
        for v in ALL:
            data[v],agent[v],proof[o+v]=fit.access(config(m,o,v))
            assert len(data[v])==7
            if v!='B':assert agent[v]['parent']==proof[o+'B']
            for bill in agent[v]['bills']:
                i=bill['i'];t=bill['train']
                if i:
                    base='B'if v in 'PQ'or i==1 else v
                    assert agent[base]['adapters'][str(i-1)]==bill['start']
                fees.append(dict(m=m,order=o,policy=v,job=agent[v]['job'],before=bill['start'],after=bill['end'],**t))
        for u,v in ('XP','YQ'):
            a,b=agent[u],agent[v]
            assert a['bills'][0]['start']==b['bills'][0]['start']
            assert all(r['train']==s['train']for r,s in zip(a['bills'],b['bills'],strict=True))
            q=data[u][0]['answers'];p=data[v][0]['answers']
            assert set(q)==set(p)
            duplicates.append(dict(m=m,order=o,pair=u+v,n=len(p),same=int(a['adapters']['1']==b['adapters']['1']),
                        raw=sum(p[k]['text']!=q[k]['text']for k in p)))
        methods,hist,questions,gold=grade.outcomes(o)
        roster=seq(o)
        for i in range(1,8):
            visible=roster[:i+1]
            bank,items,new,mem=design.state(o,i)
            archive={r['key']:r for r in mem}
            allowed={k for k in methods if methods[k].intersection(visible)}
            assert allowed=={q.split('(')[0]for q in bank}
            ever={canonical(x)for x in items}
            assert ever==set.union(*(hist[s]for s in visible))
            group={v:data[v][i-1]for v in ALL};base=group['B']
            assert all(x['routes']==base['routes']and x['near']==base['near']for x in group.values())
            for k,links in base['routes'].items():
                q=questions[k];g=gold[k];s=g['source'];di=q['dialogue']
                assert s in visible and set(links)==set(CELLS)
                demos=[archive[u]for u in base['near'][k]]
                assert len(demos)==2 and all(z['dialogue']!=di for z in demos)
                copies={canonical(x)for x in demos}
                rid=(o,i+1,s,di,k)
                assert rid not in meta
                fresh=int(bool(g['args'])and canonical(g)not in ever)
                assert not fresh or canonical(g)not in copies
                meta[rid]=dict(m=m,order=o,release=i+1,service=s,dialogue=di,decision=k,
                      incoming=int(s==roster[i]),novel=fresh,match=int(any(y['method']==g['method']for y in demos)),
                      copied=int(canonical(g)in copies),gap=int(bool(g['gap'])))
                values=[]
                for v,c in MODES:
                    h=links[c];p=group[v]['answers'][h]
                    assert p['digest']==base['answers'][h]['digest']
                    op,args,out=score(p,g,allowed)
                    value=canonical(dict(method=op,args=args))if args is not None else ''
                    out.update(inputs=p['inputs'],outputs=p['outputs'],copy=int(c.endswith('R')and value in copies))
                    assert out['joint']==out['method']*out['arguments']<=out['valid']
                    values.append([out[u]for u in METRICS])
                results[rid]=np.asarray(values,dtype=np.float64)
                assert results[rid].shape==(20,len(METRICS))
        print('read',m,o,len(results),flush=True)
    return results,meta,proof,fees,duplicates
def contrasts(x):
    # Last two axes index policy and deployment in that order, including a possible draw axis.
    assert x.shape[-2:]==(5,4)and ALL=='BXYPQ'and CELLS==('FD','FR','LD','LR')
    b,u,v,p,q=np.moveaxis(x,-2,0)
    out={}
    for name,left,right in [('carry',u,v),('local',p,q),('mixed',b,(u+v)/2)]:
        diff=left-right
        out[name+'.mean']=diff.mean(axis=-1)
        if name!='mixed':
            out[name+'.joint']=(diff[...,0]-diff[...,1]-diff[...,2]+diff[...,3])/4
            out[name+'.list']=(diff[...,2]-diff[...,0]+diff[...,3]-diff[...,1])/4
            out[name+'.examples']=(diff[...,1]-diff[...,0]+diff[...,3]-diff[...,2])/4
            assert np.allclose(out[name+'.joint'],(diff[...,::3].mean(-1)-diff[...,1:3].mean(-1))/2,equal_nan=True)
        for j,c in enumerate(CELLS):out[name+'.'+c]=diff[...,j]
    out['carry-local.joint']=out['carry.joint']-out['local.joint']
    return out
def aggregate(m,orders,results,meta):
    # Within each release give equal weight to services and within each service to dialogues.
    assert set(meta)==set(results)and set(f[0]for f in meta)==set(orders)
    byservice=collections.defaultdict(set)
    for _,_,s,di,_ in meta:byservice[s].add(di)
    ids={s:tuple(sorted(v))for s,v in byservice.items()}
    assert len(ids)==8 and all(len(v)==32 for v in ids.values())
    tables=collections.defaultdict(list)
    def avg(z):
        assert z
        return sum(z)/len(z)
    def report(tag,levels,draws):
        assert levels.shape==(20,len(METRICS))and draws.shape==(10001,20)
        assert np.allclose(levels[:,0],draws[0])
        for j,(v,c)in enumerate(MODES):
            tables['levels'].append(dict(**tag,policy=v,cell=c,**dict(zip(METRICS,levels[j],strict=True))))
        z=contrasts(draws.reshape(-1,5,4))
        for k,u in z.items():
            tables['effects'].append(dict(**tag,contrast=k,**old.point(u)))
        for j,metric in enumerate(METRICS[1:],1):
            alt=contrasts(levels[:,j].reshape(5,4))
            for k,v in alt.items():tables['details'].append(dict(**tag,metric=metric,contrast=k,value=v))
        return z
    for last,novel in ((False,False),(False,True),(True,False)):
        title='last'if last else 'novel'if novel else 'all'
        effects={}
        for fresh in (1,0):
            group='incoming'if fresh else 'earlier'
            cells=collections.defaultdict(lambda:collections.defaultdict(list))
            for key,r in meta.items():
                o,i,s,d,k=key
                if r['incoming']!=fresh or (novel and not r['novel'])or(last and i!=8):continue
                cells[o,i,s][d].append(results[key])
            subs=collections.defaultdict(lambda:collections.defaultdict(list))
            for (o,i,s),voices in sorted(cells.items()):
                who=ids[s];alive=[d for d in who if d in voices]
                views=np.stack([avg(voices[d])for d in alive])
                mean=views.mean(axis=0)
                n=sum(map(len,voices.values()))
                weights=old.weights(s,who)[:,[who.index(d)for d in alive]]
                denom=weights.sum(1,keepdims=True)
                draws=(weights@views[:,:,0])/np.where(denom>0,denom,np.nan)
                assert np.allclose(draws[0],mean[:,0])
                subs[o][i].append((mean,draws,n))
                for j,(v,c)in enumerate(MODES):
                    tables['blocks'].append(dict(m=m,part=title,group=group,order=o,release=i,service=s,
                         n=n,dialogues=len(alive),policy=v,cell=c,**dict(zip(METRICS,mean[j],strict=True))))
            assert set(subs)==set(orders)
            def merge(rows):
                a,b,c=zip(*rows,strict=True)
                return avg(a),avg(b),sum(c)
            pooled=[]
            for o in orders:
                assert len(subs[o])==(1 if last else 7)
                for i,g in subs[o].items():assert len(g)==(1 if fresh else i-1)
                pooled.append(merge([merge(g)for g in subs[o].values()]))
            for o,(v,u,n)in list(zip(orders,pooled,strict=True))+[('pool',merge(pooled))]:
                z=report(dict(m=m,order=o,n=n,part=title,group=group),v,u)
                effects[o,fresh]=z
        for o in [*orders,'pool']:
            first,lastset=effects[o,1],effects[o,0]
            for k,z in first.items():
                for name,est in [('difference',(z-lastset[k])/2),('average',(z+lastset[k])/2)]:
                    tables['paired'].append(dict(m=m,part=title,order=o,combination=name,contrast=k,**old.point(est)))
        print('verified',m,title,flush=True)
    return tables
def run(m,orders):
    data,meta,proof,fees,duplicates=read(m,orders)
    tables=aggregate(m,orders,data,meta)
    tables.update(fees=fees,repeats=duplicates)
    dest=OUT/m/orders;dest.mkdir(parents=True,exist_ok=False)
    files={name:write(dest/(name+'.csv'),rows)for name,rows in tables.items()}
    print('sealed',put(dest/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],n=len(data),files=files,
          checks=proof,code={str(p.relative_to(ROOT)):sha(p)for p in (Path(__file__),Path(grade.__file__),Path(old.__file__))})))
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])
