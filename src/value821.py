"""Grade chosen banks and solve the exact method-by-exposure contrast after policy selection."""
import sqlite3,sys,os,csv,time,itertools,collections,functools
import choose820 as selection
from choose820 import run,exp,bank,orig,PAIRS,POLICIES,config,SIZE,N,SEED,np,syntax,ROOT,Path,sha,hx,put,load,RULES,TYPES,study
from grade712 import write
OUT=ROOT/'results/program/821'
FIELDS=('joint','method','arguments','valid','eos','tokens','inputs','outputs','read','right','answer')
DRAWS=10000
def cases(truth):
    m,q=bank.available()
    assert len(truth)==800 and set(truth)==set(q)
    reg,bits=exp.layout(m)
    taught={orig.call(x)for x in orig.old.state(3)[1]}
    rows=[]
    for k in sorted(q):
        x=truth[k];a=hx(x['action']);origin=x['at']
        b,u=bits.get(a,(0,0))
        bit=b.bit_length()-1
        sign=(1 if u else -1)if b else 0
        assert (not b or bit//6==origin)and (not b or origin<3)
        target=orig.call(x);novel=int(bool(x['args'])and target not in taught)
        group='paired'if b else('unpaired'if origin<3 else'incoming')
        cluster=str(bit)if b else('single'if origin<3 else a)
        rows.append(dict(key=k,api=a,bit=bit,sign=sign,origin=origin+1,group=group,cluster=cluster,
                  novel=novel,repeat=int(target in taught),empty=int(not x['args'])))
    assert collections.Counter(z['group']for z in rows)==dict(paired=576,incoming=208,unpaired=16)
    assert sum(z['novel']for z in rows)==158 and sum(z['novel']for z in rows if z['group']=='paired')==113
    return rows
def evaluate(x,y,demos):
    _,v=syntax.check(x,y)
    return [v['joint'],v['method'],v['arguments'],v['valid'],v['eos'],x['inputs']+x['outputs'],x['inputs'],x['outputs'],
        int(bool(demos)),int(any(z['action']==y['action']for z in demos)),int(any(orig.call(z)==orig.call(y)for z in demos))]
def scatter(a,predictions,rows,truth,decisions):
    idx,seal,trace=exp.read();mem,q=bank.available()
    assert set(predictions['routes'])==set(q)and decisions['design']==trace
    cutoff=seal['rule']['threshold'];size=(len(rows),len(FIELDS))
    fixed={'direct':np.zeros(size)};rates={}
    for rule in RULES:
        rates[rule]=np.zeros((len(rows),N+1,len(FIELDS)))
        for name in decisions['plans'][rule]['decisions']:fixed[rule+'.'+name]=np.zeros(size)
    for j,row in enumerate(rows):
        k=row['key'];v=predictions['routes'][k];target=truth[k]
        def grade(i,demos):return evaluate(predictions['proposals'][v[str(i)]],target,demos)
        leaves=idx[k];direct=grade(0,[])
        shown=np.array([grade(i,[mem[w]for w in leaf['keys']])for i,leaf in enumerate(leaves,1)],dtype=np.int64)
        values=np.array([selection.moments(leaf)for leaf in leaves],dtype=np.int64)
        assert values[:,0].sum()==SIZE and np.all(values[:,1:].sum(axis=0)==0)
        fixed['direct'][j]=direct
        for rule in RULES:
            use=shown.copy()
            for i,u in enumerate(leaves):
                if not selection.displayed(rule,u,cutoff):use[i]=direct
            rates[rule][j]=values.T@use/SIZE
            for name,b in decisions['plans'][rule]['decisions'].items():
                indices=[i for i,u in enumerate(leaves)if b&u['mask']==u['value']]
                assert len(indices)==1
                fixed[rule+'.'+name][j]=use[indices[0]]
    for rule in RULES:
        fixed[rule+'.uniform']=rates[rule][:,0]
        assert np.min(rates[rule][:,0,:5])>=0 and np.max(rates[rule][:,0,:5])<=1
    assert fixed['always.uniform'][:,FIELDS.index('read')].min()==1
    assert fixed['gate.uniform'][:,FIELDS.index('read')].sum()*SIZE==seal['stats']['evaluation']['shows']
    return fixed,rates
def scores(m):
    selected,receipt=selection.read(m)
    # All 13 archive decisions must exist and be reproduced before opening assessment labels.
    syntax.test()
    truth=syntax.tape();rows=cases(truth);allvals={};envelope={};storage=[]
    f=study.loc(m);measure=load(f)['stats']
    for p in POLICIES:
        a=config(m,p);pred,s,sig=run.access(a,'evaluation')
        assert sig==selected['receipts'][p]
        choices=selected['decisions'][p]
        fixed,rates=scatter(a,pred,rows,truth,choices)
        allvals.update({p+'.'+k:v for k,v in fixed.items()})
        envelope[p]=rates
        for rule in RULES:
            z=choices['plans'][rule]
            env=load(run.folder(a,s['job'])/'environment.json')
            for name,bit in list(z['decisions'].items())+[('uniform',None)]:
                storage.append(dict(model=m,history=p,rule=rule,selection=name,mask=bit,
                            calibration=z['mean']/100 if bit is None else z['checks'][name]/100,
                            min_train=z['worst']/100,max_train=z['maximum']/100,ntied=z['nmax'],indifferent=len(z['ties']),
                            tokens=z['calibration_tokens'],calls=z['calibration_calls'],
                            history_device=s['parent']['device'],serve_device=env['gpu'],fit=s['parent']['job'],serve=s['job'],
                            inputs=s['served']['evaluation']['inputs'],outputs=s['served']['evaluation']['outputs']))
    return rows,allvals,envelope,storage,receipt
def signs(b):
    return np.array([1 if b&(1<<j)else -1 for j in range(N)],dtype=np.int64)
def effects(rows,levels,envelope,named):
    # Own effect is defined only on paired requests. It is set to zero outside them
    # to decompose the all-query effect of reversing every bit.
    terms={}
    paired=np.array([z['bit']>=0 for z in rows])
    relevant=np.array([max(z['bit'],0)for z in rows])
    direction=np.array([z['sign']for z in rows])
    ix=np.arange(len(rows))
    for rule in RULES:
        buckets=collections.defaultdict(list)
        for j in '123':
            x,y='X'+j,'Y'+j
            sign=signs(named[x]);assert np.array_equal(sign,-signs(named[y]))
            observes=direction*sign[relevant]
            left,right=envelope[x][rule],envelope[y][rule]
            def select(a,b):return np.where(observes[:,None]==1,a,b)
            dx=left[ix,relevant+1]*direction[:,None];dy=right[ix,relevant+1]*direction[:,None]
            meanx=left[:,0];meany=right[:,0]
            own=(dx-dy)*observes[:,None]/2
            all_first=np.einsum('ijk,j->ik',left[:,1:]-right[:,1:],sign)/2
            delta=sum(levels[p+'.'+rule+'.plan']-levels[p+'.'+rule+'.opposite']for p in (x,y))/2
            d={'alignment':delta,'first_order':all_first,'own':own,'others':all_first-own,'remainder':delta-all_first}
            for name,arr in (('helped',select(dx,dy)),('unhelped',select(dy,dx))):
                d[name+'_gap']=arr
                s=select(meanx,meany)if name=='helped'else select(meany,meanx)
                d[name+'_present']=s+arr/2
                d[name+'_absent']=s-arr/2
            d['interaction']=d['helped_gap']-d['unhelped_gap']
            assert np.array_equal(d['interaction'],2*d['own'])
            assert np.all(own[~paired]==0)
            assert all(np.all((d[u][paired,:5]>=0)&(d[u][paired,:5]<=1))for u in
                       ('helped_present','helped_absent','unhelped_present','unhelped_absent'))
            for u,v in d.items():
                key=rule+'.'+u
                buckets[key].append(v)
                terms[key+'.'+j]=v
        for u,vs in buckets.items():terms[u+'.pooled']=np.mean(vs,axis=0)
    for label in ('interaction','alignment','own','others','remainder'):
        terms['direct.'+label+'.pooled']=np.zeros_like(levels['D.direct'])
    return terms
def boot(rows):
    names=[str(j)for j in range(N)]+['single']+sorted({z['api']for z in rows if z['group']=='incoming'})
    where=np.array([names.index(z['cluster'])for z in rows])
    assert len(names)==32
    rng=np.random.default_rng(SEED)
    counts=np.ones((DRAWS,32))
    for s,n in [(0,6),(6,6),(12,6),(19,13)]:counts[:,s:s+n]=rng.multinomial(n,[1/n]*n,size=DRAWS)
    return where,counts
def comparisons(levels):
    pairs={}
    for p in POLICIES:
        for rule in RULES:
            for name in ('uniform','first','one','marginal')+(('plan','opposite')if p in PAIRS else()):
                k=p+'.'+rule
                pairs[k+'.joint-'+name]=[k+'.joint',k+'.'+name]
    for base in ('BE.gate.joint','BE.always.joint'):
        for v in ('D.direct','BE.direct','RE.always.joint','RW.always.joint','LE.always.joint','LW.always.joint',
                  'BW.gate.joint','BE.always.joint','BE.gate.joint'):
            if v!=base:pairs[base+'-'+v]=[base,v]
    assert all(a in levels and b in levels for a,b in pairs.values())
    return pairs
def summary(m,rows,levels,envelope):
    labels,counts=boot(rows);index,proof,_=exp.read()
    terms=effects(rows,levels,envelope,proof['named'])
    pairs=comparisons(levels)
    diffs={name:levels[x]-levels[y]for name,(x,y)in pairs.items()}
    sets=collections.defaultdict(list);block=collections.defaultdict(list);tools=collections.defaultdict(list)
    for i,q in enumerate(rows):
        sets['all'].append(i);sets[q['group']].append(i)
        if q['group']!='incoming':sets['earlier'].append(i)
        if q['novel']:
            sets['novel'].append(i);sets[q['group']+'_novel'].append(i)
        block[q['cluster']].append(i);tools[q['api']].append(i)
    assert len(sets['paired'])==576 and len(sets['paired_novel'])==113
    mechanism=[];scores=[];byunit=[];effects_table=[]
    for group,ids in sets.items():
        paired=group.startswith('paired')
        local={k:v for k,v in terms.items()if paired or k.split('.')[1]in ('own','alignment','others','first_order','remainder')}
        lab=labels[ids];cnt=np.bincount(lab,minlength=len(counts[0]))
        n=counts@cnt;safe=n>0;w=counts[safe]/n[safe,None]
        q=dict(model=m,group=group,n=len(ids),clusters=np.count_nonzero(cnt),draws=int(safe.sum())if np.count_nonzero(cnt)>1 else 0)
        for k,v in levels.items():
            scores.append(dict(**q,system=k,**dict(zip(FIELDS,v[ids].mean(axis=0),strict=True))))
        for values,target,fields in [(local,mechanism,('joint','method','arguments','valid','tokens','read')),
                                    (diffs,effects_table,('joint','method','arguments','tokens'))]:
            if not values:continue
            cols=[FIELDS.index(t)for t in fields]
            arr=np.stack([v[ids][:,cols]for v in values.values()],axis=1)
            totals=np.zeros((32,len(values),len(fields)))
            np.add.at(totals,lab,arr)
            center=arr.mean(axis=0)
            if q['draws']:
                samples=w@totals.reshape(32,-1)
                limits=np.percentile(samples,[2.5,97.5],axis=0).reshape(2,len(values),len(fields))
            for j,key in enumerate(values):
                for f,field in enumerate(fields):
                    target.append(dict(**q,contrast=key,metric=field,value=center[j,f],
                          lo=limits[0,j,f]if q['draws']else None,hi=limits[1,j,f]if q['draws']else None))
    for name,units in [('api',tools),('block',block)]:
        for u,ix in sorted(units.items()):
            z=rows[ix[0]]
            info=dict(model=m,level=name,unit=u,cluster=z['cluster'],group=z['group'],n=len(ix),origin=z['origin'])
            for label,y in terms.items():
                if z['group']!='paired'and label.split('.')[1]not in ('alignment','others','own','first_order','remainder'):continue
                byunit.append(dict(**info,contrast=label,**dict(zip(FIELDS,y[ix].mean(axis=0),strict=True))))
    return dict(mechanism=mechanism,means=scores,effects=effects_table,units=byunit),terms
def main(m):
    tic=time.monotonic()
    versions={str(f.resolve().relative_to(ROOT)):sha(f)for f in (Path(__file__),Path(selection.__file__),Path(syntax.__file__))}
    rows,level,rates,bills,digest=scores(m)
    stats,terms=summary(m,rows,level,rates)
    p=OUT/m;p.mkdir(exist_ok=False,parents=True)
    saved={}
    for key,data in dict(**stats,plans=bills,cases=rows).items():
        saved[key]=write(p/(key+'.csv'),data)
    np.savez_compressed(p/'rows.npz',**level,**{'effect.'+k:v for k,v in terms.items()},
                     **{'value.'+p+'.'+r:v for p,q in rates.items()for r,v in q.items()})
    saved['binary']=sha(p/'rows.npz')
    print('verified',put(p/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],inputs=digest,model=m,
        metrics=FIELDS,seconds=time.monotonic()-tic,files=saved,scripts=versions,seed=SEED,draws=DRAWS)))
if __name__=='__main__':
    os.umask(0o077);main(*sys.argv[1:])
