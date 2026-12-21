"""Measure practised examples and storage coverage at identical SGD schedules."""
import sqlite3,sys,os,collections,json,itertools,math
import answers693 as answer
from answers693 import ROOT,Path,hx,put,sha,load,src,split,seq,released,canonical,score,draws,outcomes,np,write,METRICS,tr
import repeat734 as extended
import call690 as first
import effort733 as new
OUT=ROOT/'results/program/735'
FITS=['A','M','N','AF','MF']+list(new.ARMS)
def extract(b,o,cell,train):
    a=train.config('olmo'+b,o,cell)
    readings,z,receipt=train.access(a)
    assert len(readings)==8
    allmethods,history,queries,tape=outcomes(o)
    rows=[];budget=[];sequence=seq(o)
    for i,(resp,fees)in enumerate(zip(readings,z['bills'],strict=True)):
        flags=fees['train']
        budget.append(dict(flags,model=b,order=o,job=z['job'],**{'read_'+k:v for k,v in fees['ask'].items()}))
        shown=sequence[:i+1]
        permitted={k for k,v in allmethods.items()if v.intersection(shown)}
        latest={m for m in permitted if shown[-1]in allmethods[m]}
        ever=set.union(*(history[s]for s in shown))
        before=set.union(*(history[s]for s in shown[:-1]))if i else set()
        archive={y['key']:canonical(y)for y in src.state(o,i)[3]}
        expected={k for k,g in tape.items()if i==7 or g['source']==shown[-1]}
        assert set(resp['routes'])==expected
        for k,r in resp['routes'].items():
            g=tape[k];s=g['source'];query=queries[k];p=resp['proposals'][r['prompt']]
            assert r['age']==i and g['method']in permitted
            pred,args,m=score(p,g,permitted)
            expected_call=canonical(g)
            obtained=canonical(dict(method=pred,args=args))if args is not None else ''
            source=sequence.index(s)
            for panel in (['arrive']if i==source else [])+(['end']if i==7 else []):
                rows.append(dict(model=b,order=o,policy=cell,panel=panel,at=i+1,source=source+1,service=s,dialogue=query['dialogue'],
                     decision=k,first=int(query['first']),goal=g['method'],guess=pred,gap=int(bool(g['gap'])),
                     ambiguous=int(len(allmethods[g['method']])>1),same=int(expected_call in history[s]),
                     repeat=int(expected_call in ever),from_earlier=int(expected_call in before),new=int(s==shown[-1]),
                     repeated_schema=int(any(g['method']in {z['name']for z in released(t,'schema')}for t in sequence[:source])),
                     latest=int(pred in latest),input_id=p['digest'],inputs=p['inputs'],outputs=p['outputs'],
                     copy=int(obtained in [archive[k]for k in r['examples']]),**m))
    assert len(rows)==1040
    for label in ['arrive','end']:
        subset=[r for r in rows if r['panel']==label]
        assert len({r['decision']for r in subset})==520 and len({r['dialogue']for r in subset})==256
        assert sum(r['first']for r in subset)==256 and sum(r['same']for r in subset)==51
    return rows,budget,dict(id=receipt,job=z['job'])
def aggregate(b,orders,arms,rows,pairs):
    raw=collections.defaultdict(lambda:collections.defaultdict(list))
    diag={};scores=[];effects=[];case_counts=[];breakdown=[]
    for q in rows:
        cell=(q['order'],q['policy'],q['dialogue'],q['decision'])
        for key in answer.groupings(q):
            sign=(q['panel'],key)
            raw[sign][q['order'],q['service'],q['dialogue'],q['policy']].append(q)
    for (panel,label),grouped in raw.items():
        cells=sorted(set((o,s,k)for o,s,k,v in grouped))
        assert len(grouped)==len(cells)*len(arms)
        svc=collections.defaultdict(set)
        per=collections.defaultdict(list);seen=collections.defaultdict(list)
        for o,s,k in cells:
            svc[o,s].add(k)
            for v in arms:
                item=grouped[o,s,k,v]
                vals=np.asarray([[r[m]for m in METRICS]for r in item],dtype=float)
                per[o,s,k,v]=vals.mean(0)
                seen[v].extend(vals)
        block={};counts={};orderset=collections.defaultdict(list)
        for (o,s),keys in sorted(svc.items()):
            ids=sorted(keys)
            matrix=np.asarray([[per[o,s,k,v]for v in arms]for k in ids])
            assert matrix.shape==(len(ids),len(arms),len(METRICS))
            block[o,s]=(ids,matrix)
            n=sum(len(grouped[o,s,k,arms[0]])for k in ids)
            counts[o,s]=n
            orderset[o].append(s)
            for v,c in zip(arms,matrix.mean(0),strict=True):
                breakdown.append(dict(model=b,panel=panel,subset=label,order=o,service=s,policy=v,n=n,dialogues=len(ids),
                                      **dict(zip(METRICS,c))))
        assert set(orderset)==set(orders)
        if label in ('all','first','complete','unique','new_within'):
            for s in set(s for o,s in svc):assert len({tuple(block[o,s][0])for o in orders})==1
        if label=='all':
            assert all(len(t)==32 for t in svc.values())and sum(counts.values())==520*len(orders)
        order_stats={o:np.stack([block[o,s][1].mean(0)for s in orderset[o]]).mean(0)for o in orders}
        value=np.stack(list(order_stats.values())).mean(0)
        base=dict(model=b,panel=panel,subset=label,orders=orders,distinct_dialogues=len(set(k for o,s,k in cells)),
                 dialogues=len(cells),calls=sum(counts.values()),services=len({s for o,s in groupset(grouped)}))
        for j,v in enumerate(arms):
            assert len(seen[v])==sum(counts.values())
            micro=np.stack(seen[v]).mean(0)
            scores.append(dict(**base,policy=v,**dict(zip(METRICS,value[j])),micro_joint=micro[0],micro_method=micro[1]))
        # Block estimates at the dialogue level. The paired sample uses the same repeated rows for common eligible panels.
        if not pairs:continue
        fields=['joint','method','arguments','valid','latest','inputs','outputs']
        ix=[METRICS.index(f)for f in fields]
        weights={};boot=np.zeros((tr.K,len(arms),len(ix)))
        for (o,s),(keys,mat)in block.items():
            tag=s,tuple(keys)
            if tag not in weights:weights[tag]=draws(s,keys)
            mean=(weights[tag]@mat[:,:,ix].reshape(len(keys),-1)).reshape(tr.K,len(arms),len(ix))
            boot+=mean/(len(orders)*len(orderset[o]))
        services=sorted({s for o,s in svc})
        jk=[]
        for drop in services:
            if any(set(orderset[o])=={drop}for o in orders):continue
            jk.append(np.mean([np.mean([block[o,s][1].mean(0)for s in orderset[o]if s!=drop],axis=0)for o in orders],axis=0))
        for name,weights in pairs.items():
            post=np.einsum("e,kef->kf",weights,boot)
            lo,hi=np.quantile(post,[.025,.975],axis=0)
            delta=weights@value
            for j,(m,tx)in enumerate(zip(fields,ix,strict=True)):
                leave=[weights@x[:,tx]for x in jk]
                by={('order'+o):weights@order_stats[o][:,tx]for o in orders}
                effects.append(dict(**base,contrast=name,metric=m,delta=delta[tx],lo=lo[j],hi=hi[j],
                   min_drop=min(leave,default=''),max_drop=max(leave,default=''),**by))
    return dict(means=scores,effects=effects,strata=breakdown)
def groupset(grouped):return set((o,s)for o,s,k,v in grouped)
def contrasts(arms):
    pairs={}
    def add(name,pos,neg):
        assert name not in pairs
        if set(pos+neg)<=set(arms):
            d=np.array([pos.count(a)-neg.count(a)for a in arms],dtype=float)
            assert d.sum()==0 and np.abs(d).sum()==2*len(pos)
            pairs[name]=d
    for l in 'AMN':
        for x,y in [('F','H'),('H',''),('W',''),('F','W'),('F',''),('H','W')]:
            add(l+x+'-'+l+y,[l+x],[l+y])
        add(l+'.COVERAGE_INTERACTION',[l+'F',l],[l+'H',l+'W'])
    for x in ('','F','H','W'):
        for l,r in ('MA','MN','NA'):
            add(l+x+'-'+r+x,[l+x],[r+x])
    for x,y in [('F','H'),('H',''),('W',''),('F','W')]:
        add('M-A.'+x+'-'+(y or 'base'),['M'+x,'A'+y],['A'+x,'M'+y])
    return pairs
def run(b,orders,which):
    assert b in ('1','7') and orders in ('1','12345')
    assert which in ('pilot','heavy','both')
    arms=FITS[:5]if which=='pilot'else FITS[:5]+['AH','MH']if which=='heavy'else FITS
    answer.test()
    rows=[];budgets=[];references={};pairing={};deploy={};slots={};visits=[]
    for o in orders:
        for cell in arms:
            recent=cell in new.ARMS
            study=extended if recent else first
            design=new if recent else src
            a=study.config('olmo'+b,o,cell)
            data,bills,ref=extract(b,o,cell,study)
            references[o+cell]=ref;rows.extend(data);budgets.extend(bills)
            old=collections.Counter()
            for i,fee in enumerate(bills):
                countclass='heavy'if a.sample in ('F','H')else 'equal'
                k=o,a.sample,i
                sig={f:fee[f]for f in ('steps','registry','admitted','old','outputs','schedule','targets','slots','distinct')}
                assert pairing.setdefault(k,sig)==sig
                # The original F log includes the default state() buffer although choose() used the service archive.
                # Report the archive IDs actually available to choose() for every arm here.
                bank=new.buffer(a,i)
                sel,n=design.choose(a,i)
                ids=[x['key']for x in sel]
                assert len(set(ids[n:]))==len(ids[n:]) and not set(ids[n:])&set(ids[:n])
                assert n==fee['old'] and fee['admitted']==len(sel)-n and len(set(ids))==fee['distinct']
                if n:
                    assert set(ids[:n])<=set(x['key']for x in new.buffer(a,i-1))
                if a.sample=='F':
                    assert (sel[:n]==new.wide(o,i-1)if i else n==0)
                slotsig={k:fee[k]for k in ('steps','admitted','slots','old')}
                slotsig['new']=hx(ids[n:])
                assert slots.setdefault((o,countclass,i),slotsig)==slotsig
                schedule=[[ids[j]for j in sorted(range(len(ids)),key=lambda j:hx([a.seed,'schedule',epoch,i,j]))]for epoch in range(a.passes)]
                assert hx([p[j:j+a.batch]for p in schedule for j in range(0,len(p),a.batch)])==fee['schedule']
                old.update(ids[:n]*a.passes)
                visits.append(dict(b=b,order=o,policy=cell,stage=i+1,storage=len(bank),stored=hx(bank),
                    past=n*a.passes,distinct=len(set(ids[:n])),total=sum(old.values()),ever=len(old),
                    maximum=max(old.values(),default=0),steps=fee['steps'],padded=fee['padded'],outputs=fee['outputs']))
            for x in data:
                q=(o,x['decision'],x['panel'],a.style=='N')
                assert deploy.setdefault(q,x['input_id'])==x['input_id']
            print(b,o,cell,len(rows),flush=True)
    findings=aggregate(b,orders,arms,rows,contrasts(arms))
    target=OUT/b/orders/which;target.mkdir(exist_ok=False,parents=True)
    files={k:write(target/(k+'.csv'),items)for k,items in dict(visits=visits,budgets=budgets,cases=rows,**findings).items()}
    scripts={p.name:sha(p)for p in map(Path,[__file__,extended.__file__,new.__file__,first.__file__,src.__file__,answer.__file__,tr.__file__])}
    print('verified',put(target/'checked.json',dict(files=files,code=scripts,job=os.environ['SLURM_JOB_ID'],evidence=references,resamples=tr.K)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
