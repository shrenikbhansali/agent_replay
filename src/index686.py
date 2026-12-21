"""Paired diagnosis of task identity encoded as list order or as an explicit revision number."""
import sqlite3,sys,os,collections,itertools,time
import menu685 as src
import trend564 as tr
from trend564 import ROOT,Path,hx,put,sha,load,sheet,write,np
from menu685 import held,lib,fit
OUT=ROOT/'results/program/686'
def role(order):
    idx={}
    for i in range(6):
        bank=fit.state(order,i)[0]
        [new]=set(bank)-set(idx)
        idx[new]=i+1
    return idx
def view(b,o,cell,desc,meta):
    a=src.config('olmo'+b,o,cell)
    logs,bills,digest=src.access(a)
    meta[o+cell]=digest
    names=role(o);ids={x['case']:i+1 for i in range(6)for x in held.public(o,i)[32:]}
    records=[];budgets=[]
    for i,(block,fee)in enumerate(zip(logs,bills,strict=True)):
        bank=fit.state(o,i)[0]
        budgets.append(dict(fee['train'],model=b,order=o,cell=cell,stage=i+1,token_order=fee['train']['order']))
        routes=block['routes']
        assert set(routes)=={c for c,k in ids.items()if k==i+1 or i==5}
        for k,options in routes.items():
            truth=lib.audit.triple(desc[k])
            g=ids[k];label=i+1 if cell!='N'else 0
            assert str(label)in options
            now=block['proposals'][options[str(label)]]['text']
            curr=names[lib.decode(now,bank)['code']]
            for u,dest in options.items():
                p=block['proposals'][dest]
                text=p['text'];item=lib.decode(text,bank)
                pred=names[item['code']];true=lib.label(item)
                assert (true[0]==truth[0])==(g==pred)
                j=int(u)
                records.append(dict(model=b,order=o,cell=cell,stage=i+1,case=k,room=desc[k]['room'],target=g,index=j,choice=pred,
                       active=int(j==label),aligned=int(pred==j),routine=int(pred==g),joint=int(tuple(true)==tuple(truth)),
                       change=int(pred!=curr),different=int(text!=now),inputs=p['inputs'],outputs=p['outputs']))
    return records,budgets
def check(b,tag,fees,metadata):
    values={};pair={};audit=[]
    for q in fees:
        o=q['order'];i=q['stage'];cell=q['cell']
        data=ROOT/'results/program/674'/('olmo'+b)/o/'fixed'/'checked.json';z=load(data)
        job=z['args']['fits']['VM']
        parent=fit.dest(fit.config('olmo'+b,o,'VM'))/job/'checked.json'
        base=load(parent)['charges'][i-1]['budget']
        metadata[o+'vm']=sha(parent)
        for f in ('inventory','memory','steps','examples','slots','old','outputs','sequence','identity'):assert q[f]==base[f]
        key=(o,i)
        assert values.setdefault(key,q['feed'])==q['feed']
        if cell.startswith(('P','O')):pair[o,i,cell[0]]=q
    for o,i in values:
        p=pair[o,i,'P'];x=pair[o,i,'O']
        assert p['menus']==x['menus']and p['same']<=x['same']==x['slots']*2
        if tag=='D':assert p['inputs']==x['inputs']and p['padded']==x['padded']
        audit.append(dict(model=b,order=o,style=tag,stage=i,menus=p['menus'],steps=p['steps'],inputs_delta=x['inputs']-p['inputs'],
             padded_delta=x['padded']-p['padded'],assigned=p['same'],presented=x['same']))
    return audit
def summarize(b,tag,rows,cells):
    groups=collections.defaultdict(dict)
    for r in rows:
        cell=r['cell'];g=r['target'];o=r['order'];k=r['case']
        def add(label):
            key=(cell,o,k)
            groups[label].setdefault(key,[]).append(r)
        if r['active']and r['stage']==g:add('arrival')
        if r['stage']!=6:continue
        if r['active']:add('end')
        if cell=='N':
            if not r['active']:add('Nvisible')
            continue
        add('all')
        add('other'if r['index']!=g else 'matched')
        add('i'+str(r['index']))
    metrics=('aligned','routine','joint','change','different','inputs','outputs')
    summary=[];effects=[]
    for label,subset in groups.items():
        members=sorted(set(k[0]for k in subset))
        keys=sorted({(o,k)for cell,o,k in subset})
        assert len(keys)==1512
        rooms=[subset[members[0],o,k][0]['room']for o,k in keys]
        weight,jack=tr.plan(rooms,10686)
        orders=np.array([o for o,k in keys])
        base=dict(model=b,style=tag,scope=label,decisions=len(keys),games=len({k for o,k in keys}),rooms=len(set(rooms)))
        means={}
        for cell in members:
            count={'all':6,'other':5}.get(label,1)
            assert all(len(subset[cell,o,k])==count for o,k in keys)
            val=np.asarray([[[q[f]for f in metrics]for q in subset[cell,o,k]]for o,k in keys],dtype=float).mean(1)
            means[cell]=val
            for order in ['all','1','2','3']:
                x=val if order=='all'else val[orders==order]
                summary.append(dict(**base,cell=cell,order=order,n=len(x),indices=count,**dict(zip(metrics,x.mean(0)))))
        if len(members)<=1:continue
        pairs=[('O'+tag,'P'+tag),('O'+tag,'C'+tag),('P'+tag,'C'+tag)]
        if 'N'in members:pairs.extend([(c+tag,'N')for c in 'OPC'])
        for l,r in pairs:
            delta=means[l]-means[r]
            lo,hi=np.quantile(weight@delta,[.025,.975],axis=0)
            sensitivity=jack@delta
            for j,f in enumerate(metrics):
                y=delta[:,j]
                effects.append(dict(**base,contrast=l+'-'+r,metric=f,estimate=y.mean(),lo=lo[j],hi=hi[j],
                    min_drop=sensitivity[:,j].min(),max_drop=sensitivity[:,j].max(),**{'order'+o:y[orders==o].mean()for o in '123'}))
    return summary,effects
def run(b,tag):
    assert b in ('1','7')and tag in ('D','R')
    cells=[v for v in src.CELLS if v.endswith(tag)or (v=='N'and tag=='D')]
    _,desc=lib.audit.enrolled()
    meta={};cases=[];practice=[]
    for o,cell in itertools.product('123',cells):
        rows,charges=view(b,o,cell,desc,meta)
        cases.extend(rows);practice.extend(charges)
        print(o,cell,len(rows),flush=True)
    matched=check(b,tag,practice,meta)
    summary,effects=summarize(b,tag,cases,cells)
    d=OUT/(b+tag);d.mkdir(exist_ok=False,parents=True)
    files={k:write(d/(k+'.csv'),items)for k,items in dict(summary=summary,effects=effects,cases=cases,practice=practice,matched=matched).items()}
    print('verified',put(d/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],sources=meta,files=files,resamples=tr.K,code={
            p.name:sha(p)for p in map(Path,[__file__,tr.__file__])})))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
