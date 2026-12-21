"""Read-only measurement of locked, paired, repeated cohorts. No trajectory may write policy state."""
import sqlite3,os,sys,collections,time,math,csv
import panel558 as panel
from panel558 import ROOT,Path,load,sha,hx,put,DS,src,up
from audit514 import sheet,write
import numpy as np
OUT=ROOT/'results/program/564'
ATTR=ROOT/'results/program/562'
FIELDS=('win','reward','area','calls','steps','tokens','decode','native','invalid','stuck','automated','case_actions','lookups',
        'explicit','ops','at5','at10','at15','reads','rules','ended','no_change')
K=10000
def truth():
    p=ATTR/'checked.json';a=load(p)
    assert a['records']==sha(ATTR/'attributes.json') and a['changes']==sha(ATTR/'exposures.json')
    return load(ATTR/'attributes.json'),load(ATTR/'exposures.json')
def axis(d):return list(map(hx,src.frame.requests(d,'probe')))
def group(d,z,level=False):
    return z[{'home':'room','grid':'level'if level else'seed','shop':'category'}[d]]
def labels(d,attr,cases,level=False):
    return [group(d,attr[d][k],level)for k in cases]
def plan(groups,salt):
    ids=[hx(z)for z in groups]
    u=sorted(set(ids));n=len(u)
    assert n>=2
    code=np.asarray([u.index(a)for a in ids])
    base=(np.arange(n)[:,None]==code).astype(float)
    w=np.random.default_rng(salt).multinomial(n,np.full(n,1/n),size=K)
    weights=w@base
    weights/=weights.sum(axis=1,keepdims=True)
    drop=1-base;drop/=drop.sum(axis=1,keepdims=True)
    assert np.allclose(weights.sum(1),1)and np.allclose(drop.sum(1),1)
    return weights,drop
def differences(arrays,comparisons,plans,boundary,subset='main'):
    # Collapse repeated observations within a game BEFORE drawing any bootstrap weights.
    means={};boot={};leave={};items=[]
    for d,arr in arrays.items():
        v=np.stack([arr[x]-arr[y]for x,y in comparisons],axis=1)
        assert v.ndim==3 and v.shape[2]==len(FIELDS)
        n=v.shape[0];w,dels=plans[d]
        scores=v.reshape(n,-1)
        means[d]=v.mean(0)
        boot[d]=(w@scores).reshape(K,*means[d].shape)
        leave[d]=(dels@scores).reshape(dels.shape[0],*means[d].shape)
    den=len(means)
    if den>1:
        m=sum(means.values())/den
        fallback=np.concatenate([m+(leave[d]-means[d])/den for d in arrays])
        means['mean']=m;boot['mean']=sum(boot.values())/den;leave['mean']=fallback
    for d,mat in means.items():
        lo,hi=np.quantile(boot[d],[.025,.975],axis=0)
        low=leave[d].min(0);high=leave[d].max(0)
        for j,(x,y)in enumerate(comparisons):
            for f,key in enumerate(FIELDS):
                items.append(dict(domain=d,grouping=subset,stage=boundary,contrast=x+'-'+y,metric=key,
                       estimate=mat[j,f],lo=lo[j,f],hi=hi[j,f],min_without_group=low[j,f],max_without_group=high[j,f]))
    return items
def asrow(values):return {k:float(y)for k,y in zip(FIELDS,values)}
def totals(data,step):
    out=[];grand=collections.defaultdict(list)
    for d,arms in data.items():
        for a,x in arms.items():
            out.append(dict(stage=step,domain=d,arm=a,**asrow(x.mean(0))))
            grand[a].append(x.mean(0))
    if len(data)>1:
        for a,items in grand.items():
            if len(items)==len(data):out.append(dict(stage=step,domain='mean',arm=a,**asrow(np.mean(items,0))))
    return out
def ordered(tables):
    # Round-tripping case IDs also checks that no goal appears twice within a version.
    cases={d:axis(d)for d in DS}
    result={};first={};coverage={}
    for order,points in tables.items():
        result[order]={}
        for d,rows in points.items():
            assert len(rows)==len(cases[d])==len({v['case']for v in rows})
            by={v['case']:v for v in rows}
            raw=[by[k]for k in cases[d]]
            sig=hx([[v['case'],v['mission'],v['initial']]for v in raw])
            assert first.setdefault(d,sig)==sig
            known=[(int(v['new']),int(v['unseen_success']))for v in raw]
            assert coverage.setdefault(d,known)==known
            mat=np.array([[float(v[k])for k in FIELDS]for v in raw])
            assert np.isfinite(mat).all() and np.isin(mat[:,0],[0.,1.]).all()
            result[order][d]=mat
    return result,cases,first,coverage
def receipts(m,draw,order,arms):
    history={};sources={};audit={}
    for v in arms:
        target=up.OUT/m/('bank'+draw)/order/v/'checked.json'
        source=load(target);job=source['job']
        raw=ROOT/'runs'/('_'.join(['update556',m,draw,order,v,job]))
        a=up.config(m,draw,order,v,load(raw/'args.json')['initial'])
        loc,proof=panel.deploy.check.locked(a,job)
        assert raw==loc and proof==sha(target)
        history[v]=job;sources[v]=proof;audit[v]=load(raw/'complete.json')
    assert len(set(q['source']for q in audit.values()))==1
    assert len(set(q['initial']for q in audit.values()))==1
    assert len(set(q['lock']for q in audit.values()))==1
    return history,sources
class View:
    def __init__(self,m,draw,order):
        self.model=m
        self.draw=draw
        self.order=order
        self.certs={};self.tables={};self.timing=[]
    def read(self,label,stem,points,stamp_as_key=False,fixed=False,baseline=False):
        m='fixed'if fixed else self.model
        order='I'if fixed or baseline else self.order
        draw='1'if fixed or baseline else self.draw
        dest=panel.OUT/m/('bank'+draw)/order/stem/points
        sig=dest/'graded.json';z=load(sig);a=panel.NS(**z['config'])
        assert panel.dest(a)==dest and a.points==points
        job=z['job'];origin=panel.loc(a,job)
        assert z['source']==sha(origin/'complete.json')and z['file']==sha(dest/'episodes.csv')
        completed=panel.reference(origin,a,job)
        for side in ('w','h'):
            if getattr(a,side)!='-':
                arg,idx=panel.deploy.fitargs(a,side);panel.deploy.check.locked(arg,idx)
        ident=str(dest.relative_to(panel.OUT))
        self.certs[ident]=dict(pin=sha(sig),job=job,duration=completed['total'],verify=z['time'])
        rows=sheet(dest/'episodes.csv')
        assert len(rows)==z['n']
        assert sorted(set(r['stamp']for r in rows))==sorted(a.seq)
        for p in a.seq:
            name=label+p if stamp_as_key else label
            assert name not in self.tables
            self.tables[name]={}
            for d in panel.sections(a):
                selected=[r for r in rows if r['domain']==d and r['stamp']==p]
                ids=axis(d)
                assert ids==[r['case']for r in selected]
                assert hx([[r['case'],r['mission'],r['initial']]for r in selected])==z['frames'][d]
                assert len(selected)==len(ids)
                assert sum(int(r['steps'])for r in selected)==completed['charge'][d+p]['decisions']
                self.timing.append(dict(name=name,job=job,domain=d,n=len(selected),seconds=completed['timing'][d+p]))
                self.tables[name][d]=selected
def slices(result,order,cases):
    out=[]
    for x in order:
        if x['target']!='probe' or x['after']not in (0,6):continue
        d=x['d']
        for tag,z in x['info'].items():
            novel=set(z['held'])
            for feature in ('new','seen'):
                indices=[j for j,k in enumerate(cases[d])if (k in novel)==(feature=='new')]
                if not indices:continue
                for a,values in result[d].items():
                    sub=values[indices]
                    out.append(dict(domain=d,arm=a,reference=x['after'],history=x['condition'],attribute=tag,
                            status=feature,n=len(indices),**asrow(sub.mean(0))))
    return out
def plans(attr,cases,level=False):
    return {d:plan(labels(d,attr,cases[d],level),10564+j+(100 if d=='grid'and level else 0))for j,d in enumerate(DS)}
def store(loc,data,view,meta):
    loc.mkdir(parents=True,exist_ok=False)
    fs={k:write(loc/(k+'.csv'),a)for k,a in {**data,'timing':view.timing}.items()}
    sources=[Path(__file__),ROOT/'src/audit514.py',panel.deploy.DOC,ATTR/'checked.json']
    print('done',put(loc/'verified.json',dict(files=fs,pins={f.name:sha(f)for f in sources},
                results=view.certs,job=os.environ['SLURM_JOB_ID'],**meta)))
def run(m,draw,order,arms):
    assert arms in ('UGEN','UG','UGE','UGENW','UGENA')
    ledger,pins=receipts(m,draw,order,arms)
    # The initial measurements and reference controllers are reused unchanged across orderings.
    view=View(m,draw,order)
    view.read('T','--T','000',fixed=True)
    view.read('X','--X','000',fixed=True)
    view.read('start','--D','000',baseline=True)
    for v in arms:
        for points in ('111222333','444555666'):
            view.read(v,v+v+'D',points,True)
    arrays,keys,sigs,seen=ordered(view.tables)
    attr,changes=truth()
    pairs=[('G','U'),('G','start'),('U','start'),('G','T'),('U','T')]
    if 'E'in arms:pairs.extend([('G','E'),('E','U')])
    if 'N'in arms:pairs.extend([('U','N'),('G','N')])
    for k in 'WA':
        if k in arms:pairs.extend([('G',k),(k,'U')])
    first=plans(attr,keys);second=plans(attr,keys,True)
    aggregate={d:{v:np.asarray([arrays[v+str(i)*3][d]for i in range(1,7)])for v in arms}for d in DS}
    results=[];summary=[];sensitivity=[]
    for step in (1,2,3,4,5,6,'mean'):
        sample={}
        for d in DS:
            by={k:arrays[k][d]for k in ('start','T')}
            by.update({v:z.mean(0)if step=='mean'else z[step-1]for v,z in aggregate[d].items()})
            sample[d]=by
        results.extend(differences(sample,pairs,first,step))
        if step in (6,'mean'):
            sensitivity.extend(differences(sample,pairs,second,step,'level'))
        summary.extend(totals(sample,step))
    extra=arrays['X']['shop']
    summary.append(dict(stage='reference',domain='shop',arm='X',**asrow(extra.mean(0))))
    results.extend(differences({'shop':dict(sample['shop'],X=extra)},[('X','T'),('G','X'),('U','X')],first,'mean'))
    sub=slices(sample,[x for x in changes if x['order']==order],keys)
    details=[]
    for d,items in sample.items():
        for v,mat in items.items():
            for j,k in enumerate(keys[d]):
                details.append(dict(domain=d,case=k,arm=v,new=seen[d][j][0],unseen_success=seen[d][j][1],**asrow(mat[j])))
    loc=OUT/m/('bank'+draw)/order/arms
    store(loc,dict(summary=summary,effects=results,sensitivity=sensitivity,overlap=sub,per_goal=details),view,
                dict(learning=ledger,locks=pins,frames=sigs))
    for result in results:
        if result['stage']=='mean'and result['metric']=='win'and (result['domain']=='mean'or result['contrast']=='G-U'):
            print('effect',result['domain'],result['contrast'],*(round(100*result[k],3)for k in ('estimate','lo','hi')),flush=True)
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
