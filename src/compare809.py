"""Accuracy, retrieval and swapping the two memory policies at a fixed deployment interface."""
import sqlite3,os,sys,time,itertools,collections,csv
import quality808 as fitted
from quality808 import ROOT,Path,hx,sha,put,load,AGENTS,DISPLAYS,design,config,slot,orig
import grade712 as syntax
from grade712 import write
import hits801
import numpy as np
OUT=ROOT/'results/program/809'
FIELDS='joint method arguments valid eos invalid wrong payload copied near tokens inputs outputs'.split()
CONDS=[a+'.'+d for a in AGENTS for d in DISPLAYS]
GROUPS=('all','incoming','earlier')
DRAWS=10000
def compare():
    contrasts={}
    def d(x,y):return collections.Counter({x:1,y:-1})
    def sub(a,b):
        r=a.copy();r.subtract(b);return {k:v for k,v in r.items()if v}
    def dependency(p,view='RE'):
        return d(p+'.'+view,p+'.D')
    for policy,name in [('R','expert'),('B','mixed'),('L','names')]:
        e,w=policy+'E',policy+'W'
        for view in DISPLAYS:
            contrasts[name+'.'+view]=d(e+'.'+view,w+'.'+view)
            if view!='D':
                contrasts[name+'.gain.'+view]=sub(dependency(e,view),dependency(w,view))
        for p in (e,w):
            contrasts[p+'.read']=dependency(p)
            for a in ('R','L'):contrasts[p+'.upgrade.'+a]=d(p+'.'+a+'E',p+'.'+a+'W')
        for v in ('R','L'):
            contrasts[name+'.interaction.'+v]=sub(contrasts[e+'.upgrade.'+v],contrasts[w+'.upgrade.'+v])
    contrasts['buffer']=sub(collections.Counter(contrasts['expert.gain.RE']),contrasts['mixed.gain.RE'])
    for high,low in [('BE.RE','BE.D'),('BE.RE','RE.RE'),('BE.RE','LE.LE'),('BE.RE','D.D'),
                     ('BE.D','D.D'),('BE.D','LE.LE'),('LE.LE','D.D'),('RE.RE','D.D'),
                     ('LE.LE','RE.RE'),('BE.LE','LE.LE'),('RE.RE','RW.RW'),('BE.RE','BW.RW'),('LE.LE','LW.LW')]:
        contrasts[high+'-'+low]=d(high,low)
    assert all(set(v)<=set(CONDS)and sum(v.values())==0 for v in contrasts.values())
    assert contrasts['expert.gain.RE']=={'RE.RE':1,'RE.D':-1,'RW.RE':-1,'RW.D':1}
    return contrasts
def seal(m):
    a=hits801.OUT/'checked.json';q=load(a)
    assert q['proof']==design.ranks()[1]and q['files']['cases']==sha(hits801.OUT/'cases.csv')
    agents={};checks={};bills=[]
    for p in AGENTS:
        x=config(m,p)
        calls,info,checked,source=fitted.access(x)
        agents[p]=calls;checks[p]=source
        device=load(fitted.runfolder(x,info['job'])/'environment.json')['gpu']
        original=device
        if p in design.RESTORE:
            y=design.legacy(x)
            jj=load(design.base.dest(y)/'checked.json')['job']
            original=load(design.base.folder(y,jj)/'environment.json')['gpu']
        overlap=checked['overlap']
        fee=dict(model=m,fit=p,training_device=original,serving_device=device,job=info['job'],restore=int(p in design.RESTORE),
                 overlap=overlap.get('checks',0),reproduced=overlap.get('same',0),elapsed=info['elapsed'])
        for h in ('steps','inputs','outputs','padded'):
            fee['training_'+h]=sum(v[h]for v in info['bills'])
        for h in ('inputs','outputs','padded','distinct'):
            fee['ask_'+h]=sum(v[h]for v in info['served'].values())
        bills.append(fee)
    assert all(z['training_steps']==264 for z in bills)and len({z['training_outputs']for z in bills})==1
    scripts=[Path(__file__),Path(syntax.__file__),Path(fitted.__file__),Path(design.__file__),a]
    return agents,bills,dict(records=checks,versions={str(p.resolve().relative_to(ROOT)):sha(p)for p in scripts})
def metrics(x,g,ret,near):
    y,v=syntax.check(x,g)
    invalid=1-v['valid'];other=int(v['valid']and not v['method']);payload=int(v['valid']and v['method']and not v['joint'])
    assert invalid+other+payload+v['joint']==1
    predicted=orig.call(dict(action=y,args=syntax.parse(x)[1]))if v['valid']else None
    v.update(invalid=invalid,wrong=other,payload=payload,copied=int(predicted in ret),near=int(predicted in near),
             inputs=x['inputs'],outputs=x['outputs'],tokens=x['inputs']+x['outputs'])
    return [v[k]for k in FIELDS]
def collect(m):
    # Generation records for every model must be complete before the reference join.
    agents,bills,proof=seal(m)
    syntax.test();gold=syntax.tape()
    with (hits801.OUT/'cases.csv').open()as f:
        lookup={(int(x['checkpoint']),x['key']):x for x in csv.DictReader(f)}
    assert len(lookup)==2592
    rows=[];cases=[];matrix=[];candidates=design.ranks()[0]
    for j in (1,2,3):
        available={r['key']:r for r in orig.memory(j)}
        calls={orig.call(r)for r in available.values()}
        keys=sorted(k for k,x in gold.items()if x['at']<=j)
        assert len(keys)==16*len(orig.old.state(j)[0])
        for k in keys:
            g=gold[k];u=lookup[j,k]
            assert u['api']==hx(g['action'])and int(u['source'])==g['at']+1
            assert int(u['installed'])==int(g['at']==j)
            record=dict(key=k,api=u['api'],source=g['at']+1,release=j+1,incoming=int(u['installed']),
                        seen=int(u['repeat']),stored=int(u['contains']),empty=int(u['empty']))
            for rule in 'WE':
                for h in ('tool1','tool2','call1','call2','near_new'):record[rule+'_'+h]=int(u[rule+'_'+h])
            ranks=candidates[j][k]
            near={w:{orig.call(available[y])for y in ranks[w]}for w in 'WE'}
            assert all(int(orig.call(g)in near[w])==record[w+'_call2']for w in 'WE')
            identical={};vals=[]
            for when in ('before','after'):
                tag=slot(j,when);batch=[]
                for p in AGENTS:
                    seq=agents[p][tag]
                    assert seq['index']==j-int(when=='before')
                    route=seq['routes'][k]
                    for v in DISPLAYS:
                        key=route[v];ans=seq['proposals'][key]
                        handles=(key,ans['digest'],ans['inputs'])
                        assert identical.setdefault(v,handles)==handles
                        scores=metrics(ans,g,calls,near[v[-1]]if v!='D'else set())
                        batch.append(scores)
                        cases.append(dict(model=m,fit=p,view=v,when=when,**record,**dict(zip(FIELDS,scores,strict=True))))
                vals.append(batch)
            rows.append(record);matrix.append(vals)
    mat=np.array(matrix,float)
    assert mat.shape==(1792,2,len(CONDS),len(FIELDS))and len({v['key']for v in rows})==800
    return rows,mat,bills,proof,cases
def bootweights(rows):
    pools=collections.defaultdict(set)
    for x in rows:pools[x['source']].add(x['api'])
    apis=sorted(set.union(*pools.values()));assert len(apis)==50
    assert [len(pools[k])for k in range(1,5)]==[12,13,12,13]
    boot=np.zeros((DRAWS,50));rng=np.random.default_rng(11741)
    for _,group in sorted(pools.items()):
        n=len(group);idx=[apis.index(a)for a in sorted(group)]
        boot[:,idx]=rng.multinomial(n,[1/n]*n,DRAWS)
    return {a:j for j,a in enumerate(apis)},boot
def analysis(m,rows,raw):
    groups=collections.defaultdict(lambda:collections.defaultdict(lambda:collections.defaultdict(list)))
    for r,v in enumerate(rows):
        for z in ('all','incoming'if v['incoming']else'earlier'):
            tags=[z]
            if not v['seen']and not v['empty']:tags.append(z+'_novel')
            if not v['W_tool2']and v['E_tool2']:tags.append(z+'_added')
            if v['W_tool2']and not v['E_tool2']:tags.append(z+'_lost')
            if v['W_tool2']and v['E_tool2']:tags.append(z+'_both')
            if not v['E_tool2']:tags.append(z+'_E_miss')
            for tag in tags:groups[tag][v['release']][v['api']].append(r)
    names,boot=bootweights(rows)
    contrasts=compare();coeffs=np.array([[z.get(k,0)for k in CONDS]for z in contrasts.values()],float)
    units=collections.defaultdict(list)
    principal=['joint','method','arguments','valid','eos','invalid','wrong','payload','tokens']
    ids=[FIELDS.index(k)for k in principal]
    def levels(dest,meta,v):
        for j,phase in enumerate(['before','after']):
            for k,c in enumerate(CONDS):
                p,h=c.split('.')
                units[dest].append(dict(**meta,when=phase,fit=p,view=h,**dict(zip(FIELDS,v[j,k],strict=True))))
    def effects(meta,main,stdev=None):
        value=(coeffs@main[:,:,ids])
        value=np.concatenate([value,value[1:]-value[:1]],axis=0)
        joint,invalid,wrong,payload=[principal.index(k)for k in ('joint','invalid','wrong','payload')]
        def identity(values):
            assert np.max(np.abs(values[...,[joint,invalid,wrong,payload]].sum(axis=-1)))<1e-9
        identity(value)
        intervals=[]
        if stdev is not None:
            # Avoid allocating the entire (phase, contrast, metric, draw) tensor.
            for h in range(len(principal)):
                x=stdev[:,:,:,h]@coeffs.T
                x=np.concatenate([x,x[:,1:]-x[:,:1]],axis=1)
                intervals.append(np.quantile(x,[.025,.975],axis=0))
        for i,phase in enumerate(['before','after','after-before']):
            for j,k in enumerate(contrasts):
                for h,label in enumerate(principal):
                    lo,hi=intervals[h][:,i,j]if intervals else ('','')
                    units['effects'].append(dict(**meta,when=phase,contrast=k,metric=label,point=value[i,j,h],lo=lo,hi=hi))
    for tag,data in sorted(groups.items()):
        sums=np.zeros((50,*raw.shape[1:]))
        mass=np.zeros(50);n=0;keys=set();stages=[]
        for j,slice_ in sorted(data.items()):
            stage=[]
            for a,idx in slice_.items():
                u=names[a];v=raw[idx].mean(0);w=1/(len(data)*len(slice_))
                sums[u]+=v*w;mass[u]+=w;stage.append(v);n+=len(idx)
                keys.update(rows[i]['key']for i in idx)
            mu=np.mean(stage,axis=0);stages.append(mu)
            levels('releases',dict(model=m,group=tag,release=j,n=sum(map(len,slice_.values())),apis=len(slice_)),mu)
        meta=dict(model=m,group=tag,n=n,unique=len(keys),apis=int((mass>0).sum()),stages=len(stages))
        mean=sums.sum(0)
        assert np.isclose(mass.sum(),1)and np.allclose(mean,np.mean(stages,axis=0))
        levels('means',meta,mean)
        draws=None
        if tag in GROUPS:
            assert len(data)==3 and np.allclose(boot@mass,1)
            assert n=={'all':1792,'incoming':608,'earlier':1184}[tag]
            z=sums[:,:,:,ids]
            draws=(boot@z.reshape(50,-1)).reshape(DRAWS,2,len(CONDS),len(ids))
        effects(meta,mean,draws)
    return dict(units)
def main(m):
    start=time.monotonic();rows,data,cost,checks,cases=collect(m)
    results=analysis(m,rows,data)
    p=OUT/m;p.mkdir(parents=True,exist_ok=False)
    files={k:write(p/(k+'.csv'),v)for k,v in dict(cases=cases,fees=cost,**results).items()}
    print('verified',put(p/'checked.json',dict(model=m,job=os.environ['SLURM_JOB_ID'],proof=checks,
          files=files,draws=DRAWS,elapsed=time.monotonic()-start)))
if __name__=='__main__':os.umask(0o077);main(*sys.argv[1:])
