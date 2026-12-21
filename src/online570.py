"""Locked, path-conditional analysis. Collect decisions only after closing each full stream."""
import sqlite3,sys,os,collections,math,types
import revisit571 as revisit
from revisit571 import field,own,up,flow,deploy,src,DS,t,ROOT,Path,load,sha,hx,put
import trend564 as trend
from audit514 import write
import numpy as np
DOC=ROOT/'notes/570_pre.md'
OUT=ROOT/'results/program/570'
FIELDS=('win','reward','area','calls','steps','tokens','decode','native','invalid','stuck','automated','case_actions',
             'lookups','at5','at10','at15','ended','no_change','repeated','auto_repeat','reader_same','padded','decwidth')
def adapt(f):
    return types.FunctionType(f.__code__,dict(f.__globals__,FIELDS=FIELDS,asrow=asrow),f.__name__,f.__defaults__,f.__closure__)
def asrow(x):return {k:float(y)for k,y in zip(FIELDS,x)}
contrast=adapt(trend.differences);totals=adapt(trend.totals)
def info(m,draw,order,v,step):
    seq=own.OUT/m/('bank'+draw)/order/v/str(step)
    closed=list(seq.glob('*/closed.json'))
    assert len(closed)==1,seq
    return closed[0].parent.name
def route(m,draw,order,v):
    return field.history(m,draw,order,v,info(m,draw,order,v,6))
def select(m,draw,order,v):
    history=route(m,draw,order,v)
    data=[];proof={};stats=[];frames={}
    for i in range(7):
        a,job,pin=history[i]
        f,q,z,proof[i]=own.unlock(a,job)
        assert pin==proof[i]
        doc=load(q/'complete.json')
        cases=own.item(f,z,'stats')
        assert len(cases)==doc['n']
        if i<6:
            for d in DS:
                sub=[x for x in cases if x['domain']==d]
                signature=hx([[v['case'],v['initial'],v['mission']]for v in sub])
                assert signature==z['inputs'][d]
                frames[d+str(i+1)]=signature
                assert [x['case']for x in sub]==axis(d,order,[i+1])
                assert sum(v['win']for v in sub)==z['summary'][d]['wins']
                assert sum(v['steps']for v in sub)==z['summary'][d]['steps']
                assert sum(v['calls']for v in sub)==doc['log'][d]['total']['calls']
            data.extend(cases)
        timing=dict(arm=v,update=i,job=job,validator=z['validator'],n=doc['n'],wall=doc['seconds'],audit=z['seconds'],
                 fit=doc['adapt'],commands=sum(x['steps']for x in cases),eligible=sum(x['eligible']for x in z['summary'].values()),
                 calls=sum(x['calls']for x in cases),inputs=sum(x['tokens']for x in cases),decode=sum(x['decode']for x in cases))
        extra=dict(old=0,repeats=0,training_inputs=0,training_outputs=0,training_padded=0,scored=0,train_seconds=0,score_seconds=0)
        if i and v!='M':
            loc=q/'update';r=load(loc/'receipt.json')
            assert doc['update']==sha(loc/'receipt.json')
            assert r['selected']==sha(loc/'selected.json')and r['trace']==sha(loc/'trace.json')
            for k,p in load(loc/'selected.json').items():
                extra['old']+=int(k[-1])*p['n'];extra['repeats']+=p['n']-p['unique']
            for row in load(loc/'trace.json'):
                extra['training_inputs']+=row['inp'];extra['training_outputs']+=row['out'];extra['training_padded']+=row['padded']
            for stem in ('pre','post'):
                assert r[stem]==sha(loc/(stem+'.json'))
                extra['scored']+=load(loc/(stem+'.json'))['padded']
            extra.update(train_seconds=r['time']['train'],score_seconds=r['time']['score'])
        if i and v=='M':
            h=sha(q/'calibration.json')
            assert doc['update']==hx([h,doc['policy']])
            extra['scored']=load(q/'calibration.json')['padded']
            extra['score_seconds']=''
        stats.append(dict(**timing,**extra))
    return data,proof,stats,frames,history
def repeats(m,draw,order,v,origin,prior):
    data=[];proof={};ledger=[];frames={}
    if v=='F':
        a,job,pin=origin[0]
        f,q,z,p=own.unlock(a,job)
        assert pin==p
        proof['1']=p
        data.extend(own.item(f,z,'stats'))
        frames.update({d+'1':z['inputs'][d]for d in DS})
        doc=load(q/'complete.json')
        ledger.append(dict(arm=v,blocks='1',job=job,validator=z['validator'],wall=doc['seconds'],audit=z['seconds']))
    for blocks in (('23','456')if v=='F'else('123','456')):
        loc=revisit.OUT/m/('bank'+draw)/order/v/blocks
        c=loc/'graded.json';z=load(c);job=z['job']
        stamp=origin[0 if v=='F'else 6]
        a=revisit.config(m,draw,order,stamp[0].initial,v,stamp[1],blocks)
        assert vars(a)==z['config']and loc==revisit.dest(a)
        raw=revisit.raw(a,job);r=revisit.ref(a,job)
        assert z['source']==sha(raw/'complete.json')and z['file']==sha(loc/'stats.json')
        assert r['proof']==revisit.install(a)[3]and stamp[2]==r['proof']['receipt']
        proof[blocks]=sha(c)
        ledger.append(dict(arm=v,blocks=blocks,job=job,validator=z['verify'],wall=r['time'],audit=z['time']))
        seg=load(loc/'stats.json')
        for b in blocks:
            for d in DS:
                sub=[x for x in seg if x['domain']==d and x['stage']==int(b)]
                sig=hx([[x['case'],x['initial'],x['mission']]for x in sub])
                assert sig==r['frames'][d+b]and [x['case']for x in sub]==axis(d,order,[int(b)])
                assert sum(x['steps']for x in sub)==r['log'][d+b]['decisions']
                frames[d+b]=sig
        data.extend(seg)
    assert frames==prior and len(data)==2400
    return data,proof,ledger
def axis(d,order,steps):
    return [hx(k)for i in steps for k in src.frame.requests(d,order,i)]
def matrices(data,order,steps):
    out={};keys={}
    for d in DS:
        keys[d]=axis(d,order,steps);out[d]={}
        for v,by in data.items():
            rows=[by[k]for k in keys[d]]
            assert all(r['domain']==d and r['stage']in steps and r['win']in (0,1)for r in rows)
            mat=np.array([[x[k]for k in FIELDS]for x in rows],dtype=float)
            assert np.isfinite(mat).all()
            out[d][v]=mat
    return out,keys
def run(m,draw,order,arms,analysis):
    own.prepare();assert analysis in ('core','warm','repeat')
    assert arms.startswith('UG')and len(set(arms))==len(arms)and set(arms)<=set('UGENKM')
    paths={v:route(m,draw,order,v)for v in arms}
    assert len({z[0][2]for z in paths.values()})==1
    if analysis!='core':
        for v in ('F'+arms if analysis=='repeat'else'F'):
            for blocks in (('23','456')if v=='F'else('123','456')):
                assert (revisit.OUT/m/('bank'+draw)/order/v/blocks/'graded.json').is_file()
    ledger=[];costs=[];seals={};results={};frames=None
    for v in arms:
        rows,proof,times,start,path=select(m,draw,order,v)
        assert len(rows)==2400 and paths[v]==path
        if frames is None:frames=start
        assert frames==start
        results[v]=rows;seals[v]=proof;ledger.extend(times)
    pairs=[('G','U')]
    for x,y in [('G','E'),('U','N'),('G','N'),('E','U'),('U','M'),('U','K'),('G','M'),('G','K'),('M','K')]:
        if x in arms and y in arms:pairs.append((x,y))
    if analysis!='core':
        results['F'],seals['F'],extra=repeats(m,draw,order,'F',paths['U'],frames);costs.extend(extra)
        pairs.extend((v,'F')for v in arms)
    if analysis=='repeat':
        for v in arms:
            key=v+'2'
            results[key],seals[key],extra=repeats(m,draw,order,v,paths[v],frames);costs.extend(extra)
            pairs.extend([(key,v),(key,'F')])
        pairs.extend([('G2','U2')])
    data={k:{x['case']:x for x in items}for k,items in results.items()}
    allids=axis('home',order,range(1,7))+axis('grid',order,range(1,7))+axis('shop',order,range(1,7))
    assert len(set(allids))==2400 and all(set(x)==set(allids)for x in data.values())
    assert all(data[v][k]==data['U'][k]for k in allids if data['U'][k]['stage']==1 for v in arms)
    attr,_=trend.truth()
    summary=[];effects=[];joint=[];sensitivity=[];instances=[];groups=[]
    for label,steps in [(i,[i])for i in range(1,7)]+[('all',range(1,7)),('later',range(2,7))]:
        trial,keys=matrices(data,order,steps)
        for d,by in trial.items():
            for i,j in pairs:
                x=by[i][:,0];y=by[j][:,0]
                joint.append(dict(stage=label,domain=d,contrast=i+'-'+j,n=len(x),both=int(x@y),gain=int(x@(1-y)),
                                 loss=int((1-x)@y),neither=int((1-x)@(1-y))))
            groups.append(dict(stage=label,domain=d,n=len(keys[d]),primary=len(set(trend.labels(d,attr,keys[d]))),
                           alternate=len(set(trend.labels(d,attr,keys[d],True)))))
        summary.extend(totals(trial,label))
        if label in ('later','all',6):
            effects.extend(contrast(trial,pairs,trend.plans(attr,keys),label))
            sensitivity.extend(contrast(trial,pairs,trend.plans(attr,keys,True),label,'level'))
    for k in allids:
        for v,table in data.items():
            x=table[k]
            instances.append(dict(case=k,stage=x['stage'],domain=x['domain'],arm=v,masked=x.get('masked',''),
                                  **{s:x[s]for s in FIELDS}))
    loc=OUT/m/('bank'+draw)/order/arms/analysis
    loc.mkdir(exist_ok=False,parents=True)
    tables=dict(summary=summary,effects=effects,groups=groups,instances=instances,joint=joint,sensitivity=sensitivity,ledger=ledger)
    if costs:tables['second']=costs
    files={k:write(loc/(k+'.csv'),v)for k,v in tables.items()}
    deps=[DOC,Path(__file__),Path(trend.__file__),Path(revisit.__file__),Path(field.__file__),trend.ATTR/'checked.json']
    print('done',put(loc/'verified.json',dict(files=files,pins={p.name:sha(p)for p in deps},seals=seals,
           frames=frames,job=os.environ['SLURM_JOB_ID'])))
    for z in effects:
        if z['stage']=='later'and z['domain']=='mean'and z['metric']=='win':
            print('effect',z['contrast'],*(round(100*z[k],3)for k in ('estimate','lo','hi')))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
