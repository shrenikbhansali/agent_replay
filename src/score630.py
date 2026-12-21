"""Evaluate committed decisions by source family. Keep the deployment independent of the outcomes."""
import sqlite3,sys,os,collections,itertools,math
import navigate629 as sim
import trend564 as trend
from navigate629 import choose,ROOT,Path,hx,sha,put,load,lib,cold,play,data,cur
from trend564 import write,np
OUT=ROOT/'results/program/630'
SEED=10630
DETAIL=('valid','joint','routine','item','place','inputs','outputs','offered','copy','demo','matched','same')
NATIVE=('win','at15','steps','invalid','missed','falsewin','calls','exercised','manual')
def proofs():
    info=cur.OUT/'cohorts.json';assert load(cur.LOCK)['proof']==sha(info)
    return load(info),sha(info)
def resources(mode,a,job=None):
    records={};loc='fixed' if mode=='combine'else mode
    if mode=='parse':
        outputs,r,records['calls']=choose.access(a)
        _,_,routes,examples,stamp=choose.queries()
        assert r==stamp
        info=dict(examples=examples,routes=routes,msgs=outputs)
        paths={}
    else:
        obj=sim.config(a.m,a.src,a.decoder,loc)
        info,paths,records['rollout']=sim.checked(obj)
    direct={}
    if mode=='combine':
        x=play.options(a.m,job,'menu')
        z,records['manual']=play.certified(x)
        direct={r['case']:r for r in z}
        assert len(direct)==120
    metadata,records['metadata']=proofs()
    _,desc=lib.audit.enrolled()
    return info,paths,direct,metadata,desc,records
def skills(k):
    if k<3:return {}
    previous=set(choose.history(k,'E')[0])
    single={}
    for label in ('A','B'):
        code,=set(choose.history(k,label)[0])-previous
        single[code]=label
    assert len(single)==2
    return single
def predictions(mode,info,paths,direct):
    for arm,route in info['routes'].items():
        k=int(arm[:3]);repertoire=arm[3];examples=arm[4];valid=skills(k)
        if mode=='combine'and(repertoire!='J'or k not in (0,3,4,8,16,32)):continue
        bank,pool=choose.history(k,repertoire)
        records={e['key']:e for e in pool}
        options='EABJ'if mode=='combine'and k>=3 else 'J'
        for install in options:
            available=set(choose.history(k,install)[0])if mode=='combine'else set(bank)
            for case,index in route.items():
                text=info['msgs'][index];proposal=lib.decode(text['text'],bank)
                call=lib.emit(proposal)if proposal else None
                routine=proposal['code']if proposal else None
                displayed=[records[s]for s in info['examples'][arm][case]]
                selected='';raw={};cost=collections.Counter()
                bill=dict(inputs=text['inputs'],outputs=text['outputs'])
                if paths:
                    other=paths[info['trials'][arm][case]]
                    assert other['case']==case
                    if direct:
                        manual=direct[case]
                        assert all(other[q]==manual[q]for q in ('case','first','mission'))
                    if direct and routine not in available:
                        raw=manual;selected='manual'
                        cost.update(dict(calls=1+manual['steps'],inputs=manual['inputs'],outputs=manual['outputs']))
                    else:
                        raw=other;selected='procedure'
                        cost.update(dict(calls=1))
                elif direct:raise AssertionError
                if mode=='combine':
                    tag=arm+install
                else:tag=arm
                yield dict(case=case,tag=tag,k=k,repertoire=repertoire,memory=examples,
                    installed=install if direct else repertoire,call=call or '',isnew=valid.get(routine,''),
                    selected=selected,displayed=displayed,proposal=proposal,bill=bill,cost=cost,out=raw)
    if direct:
        for case,x in direct.items():
            yield dict(case=case,tag='primitive',k=0,repertoire='-',memory='-',installed='-',call='',isnew='',
                selected='manual',displayed=[],proposal=None,bill=dict(inputs=0,outputs=0),cost=dict(calls=x['steps'],
                inputs=x['inputs'],outputs=x['outputs']),out=x)
def evaluate(pred,meta,desc):
    q=pred['case'];d=desc[q];role=meta['roles'][q]
    ref=lib.audit.triple(d)
    form=pred.pop('proposal')
    response=lib.label(form)if form else (None,None,None)
    c,o,p=(int(a==b)for a,b in zip(response,ref))
    y=c*o*p
    trial=pred.pop('out')
    charge=collections.Counter(pred.pop('bill'));charge.update(pred.pop('cost'))
    visible=pred.pop('displayed')
    human=data.lessons.human(d)
    f=pred['call'];callable_codes=set(choose.history(pred['k'],pred['repertoire'])[0])if pred['repertoire']!='-'else set()
    pred.update(room=d['room'],role=role,reference=ref[0],valid=int(bool(form)),joint=y,routine=c,item=o,place=p,
        inputs=charge['inputs'],outputs=charge['outputs'],offered=int(any(lib.label(dict(code=code,obj='x',place='y'))[0]==ref[0]for code in callable_codes)),
        copy=int(any(z['call']==f for z in visible)),demo=len(visible),
        matched=int(any(lib.label(dict(code=x['call'].split(' | ')[0],obj='a',place='b'))[0]==ref[0]for x in visible)),
        same=int(any(data.lessons.norm(x['q'])==data.lessons.norm(human)for x in visible)))
    if trial:
        w=trial['win'];n=trial['steps']
        assert w in (0,1)and n<=50 and trial['mission']==hx(human)
        pred.update(win=w,at15=int(w and n<=15),steps=n,invalid=trial['invalid'],missed=y*(1-w),
                    falsewin=w*(1-y),calls=charge['calls'],exercised=int(pred['selected']=='procedure'and bool(form)),manual=int(pred['selected']=='manual'))
    return pred
def deltas(mode):
    suffix='J'if mode=='combine'else''
    for k in (3,4,8,16,32):
        f=lambda h,v:choose.name(k,h,v)+suffix
        for u,v in ('L0','LR','UL','U0'):
            yield f('J',u),f('J',v)
        for v in '0LR':
            yield f('J',v),choose.name(0,'J',v)+suffix
        if mode=='combine':
            for v in '0LRU':
                for h in 'EABJ':yield choose.name(k,'J',v)+h,'primitive'
                for u,w in ('JE','JA','JB','AB'):yield choose.name(k,'J',v)+u,choose.name(k,'J',v)+w
        elif k in (8,32):
            for v in '0LRU':
                for u,w in ('JE','JA','JB','AB'):yield f(u,v),f(w,v)
def summarize(rows,mode):
    tags=list(dict.fromkeys(x['tag']for x in rows));key=[x['key']for x in choose.public()]
    z={(x['tag'],x['case']):x for x in rows}
    assert len(z)==len(rows)==len(tags)*120
    fields=DETAIL+(()if mode=='parse'else NATIVE)
    summary=[];effects=[]
    for group,parts in [('all','EAB'),('early','E'),('later','AB'),('A','A'),('B','B')]:
        keys=[u for u in key if z[tags[0],u]['role']in parts]
        clusters=[z[tags[0],u]['room']for u in keys]
        weights,omit=trend.plan(clusters,SEED)
        table={}
        for tag in tags:
            batch=np.array([[z[tag,k][metric]for metric in fields]for k in keys])
            sums=dict(zip(fields,map(int,batch.sum(0))))
            table[tag]=batch[:,fields.index('joint'if mode=='parse'else'win')]
            summary.append(dict(group=group,tag=tag,n=len(keys),rooms=len(set(clusters)),**sums))
        pairs=list(deltas(mode))
        dd=np.array([table[a]-table[b]for a,b in pairs]).T
        lo,hi=np.quantile(weights@dd,[.025,.975],axis=0)
        dropped=omit@dd
        for i,(x,y)in enumerate(pairs):
            effects.append(dict(group=group,left=x,right=y,n=len(keys),estimate=dd[:,i].mean(),lo=lo[i],hi=hi[i],minimum=dropped[:,i].min(),
                      maximum=dropped[:,i].max(),up=int((dd[:,i]>0).sum()),down=int((dd[:,i]<0).sum())))
    return dict(summary=summary,effects=effects,cases=rows)
def run(mode,m,src,decoder,*manual):
    assert mode in ('parse','fixed','current','combine')and len(manual)==int(mode=='combine')
    a=choose.config(m,src,decoder)
    info,paths,direct,meta,desc,refs=resources(mode,a,*manual)
    rows=[evaluate(z,meta,desc)for z in predictions(mode,info,paths,direct)]
    tables=summarize(rows,mode)
    dest=OUT/a.m/a.src/a.decoder/mode
    if manual:dest=dest/manual[0]
    dest.mkdir(parents=True,exist_ok=False)
    files={k:write(dest/(k+'.csv'),v)for k,v in tables.items()}
    print('verified',put(dest/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],args=vars(a),manual=manual,files=files,refs=refs,
           code={p.name:sha(p)for p in map(Path,[__file__,sim.__file__,trend.__file__,play.__file__,choose.__file__])},resamples=trend.K)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
