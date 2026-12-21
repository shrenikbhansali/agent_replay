"""Diagnostic language agreement after prediction lock and native outcomes after trace verification."""
import sqlite3,os,sys,collections,itertools,functools
import execute602 as sim
from execute602 import ask,ROOT,Path,put,sha,hx,load,data,lang,lib
import trend564 as trend
from trend564 import write,np
OUT=ROOT/'results/program/603'
K=trend.K
SALT=10603
Q=('valid','routine','obj','place','args','joint','inputs','outputs')
Y=('win','at15','steps','invalid','unused','falsewin','missed')
def sets(history,m,v,desc,bank):
    batches=data.training(history,m,v)
    rows=sum(batches,[])
    triples={tuple(lib.label(lib.decode(x['call'],bank)))for x in rows}
    real={lib.audit.triple(desc[x['key']])for x in rows}
    return dict(surface={lib.lessons.norm(x['q'])for x in rows},target=real,emitted=triples,room={desc[x['key']]['room']for x in rows})
def records(a,all_,paths,desc,history,bank):
    lines,goals,lookup,memory,jobs,index,refs=all_
    prior={v:sets(history,a.m,v,desc,bank)for v in data.ALL}
    for option in sim.OPTIONS if paths else ('parse',):
        for name in sorted(index):
            v,f=name
            pool=prior[v]
            for k,r in goals.items():
                q=lines[name][k]
                code=index[name][k]
                pred=jobs[code]['form'];d=desc[k];gold=lib.audit.triple(d)
                value=tuple(lib.label(pred))if pred else (None,None,None)
                valid=int(bool(pred));c,o,p=(int(x==y)for x,y in zip(value,gold))
                z=dict(locator=option,arm=name,case=k,room=d['room'],task=gold[0],
                    seen_text=int(lib.lessons.norm(r['q'])in pool['surface']),seen_triple=int(gold in pool['target']),
                    seen_label=int(gold in pool['emitted']),seen_room=int(d['room']in pool['room']),
                    demo_text=int(lib.lessons.norm(r['q'])in prior['D']['surface']),demo_triple=int(gold in prior['D']['target']),
                    demo_room=int(d['room']in prior['D']['room']),valid=valid,routine=c,obj=o,place=p,args=o*p,
                    joint=c*o*p,inputs=q['inputs'],outputs=q['outputs'])
                if paths:
                    y=paths[option][code]
                    assert y['case']==k and y['first']==r['reset'] and 0<=y['steps']<=50
                    w=y['win']
                    z.update(win=w,at15=w*int(y['steps']<=15),steps=y['steps'],invalid=y['invalid'],
                             unused=50-y['steps'],falsewin=w*(1-z['joint']),missed=z['joint']*(1-w),reason=y['reason'])
                yield z
PAIRS=['DW','DT','WB','DB','DU','DG','UG','UW','GW','WT','TB']
def contrasts(ops,arms):
    for op in ops:
        for pair in PAIRS:
            x,y=pair
            for k in '03':
                yield op,x+k+'-'+y+k,[(op,x+k,1),(op,y+k,-1)]
            yield op,x+'-'+y+'@3-0',[(op,x+'3',1),(op,y+'3',-1),(op,x+'0',-1),(op,y+'0',1)]
        for v in data.ALL:
            for i,j in ('30','31','01'):
                yield op,v+i+'-'+v+j,[(op,v+i,1),(op,v+j,-1)]
    if len(ops)==2:
        for arm in arms:yield 'memory-hand',arm,[('memory',arm,1),('hand',arm,-1)]
def summarize(rows,ops,arms,fields,keys):
    sub=collections.defaultdict(list)
    for r in rows:sub[(r['locator'],r['arm'])].append(r)
    clusters=[r['room']for r in sub[ops[0],arms[0]]]
    weights,drop=trend.plan(clusters,SALT)
    stats=[];more=[];totals={}
    assert len(keys)==120 and len(sub)==len(ops)*len(arms)
    for (op,arm),items in sub.items():
        assert [r['case']for r in items]==keys and [r['room']for r in items]==clusters
        totals[op,arm]=np.array([[r[k]for k in fields]for r in items],float)
        for strat in ('all','task','seen_text','seen_triple','seen_label','seen_room','demo_text','demo_triple','demo_room'):
            counts=collections.defaultdict(list)
            for row in items:counts[row[strat]if strat!='all'else '-'].append(row)
            for label,part in sorted(counts.items()):
                stats.append(dict(locator=op,arm=arm,subset=strat,group=label,n=len(part),
                                  **{k:sum(x[k]for x in part)for k in fields}))
    for op,title,expr in contrasts(ops,arms):
        scores=sum(w*totals[o,s]for o,s,w in expr)
        mu=scores.mean(0);boot=weights@scores;loo=drop@scores
        lo,hi=np.quantile(boot,[.025,.975],axis=0)
        for j,k in enumerate(fields):
            more.append(dict(locator=op,contrast=title,metric=k,n=len(keys),estimate=mu[j],lo=lo[j],hi=hi[j],
                 drop_min=loo[:,j].min(),drop_max=loo[:,j].max(),positive=int((scores[:,j]>0).sum()),
                 negative=int((scores[:,j]<0).sum())))
    return stats,more
def run(mode,*args):
    assert mode in ('parse','native')
    a=ask.config(*args)
    if mode=='parse':
        all_=sim.requests(a);paths=None;link=None
    else:
        all_,paths,link=sim.access(a)
    groups,desc=lib.audit.enrolled()
    bank,hist=data.verified()
    rows=list(records(a,all_,paths,desc,hist,bank))
    ops=sim.OPTIONS if paths else ('parse',)
    stats,more=summarize(rows,ops,sorted(all_[0]),Q+Y if paths else Q,list(map(hx,groups['probe'])))
    p=OUT/a.m/a.fit/a.language/mode;p.mkdir(parents=True,exist_ok=False)
    files={k:write(p/(k+'.csv'),data_)for k,data_ in [('cases',rows),('total',stats),('effects',more)]}
    print('verified',put(p/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],args=vars(a),spec=sim.pin(a),
        code=sha(Path(__file__)),plan=sha(Path(trend.__file__)),files=files,refs=all_[-1],native=link,k=K,salt=SALT)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
