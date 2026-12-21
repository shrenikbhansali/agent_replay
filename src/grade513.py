"""Post-commitment metrics. All task-level scores refer to the 513 fixed-capacity calibration only."""
from seal513 import ROOT,OUT,Path,locked,public,PROBES,sys,os,load,put,sha,TASKS,ORDERS,NAMES,CAPS
from panel500 import ANSWER
import metric500 as scoring
from statistics import mean
import csv,itertools,math
def csvfile(f,rows):
    with f.open('x')as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return sha(f)
def metrics(task_order,values):
    scores=lambda s,t:values[s,t]
    base=mean(scores(0,t)for t in task_order)
    d=mean(scores(j+1,t)for j,t in enumerate(task_order))
    last=mean(scores(8,t)for t in task_order)
    old=mean(scores(8,t)for t in task_order[:-1])
    new=scores(8,task_order[-1])
    area=mean(mean(scores(s,t)for t in task_order[:s])for s in range(1,9))
    bwt=mean(scores(8,t)-scores(j+1,t)for j,t in enumerate(task_order[:-1]))
    fwt=mean(scores(j,t)-scores(0,t)for j,t in enumerate(task_order)if j>0)
    assert abs(8*last-(7*old+new))<1e-9
    assert abs(last-d-7*bwt/8)<1e-9
    return dict(base=base,diagonal=d,final=last,old=old,last_task=new,bwt=bwt,fwt=fwt,area=area)
def main(m,o):
    root,seal,records=locked(m,o)
    scoring.test()
    print('first',seal['early'])
    for v in NAMES:
        assert all(x<=10 for x in seal['early'][v]),'Check device and stage mismatch before opening answers'
    order=ORDERS[o]
    probes=public(PROBES)
    refs=public(ANSWER)
    all_scores={};table=[];cost=[];items=[];stats=[];bytask=[]
    for v in NAMES:
        r=records[v];a=seal['costs'][v]
        cost.append(dict(model=m,order=o,policy=v,job=a['job'],unique_extra=a['memory']['unique'],peak_token_bytes=a['memory']['peak'],**{k+'_'+w:val for k,q in a['cost'].items()for w,val in q.items()}))
        for s in range(9):
            for j,t in enumerate(order):
                acc=[];lens=[];fail=[];strict=[];empty=[]
                for q in probes[t]:
                    key=q['id'];y,inp,n,cap=r[s][key];z=refs[key]
                    sc=scoring.evaluate(t,q['prompt'],y,z)
                    assert 1<=n<=CAPS[t] and (not cap or n==CAPS[t])
                    cleaned=scoring.evaluate(t,q['prompt'],y.strip(),z.strip()) if t in (TASKS[0],TASKS[1],TASKS[4],TASKS[5],TASKS[6])else sc
                    if y.strip()==''and t=='20Minuten'and y!='':assert 0<=sc<=1
                    lens.append(n);fail.append(cap);empty.append(int(not y.strip()));strict.append(cleaned)
                    all_scores[v,s,t,key]=sc
                    items.append(dict(policy=v,stage=s,task=t,id=key,score=sc,strip=cleaned,inp=inp,out=n,capped=cap))
                    acc.append(sc)
                assert len(acc)==64
                table.append(dict(policy=v,stage=s,after=order[s-1]if s else 'base',task=t,position=j+1,n=len(acc),
                                  score=mean(acc),trim=mean(strict),generated=sum(lens),capped=sum(fail),empty=sum(empty)))
        vals={(x['stage'],x['task']):x['score']for x in table if x['policy']==v}
        for j,t in enumerate(order):
            bytask.append(dict(policy=v,task=t,position=j+1,base=vals[0,t],before=vals[j,t],own=vals[j+1,t],
                final=vals[8,t],bwt=vals[8,t]-vals[j+1,t],fwt=vals[j,t]-vals[0,t]))
        stat=metrics(order,vals);print(v,[(k,round(w*100,2))for k,w in stat.items()],flush=True)
        stats.append(dict(policy=v,**stat))
    assert len(all_scores)==len(items)==4*9*8*64
    diffs=[]
    for v,w in [('R','C'),('B','C'),('L','C'),('B','R'),('B','L'),('R','L')]:
        for t in order:
            delta=[all_scores[v,8,t,q['id']]-all_scores[w,8,t,q['id']]for q in probes[t]]
            diffs.append(dict(contrast=v+'-'+w,task=t,n=64,delta=mean(delta),higher=sum(x>0 for x in delta),lower=sum(x<0 for x in delta)))
    arts={k:csvfile(root/k,rows)for k,rows in [('items.csv',items),('matrix.csv',table),('cost.csv',cost),('aggregate.csv',stats),
                            ('tasks.csv',bytask),('paired.csv',diffs)]}
    print(put(root/'graded.json',dict(seal=sha(root/'seal.json'),files=arts,scripts={p.name:sha(p)for p in [Path(__file__),*scoring.deps()]})))
if __name__=='__main__':
    os.umask(0o077)
    main(*sys.argv[1:])

