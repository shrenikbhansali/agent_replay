"""SuperNI scoring on the fixed directions and rubric of WoodScene/FOREVER."""
from super503 import ROOT,os,sys,json,Path,sha,hx,put,HIDDEN,PROBE,public,load,CLASS,IDS,TASKS,ORDERS
from seal503 import locked,root
from statistics import mean
from functools import lru_cache
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import re,csv,math
WHEELS=ROOT/'env/super503.wheels'
EVAL=ROOT/'external/cl-code/WoodScene--FOREVER/src/eval_avgPerf_superni.py'
@lru_cache(None)
def setup():
    folder=TemporaryDirectory()
    for entry in WHEELS.read_text().splitlines():
        h,f=entry.split();p=ROOT/f
        assert sha(p)==h and p.parent==ROOT/'.bench/super503' and p.suffix=='.whl'
        with ZipFile(p)as z:
            assert all('..'not in Path(x).parts and not Path(x).is_absolute()for x in z.namelist())
            z.extractall(folder.name)
    sys.path.insert(0,folder.name)
    from rouge_score import rouge_scorer
    return folder,rouge_scorer.RougeScorer(['rougeL'],use_stemmer=True)
def label(t,y):
    y=y.strip().lower()
    if t=='task875':
        return next((k for k in ('joy','love','anger','fear','surprise')if re.search(r'\b'+k+r'\b',y)),y)
    p=re.search(r'\b([pn])\b',y)
    return p[1] if p else y
def score(t,y,z):
    x=y.strip().replace('</s>','').lower()
    if t in CLASS:return float(label(t,x)==z.lower())
    _,scorer=setup()
    return scorer.score(z.lower(),x)['rougeL'].fmeasure
def test():
    assert score('task875','Class joy.','joy')==1.
    assert score('task875','joy or fear','fear')==0.
    assert score('task363','Answer is p.','P')==1. and score('task363','negative','N')==0.
    assert score('task1687','this is N','n')==1.
    assert score('task002','cats run','cat runs')==1. and score('task002','','yes')==0.
    assert score('task073','(B)','B')==1. and score('task073','A','E')==0.
    print('scorer ok')
def csvfile(d,n,rows):
    with (d/n).open('x')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    return sha(d/n)
def run(m,o):
    test()
    d,doc,outputs=locked(m,o)
    assert all(z[0]<=18 and z[1]<=2 for z in doc['early'].values()),doc['early']
    source=public(PROBE);ref=public(HIDDEN)
    order=ORDERS[o]
    metric=[];item=[];totals=[];cost=[];overview=[]
    for v in IDS:
        bills=doc['proof'][v]['bills'];cost.extend(bills)
        scores=[]
        for j,t in enumerate(order):
            checkpoints=[0,j,j+1,15]
            sid={}
            for s in sorted(set(checkpoints)):
                hits=[]
                for x in source[t]:
                    k=x['id'];y,ni,no,clip=outputs[v][s][k]
                    rate=score(t,y,ref[k])
                    item.append(dict(policy=v,stage=s,task=t,id=k,score=rate,strict=int(y.strip().lower()==ref[k].lower()),
                                inp=ni,out=no,cap=clip))
                    hits.append(rate)
                assert len(hits)==24
                sid[s]=mean(hits)
            base,before,own,final=(sid[i]for i in checkpoints)
            scores.append(dict(policy=v,task=t,position=j+1,base=base,before=before,own=own,final=final,
              bwt=final-own,fwt=before-base))
        metric.extend(scores)
        avg=lambda p,g:mean(r[p]for r in g)
        stats=dict(base=avg('base',scores),immediate=avg('own',scores),final=avg('final',scores),old=avg('final',scores[:-1]),
                   newest=scores[-1]['final'],bwt=avg('bwt',scores[:-1]),fwt=avg('fwt',scores[1:]))
        assert abs(stats['final']-stats['immediate']-stats['bwt']*14/15)<1e-7
        totals.append(dict(policy=v,**stats))
        c=doc['proof'][v]
        overview.append(dict(policy=v,extra=sum(u['repeat_n']for u in bills),peak=max(u['resident_payload']for u in bills),
                    extra_tokens=sum(u['repeat_inp']+u['repeat_out']for u in bills),extra_padded=sum(u['repeat_padded']for u in bills),
                    repeat_steps=sum(u['repeat_steps']for u in bills),train_s=c['train_s'],eval_s=c['eval_s']))
        print(v,' '.join(str(round(100*w,2))for w in stats.values()))
    assert len(item)==1392*len(IDS)
    by={x['policy']:x for x in totals};contrasts=[]
    for a,b in ('AE','AB','BR','RE','KE','ES','KS','BS','BE'):
        contrasts.append(dict(contrast=a+'-'+b,**{k:by[a][k]-by[b][k]for k in ('old','final','bwt','fwt','immediate','newest')}))
    arts={k:csvfile(d,k,v)for k,v in [('aggregate.csv',totals),('tasks.csv',metric),('items.csv',item),
                  ('ledger.csv',cost),('cost.csv',overview),('contrasts.csv',contrasts)]}
    print(put(d/'graded.json',dict(seal=sha(d/'seal.json'),files=arts,scripts={p.name:sha(p)for p in [Path(__file__),EVAL,WHEELS]})))
if __name__=='__main__':
    os.umask(0o077)
    if len(sys.argv)==1:test()
    else:run(*sys.argv[1:])
