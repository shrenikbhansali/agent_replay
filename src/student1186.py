"""Replay from a different collector family and vary the share of assisted examples."""
import sqlite3,os,sys,json,random,collections
from pathlib import Path
import logbank1185 as log
import credit1175 as c
from successor1168 import ar,s,l,h,st,hx,ROOT,put
from bxproof import load,read,sha
import successor1168 as u
PLAN=ROOT/'notes/1186_pre.md'
OUT=ROOT/'results/program/1186'
INDEX=log.OUT/'collectors.json'
def pins(m):
    files=[Path(__file__),PLAN,INDEX,Path(u.__file__),Path(c.__file__),Path(log.__file__),
           log.PLAN,Path(st.__file__),st.LOCK,Path(ar.__file__),ar.INDEX,u.INDEX]
    return dict(s.pins(m,'memory'),**{str(f.relative_to(ROOT)):sha(f)for f in files})
def select(donor,view,arm,subset):
    study=load(INDEX)
    assert study['sources']==log.pins()
    assert study['qwen']==sha(log.OUT/study['node']/'checked.json')
    pair=log.histories(donor,view,study['node'])
    record=study['panels'][donor+'/'+view]
    j,rows=pair[arm]
    assert j==record[arm]['job']
    common={x['key']for x,y in zip(pair['I'][1],pair['A'][1],strict=True)if x['win']and y['win']}
    assert len(common)==record['tasks']
    if subset=='all':data=[x for x in rows if x['win']]
    else:
        assert subset in ('common','dedup')
        data=[x for x in rows if x['key']in common]
        assert len(data)==len(common)
    assert data and all(x['win']for x in data)
    return j,data
def mask(ex,seed,practice):
    k={'cue':8,'none':0,'mix':4,'one':1,'two':2,'six':6,'seven':7,'episodes':4}[practice]
    grouped=collections.defaultdict(list)
    for key,*_ in ex:grouped[key.rsplit('_',1)[0]].append(key)
    out={}
    for i,game in enumerate(sorted(grouped,key=lambda g:hx([1186,seed,g]))):
        count=k
        if practice=='episodes':
            half=len(grouped)//2
            if i<half:count=8
            elif i<2*half:count=0
        assert len(grouped[game])==8
        for pos,key in enumerate(sorted(grouped[game],key=lambda key:hx([1160,seed,key]))):
            out[key]=pos<count
    assert len(out)==len(ex) and sum(out.values())==len(grouped)*k
    return out
def dataset(tk,seed,donor,view,arm,subset,practice):
    j,rows=select(donor,view,arm,subset)
    ex=list(u.make_examples(rows,subset=='dedup'))
    order=list(range(len(ex)));random.Random(seed).shuffle(order)
    display=mask(ex,seed,practice);text=[None]*len(ex)
    for use in (True,False):
        where=[i for i,x in enumerate(ex)if display[x[0]]==use]
        if not where:continue
        msgs,_=s.prompts(tk,[ex[i][1]for i in where],'cue'if use else'none')
        for i,msg in zip(where,msgs,strict=True):text[i]=msg
    batches=[[(ex[i][0],text[i],ex[i][2],1.)for i in order[v:v+8]]for v in range(0,len(ex),8)]
    xs=l.tokenize(tk,batches)
    meta=dict(collector=j,games=len(rows),order=hx([ex[i][0]for i in order]),
              labels=hx([(ex[i][0],ex[i][2],ex[i][3])for i in order]),inputs=hx(xs),
              stats=l.summarize(xs),targets=len(set((k.split('_')[0],i)for k,_,_,i in ex)))
    return xs,dict(meta,shown=sum(display.values()),mask=hx(display))
def test():
    for subset in ('common','all','dedup'):
        for donor in ('o37','phi14','qwen3'):
            for view in ('cue','none'):
                for arm in ('I','A'):
                    j,data=select(donor,view,arm,subset)
                    if donor!='qwen3':assert (j,data)==u.select(donor,view,arm,subset)
                    ex=list(u.make_examples(data,subset=='dedup'))
                    for practice in ('none','one','two','mix','six','seven','cue','episodes'):
                        mask(ex,116801,practice)
    tk=l.c.get_tokenizer('o37')
    for arm in ('I','A'):
        for practice in ('none','cue'):
            args=(tk,116801,'o37','cue',arm,'common',practice)
            x,d=dataset(*args)
            ref,e=u.dataset(*args)
            assert x==ref and e=={k:d[k]for k in e}
    print('all masks, original training schedules and donor archive checks passed')
def run(args,job,check):
    m,seed,start,donor,view,arm,subset,practice,rate=args
    assert start=='fresh'and arm in ('I','A')and subset in ('common','dedup','all')
    assert donor in ('o37','phi14','qwen3')and view in ('cue','none')and m in s.MODELS
    seed=int(seed);assert seed in (116801,116802,116803)and float(rate)==.0001
    c.configure(m)
    panel,_=u.panels()
    path=OUT/job;lock=pins(m)
    files=['environment.json','none.jsonl','cue.jsonl','bill.json']
    if check:
        prev=load(path/'complete.json')
        assert prev['args']==args and prev['job']==job and prev['pins']==lock
        assert all(sha(path/k)==v for k,v in prev['digests'].items())
        r=None;tk=l.c.get_tokenizer(m);state=prev['state']
    else:
        path.mkdir(parents=True)
        r=l.init(m,seed,path);tk=r.tok
        if m in ('ms24','phi14'):r.budget={'ms24':2560,'phi14':2304}[m]
        state={'before':u.adapter_digest(r)}
    env=load(path/'environment.json')
    assert env['model']==m and env['seed']==seed and env['base']==load(ROOT/'env'/(m+'.json'))
    xs,ds=dataset(tk,seed,donor,view,arm,subset,practice)
    if check:
        assert ds==prev['training'];bill=load(path/'bill.json')
    else:
        print('training',args,ds,flush=True)
        bill=l.train(r,xs,lr=float(rate));put(path/'bill.json',bill)
        state['after']=u.adapter_digest(r)
    l.checkbill(bill,xs)
    assert state['after']!=state['before']and bill['lr']==float(rate)
    metrics={}
    for v in ('none','cue'):
        metrics[v]=u.deploy(path,v,panel,v,r,tk)
        if not check:assert u.adapter_digest(r)==state['after']
    assert pins(m)==lock
    info=dict(job=job,args=args,training=ds,state=state,metrics=metrics,pins=lock,device=env['device'],
              digests={k:sha(path/k)for k in files})
    if check:
        assert info==prev and job!=os.environ['SLURM_JOB_ID']
        put(path/'checked.json',dict(info,receipt=sha(path/'complete.json'),verifier=os.environ['SLURM_JOB_ID']))
    else:put(path/'complete.json',info)
if __name__=='__main__':
    mode=sys.argv[1];assert mode in ('preflight','run','check')
    if mode=='preflight':test()
    elif mode=='check':run(sys.argv[3:],sys.argv[2],True)
    else:run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
