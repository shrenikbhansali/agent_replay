"""Substitute exploration policies in a fixed, trained ALFWorld agent."""
import sqlite3,os,sys,json,contextlib,gzip
from pathlib import Path
import pairs1173 as p
import successor1168 as u
from successor1168 import s,h,st,l,hx,sha,put,ROOT,load
OUT=ROOT/'results/program/1182'
PLAN=ROOT/'notes/1182_pre.md'
PARENTS=dict(st.PARENTS,qwen3=dict(memory='7924667',visible='7924669',mix='7924673'))
VARIANTS=('none','empty','repeat','clock','count','unvisited','global','memory')
def choose(mode,intro,hist):
    if mode in ('empty','none'):return None,None
    ev=p.public(intro,hist)
    goal=ev['goal'];item=ev['item'];places=h.extract(intro)['places']
    if not item or not places:return item,None
    tie=lambda x:hx(['519',goal,item,x])
    if mode in ('repeat','clock','count'):
        moves=sum(c.startswith('go to ')and 'You arrive at 'in obs for c,obs in hist)
        i={'repeat':0,'clock':len(hist),'count':moves}[mode]
        return item,sorted(places,key=tie)[i%len(places)]
    if mode=='global':
        _,freq=s.table()
        return item,min(ev['options'],key=lambda x:(-freq[h.noun(x)],tie(x)),default=None)
    assert mode in ('memory','unvisited')
    return item,p.choice('hash'if mode=='unvisited'else'memory',ev)
@contextlib.contextmanager
def replace(mode):
    old=s.cue
    if mode!='none':s.cue=lambda intro,hist:p.render(*choose(mode,intro,hist))
    try:yield
    finally:s.cue=old
def reference(m,arm):
    j=PARENTS[m][arm];path=s.OUT/j
    c=load(path/'checked.json');rec=load(path/'complete.json')
    assert c['receipt']==sha(path/'complete.json')
    assert {k:v for k,v in c.items()if k not in ('receipt','verifier')}==rec
    assert rec['args']==[m,'115401',arm,'none','120']
    assert all(sha(path/f)==v for f,v in rec['digests'].items())
    meta=load(path/'environment.json')
    assert meta['model']==m and meta['base']==load(ROOT/'env'/(m+'.json'))
    return dict(job=j,check=sha(path/'checked.json'),adapter=rec['digests']['adapter.safetensors'],
                device=meta['device'],labels=rec['training']['labels'])
def pins(m,arm):
    paths=[Path(__file__),PLAN,Path(p.__file__),Path(u.__file__),Path(st.__file__),
           Path(st.g.__file__),s.OUT/PARENTS[m][arm]/'checked.json']
    return dict(s.pins(m,'memory'),**{str(f.relative_to(ROOT)):sha(f)for f in paths})
def play(env,keys,tk,mode,r,expected):
    states=env.reset(keys);intro={k:v[0]for k,v in states.items()}
    hist={k:[]for k in states};steps={k:[]for k in states}
    for turn in range(50):
        active=[i for i,y in states.items()if not y[-1]]
        if not active:break
        items=[(intro[i],hist[i],states[i][1])for i in active]
        recs=[choose(mode,x,histories)[1]for x,histories,_ in items]
        with replace(mode):
            msgs,xs=s.prompts(tk,items,'none'if mode=='none'else'cue')
        ys=([expected[i]['steps'][turn]['ids']for i in active]if r is None else l.generate(r,xs,cap=s.CAP))
        acts={i:s.action(tk,z)for i,z in zip(active,ys,strict=True)}
        nxt=env.step(acts)
        for i,x,z,place in zip(active,xs,ys,recs,strict=True):
            c=acts[i];menu=states[i][1]
            go='go to '+place if place else None
            new=bool(place and not any(a==go and 'You arrive at 'in b for a,b in hist[i]))
            arrived=c.startswith('go to ')and 'You arrive at 'in nxt[i][0]
            steps[i].append(dict(prompt=hx(x),tokens=len(x),before=hx(states[i]),ids=z,cmd=c,legal=c in menu,
                after=hx(nxt[i]),offered=bool(place),actionable=go in menu,agrees=c==go,new=new,arrived=arrived))
            hist[i].append((c,nxt[i][0]));states[i]=nxt[i]
    return [dict(key=hx(k),family=h.parts(k)[0],room=h.parts(k)[1],win=bool(states[i][-1]),steps=steps[i])for i,k in enumerate(keys)]
def metrics(rr):
    return dict(s.metrics(rr),**{k:sum(z[k]for v in rr for z in v['steps'])
               for k in ('offered','actionable','new','arrived')},
               follows=sum(z['actionable']and z['agrees']for v in rr for z in v['steps']))
def deploy(path,keys,mode,r,tk):
    check=r is None;rows=[]
    with h.pool(3,keys)as env,gzip.open(path,'rt'if check else'xt')as f:
        for j in range(0,len(keys),40):
            part=keys[j:j+40]
            prev=[json.loads(next(f))for _ in part]if check else None
            rr=play(env,part,tk,mode,r,prev)
            if check:assert rr==prev
            else:
                for row in rr:print(json.dumps(row,separators=(',',':')),file=f)
                f.flush()
            rows+=rr
            print('verified'if check else 'live',mode,len(rows),s.metrics(rows)['wins'],flush=True)
        if check:assert next(f,None)is None
    assert [z['key']for z in rows]==list(map(hx,keys))
    return metrics(rows)
def preflight():
    seen=0
    for row in p.examples('memory'):
        intro,hist,menu=row['inputs']
        for mode in VARIANTS:
            item,x=choose(mode,intro,hist)
            if mode in ('memory','unvisited'):
                assert x==row['dest']['memory'if mode=='memory'else 'hash']
                assert x is None or x in p.public(intro,hist)['options']
            if mode in ('repeat','clock','count'):assert x in h.extract(intro)['places']
            if mode=='memory':assert p.render(item,x)==row['line']
            if x:assert x in h.extract(intro)['places']
        seen+=1
    assert seen==1776
    for m in PARENTS:
        assert len({reference(m,a)['labels']for a in ('memory','visible','mix')})==1
    print('checked',len(PARENTS)*3,'frozen adapters,',seen,'states,',len(VARIANTS),'variants',flush=True)
def run(args,job,check):
    m,arm,section=args;assert arm in ('memory','visible','mix')
    modes={'all':VARIANTS,'first':VARIANTS[:4],'second':VARIANTS[4:]}[section]
    if m=='qwen3':
        import qwen_panel
        qwen_panel.configure('fit')
    lock=pins(m,arm);base=reference(m,arm);path=OUT/job
    keys=h.panels()['probe'];assert len(keys)==120
    if check:
        prev=load(path/'complete.json')
        assert prev['job']==job and prev['args']==args and prev['pins']==lock and prev['source']==base
        assert all(sha(path/f)==v for f,v in prev['digests'].items())
        tk=l.c.get_tokenizer(m);r=None;state=prev['adapter']
    else:
        path.mkdir(parents=True)
        l.MODELS=tuple(set(l.MODELS+s.MODELS));r=l.init(m,115401,path);tk=r.tok
        st.g.load_weights(r,base['job']);state=u.adapter_digest(r)
    env=load(path/'environment.json');assert env['model']==m and env['device']==base['device']
    files=['environment.json'];values={}
    for mode in modes:
        files.append(mode+'.jsonl.gz')
        values[mode]=deploy(path/files[-1],keys,mode,r,tk)
        if not check:assert state==u.adapter_digest(r)
    assert lock==pins(m,arm)
    rec=dict(job=job,args=args,pins=lock,source=base,adapter=state,metrics=values,device=env['device'],
             digests={name:sha(path/name)for name in files})
    if check:
        assert prev==rec and os.environ['SLURM_JOB_ID']!=job
        put(path/'checked.json',dict(rec,verifier=os.environ['SLURM_JOB_ID'],receipt=sha(path/'complete.json')))
    else:put(path/'complete.json',rec)
if __name__=='__main__':
    mode=sys.argv[1];assert mode in ('preflight','check','run')
    if mode=='preflight':preflight()
    elif mode=='check':run(sys.argv[3:],sys.argv[2],True)
    else:run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
