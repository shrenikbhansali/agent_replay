"""Execute selected WebShop purchases with the original isolated search and reward engine."""
import sqlite3,os,json,sys,collections,time
import numpy as np
import purchase1159 as p
from purchase1159 import OUT,sh,hx,sha,ROOT,Path,put,read
w=sh.w
def selections(jobs):
    designs={};picks={};source={};training=None;model=None
    for job in jobs:
        f=OUT/job/'checked.json';d=read(f);m,seed,arm=d['args']
        assert d['job']==job and d['pins']==p.pins(m) and d['files']['scores.json']==sha(f.parent/'scores.json')
        assert training in (None,d['training'])and model in (None,(m,seed))
        training=d['training'];model=(m,seed)
        assert arm not in designs
        designs[arm]=job;source[job]=sha(f)
        for variant in ('base','student'):
            pick=np.array(d['picks'][variant])
            assert pick.shape==(384,3)and pick.min()>=0 and pick.max()<10
            name='base' if variant=='base'else arm
            if name in picks:assert np.array_equal(pick,picks[name]),'base picks disagree'
            picks[name]=pick
    return model,designs,source,picks
def execute(env,tasks):
    # tasks are (probe row, preview flag, chosen listing). Within each batch, session ids must be distinct.
    assert len(set(x['id']for x,k,c in tasks))==len(tasks)
    views=env.start([x['id']for x,k,c in tasks])
    logs=[[]for _ in tasks]
    for i,(x,k,c)in enumerate(tasks):assert hx(views[i])==x['states'][0]
    def step(acts):
        for i,y in env.step(acts).items():
            logs[i].append([acts[i],hx(y),y[2],y[3]]);views[i]=y
    for j in range(7):
        acts={i:x['cmds'][j]for i,(x,k,c)in enumerate(tasks)if j==0 or k}
        if not acts:break
        step(acts)
        assert all(hx(views[i])==tasks[i][0]['states'][j+1]for i in acts)
    for i,(x,k,c)in enumerate(tasks):assert w.products(*views[i][:2])==x['items']
    step({i:w.click(x['items'][c]['key'])for i,(x,k,c)in enumerate(tasks)})
    suffix={}
    for i,(x,k,c)in enumerate(tasks):
        assert 'buy now'in views[i][1]['clickables']
        groups,_=w.option_sets(*views[i][:2])
        cmds=[]
        for group in groups:
            if len(logs[i])+len(cmds)+1>=w.CAP:break
            opts=group['values']
            j=w.deterministic(w.event(x['goal'],'option',opts),'L')['which']
            cmds.append(w.click(opts[j]))
        suffix[i]=cmds+['click[buy now]']
    for j in range(max(map(len,suffix.values()))):
        step({i:cmds[j]for i,cmds in suffix.items()if j<len(cmds)})
    for i,(x,k,c)in enumerate(tasks):
        assert views[i][-1]and len(logs[i])<=15
        reference=x['cmds']if k else x['lex_cmds']
        if logs[i][7 if k else 1][0]==reference[7 if k else 1]:
            assert [a[0]for a in logs[i]]==reference
            assert views[i][2]==x['reward'if k else'lexical']
    return logs
def main(jobs,start,end):
    model,designs,source,picks=selections(jobs)
    probe=p.records('probe')
    todo=collections.defaultdict(list)
    for i in range(start,end):
        for flag in (False,True):
            for choice in sorted({int(pred[i,j])for pred in picks.values()for j in range(3)if flag==(j>0)}):
                todo[i].append((i,flag,choice))
    requested=sum(map(len,todo.values()))
    job=os.environ['SLURM_JOB_ID'];out=OUT/'purchases'/job;out.mkdir(parents=True)
    t0=time.monotonic();n=0
    with w.shop()as env,(out/'orders.jsonl').open('x')as f:
        while any(todo.values()):
            active=[i for i in sorted(todo)if todo[i]][:64]
            work=[todo[i].pop(0)for i in active]
            results=execute(env,[(probe[i],k,c)for i,k,c in work])
            for key,r in zip(work,results,strict=True):print(json.dumps([key,r],separators=(',',':')),file=f)
            f.flush();n+=len(work);print('orders',n,round(time.monotonic()-t0,1))
    assert env.summary['settled']==n==env.summary['n']==requested
    put(out/'complete.json',dict(job=job,range=[start,end],model=model,designs=designs,files=source,
        code=sha(Path(__file__)),n=n,server=env.summary,orders=sha(out/'orders.jsonl')))
def analyze(shards):
    data={};files={};source=None
    for j in shards:
        d=OUT/'purchases'/j;info=read(d/'complete.json')
        assert info['job']==j and info['code']==sha(Path(__file__)) and sha(d/'orders.jsonl')==info['orders']
        assert source in (None,info['files'])
        source=info['files'];files[j]=sha(d/'complete.json')
        for line in (d/'orders.jsonl').read_text().splitlines():
            (i,k,c),r=json.loads(line)
            assert (i,k,c) not in data and r[-1][3]and r[-1][0]=='click[buy now]'and len(r)<=15
            data[i,k,c]=[r[-1][2],float(r[-1][2]==1),len(r)]
    model,designs,orig,picks=selections(list(source))
    assert orig==source
    probe=p.records('probe')
    file=w.base.PUBLIC.parent/'train_goals.json'
    assert w.load(w.base.SPLIT)['sources'][str(file.relative_to(ROOT))]==sha(file)
    meta=w.load(file)
    labels=[w.norm(meta[x['id']]['query'])for x in probe]
    groups=sorted(set(labels));assert len(groups)==154
    mult=np.random.default_rng(1159).multinomial(len(groups),[1/len(groups)]*len(groups),size=10000)
    weights=mult[:,[groups.index(k)for k in labels]].astype(float)
    weights/=weights.sum(axis=1,keepdims=True)
    estimates={};arr={}
    for a,m in picks.items():
        for j,v in enumerate(p.VIEWS):
            rows=np.array([data[i,j>0,int(c)]for i,c in enumerate(m[:,j])])
            key=a+'_'+v;arr[key]=rows
            estimates[key]=dict(wins=int(sum(rows[:,1])),reward=float(rows[:,0].mean()),cost=float(rows[:,2].mean()))
    effects={}
    for v in p.VIEWS:
        for a,b in (('inspect','direct'),('inspect','members'),('members','direct'),('inspect','base'),('direct','base')):
            if a not in picks or b not in picks:continue
            diff=arr[a+'_'+v]-arr[b+'_'+v]
            vals=weights@diff
            effects[a+'-'+b+'_'+v]=dict(mean=diff.mean(0).tolist(),lo=np.quantile(vals,.025,axis=0).tolist(),hi=np.quantile(vals,.975,axis=0).tolist())
    report=dict(shards=files,source=source,code=sha(Path(__file__)),model=model,n=len(probe),groups=len(groups),orders=len(data),
        estimates=estimates,effects=effects,fields=['reward','full','cost'])
    print(json.dumps(estimates))
    put(OUT/('report_'+model[0]+'_'+shards[0]+'.json'),report)
if __name__=='__main__':
    if sys.argv[1]=='report':analyze(sys.argv[2:])
    else:main(sys.argv[3:],int(sys.argv[1]),int(sys.argv[2]))
