"""Test causal responsiveness of policies with fixed histories and counterfactual recommendations."""
import sys,os,sqlite3
from pathlib import Path
import probe1206 as e
import harvest1203 as h
import same1198 as w
import action1199 as edit
from probe1206 import OUT,PLAN,ROOT,a,b,l,hx,sha,load,freeze,VIEWS
from bxproof import confirm,tasks
from successor1168 import adapter_digest
FROZEN=('base','expertI','expertA','expertM')
ORIGINAL={'match':('same1198',w),'swap':('action1199',edit)}
def ref(args):
    env,m,recipe,tag,source=args
    assert env in e.ENVS and m in ('o37','qwen3','phi14')
    if recipe in FROZEN:
        assert tag==source=='na'
        return {'alf':115401,'shop':117101}[env],None
    worker,study=ORIGINAL[recipe]
    t,=[t for t in tasks([tag],worker)if t['job']==source]
    x,proof=confirm(study.OUT,t)
    assert t['gpu']=='h100'and t['args']==x['args']
    assert t['args'][:2]==[env,m]
    spec=study.verify_args(t['args'])
    assert spec[:2]==(env,m)and spec[2]==proof['seed'] and x['budget']==h.budget(env,m)
    return spec[2],x
def pins(args,source):
    env,m,recipe,tag,job=args
    refs=[Path(__file__),Path(h.__file__),Path(edit.__file__),e.PANEL,e.PROOF]
    lock=h.pins(env,m)
    if source is not None:
        study=ORIGINAL[recipe][1]
        assert source['pins']==study.pins(env,m,source['args'][3])
        refs+=[study.OUT/job/'checked.json',ROOT/'jobs'/(tag+'.json')]
    return {**e.sources(),**lock,**{str(q.relative_to(ROOT)):sha(q)for q in refs}}
def dataset(tk,args,seed,reference):
    env,m,recipe,tag,job=args
    if recipe=='base':return [],None
    if recipe in ('expertI','expertA'):return h.expert(tk,env,seed,recipe[-1])
    if recipe=='expertM':
        if env=='alf':return a.c.dataset(tk,seed,'memory','memory','mix')
        return b.b.dataset(tk,'half',seed)
    xs,ds=ORIGINAL[recipe][1].fit_data(tk,reference['args'])
    assert ds==reference['training']
    return xs,ds
def prompts(env,tk,rows,view):
    messages,commands=e.prepare(env,rows,view)
    sequences=l.inputs(tk,messages)
    assert len(sequences)==len(commands)==len(rows)
    cap=a.s.CAP if env=='alf'else b.b.OUTPUT
    assert max(map(len,sequences))<=(4000 if env=='alf'else 3970)
    return sequences,commands,cap
def preflight(env,m):
    w.configure(env,m);tk=l.c.get_tokenizer(m)
    data=e.payload(env)
    for view in VIEWS:
        seqs,options,cap=prompts(env,tk,data,view)
        print(env,m,view,len(seqs),max(map(len,seqs)),hx(options),flush=True)
def evaluate(node,env,tk,r,state):
    rows=e.payload(env);stats={};files=[];first=None
    for view in VIEWS:
        seqs,targets,cap=prompts(env,tk,rows,view)
        if first is None:first=targets
        assert first==targets
        dest=node/(view+'.json')
        if r is None:
            prior=load(dest);generations=prior['tokens']
        else:
            generations=l.generate(r,seqs,cap=cap)
            assert state==adapter_digest(r)
        data=[];responses=[]
        for z,y,options in zip(rows,generations,targets,strict=True):
            menu=z['context']['menu']
            if env=='alf':
                cmd=a.s.action(tk,y)
                legal=cmd in menu
            else:
                cmd,legal=b.b.parse(tk,y,menu)
                cmd=cmd.lower()
            responses.append(hx(cmd))
            data.append([int(legal),*[int(cmd==v)for v in options]])
            assert sum(data[-1][1:])<=int(legal)
        obj=dict(tokens=generations,prompts=hx(seqs),responses=responses,counts=data,keys=hx([z['key']for z in rows]))
        if r is None:assert prior==obj
        else:freeze(dest,obj)
        stats[view]=dict(n=len(rows),sum=list(map(sum,zip(*data))),options=hx(targets),
                         inp=sum(map(len,seqs)),out=sum(map(len,generations)),prompts=hx(seqs))
        print(view,stats[view]['sum'],flush=True)
        files.append(dest.name)
    return stats,files
def run(args,job,check):
    env,m,recipe,tag,source=args
    if not check:w.r97.setup('strict')
    seed,prior=ref(args)
    w.configure(env,m)
    lock=pins(args,prior)
    node=OUT/job
    r,tk,state=w.init(node,m,seed,h.budget(env,m),check)
    envrec=load(node/'environment.json')
    assert envrec['model']==m and envrec['seed']==seed and envrec['base']==load(ROOT/'env'/(m+'.json'))
    xs,ds=dataset(tk,args,seed,prior)
    if check:
        prev=load(node/'complete.json')
        assert prev['training']==ds and prev['args']==args and prev['pins']==lock
    files=['environment.json']
    if xs:
        files.append('bill.json')
        w.learn(r,node,xs,state)
    else:
        assert recipe=='base'
        if not check:state['after']=adapter_digest(r)
        assert state['before']==state['after']
    if prior is not None:
        assert state==prior['state']and envrec['device']==prior['device']
    print('matching weights',args,state,flush=True)
    metrics,traces=evaluate(node,env,tk,r,state['after'])
    assert lock==pins(args,prior)
    info=dict(job=job,args=args,pins=lock,state=state,device=envrec['device'],training=ds,metrics=metrics,
              budget=h.budget(env,m),digests={v:sha(node/v)for v in files+traces})
    if check:
        assert prev==info and job!=os.environ['SLURM_JOB_ID']
        freeze(node/'checked.json',dict(info,receipt=sha(node/'complete.json'),verifier=os.environ['SLURM_JOB_ID']))
    else:freeze(node/'complete.json',info)
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='test':preflight(*sys.argv[2:])
    elif sys.argv[1]=='run':run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
    elif sys.argv[1]=='check':run(sys.argv[3:],sys.argv[2],True)
    else:raise ValueError(sys.argv[1])
