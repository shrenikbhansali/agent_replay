"""Single unassisted pass through training-source ScienceWorld games on the verified build."""
from generate526 import *
from sessions528 import sessions,approved,REC,pins,load,digest,subset,collections
from open526 import command
BASE=ROOT/'results/program/529';PLAN=ROOT/'notes/529_pre.md'
def files():
    return [Path(__file__),ROOT/'src/open526.py',ROOT/'src/sessions528.py',PLAN,*basefiles()]
def sources():
    return dict(pins(),**{str(k.relative_to(ROOT)):sha(k)for k in [REC,*files()]})
def name(m):return 'free529_'+m
def cap(txt,n):
    return txt if len(txt)<=n else txt[:n*2//3]+' ... '+txt[-n//3:]
def prompt(q,y,hist):
    assert set(y)=={'obs','view','inv'}
    intro=('Complete a fictional ScienceWorld text game with at most 50 commands. Select one next action. '
           'Explore the rooms, locate the requested objects, and follow the goal in order. Use exact object names. '
           'If the object is present, focus on it when instructed. If asked to choose an option type its number. '
           'Change tactics if a command fails. The hallway connects the indoor rooms. '
           'Some example command forms are: look around, inventory, go to hallway, go to kitchen, '
           'examine drawer, open door to hallway, take spoon, focus on spoon, move spoon to red box, '
           'activate sink, deactivate sink, use thermometer on water, mix cup, wait.')
    old=' | '.join(x[0]for x in hist[:-5])[-680:]
    recent='\n'.join('> '+a+'\n'+cap(z.strip(),220)for a,z in hist[-5:])[-1220:]
    msg=intro+'\nTask: '+q+'\nAction number '+str(len(hist)+1)+' of 50.'
    if old:msg+='\nEarlier actions: '+old
    if recent:msg+='\nRecent turns:\n'+recent
    if y['obs'].strip()!=y['view'].strip():msg+='\nCurrent response: '+cap(y['obs'],570)
    msg+='\nRoom: '+cap(y['view'].strip(),1900)+'\n'+cap(y['inv'].strip(),330)
    msg+='\nTask: '+q+'\nRespond with a single action on one line and no explanation.'
    return msg,dict(obs=int(len(y['obs'])>570 and y['obs'].strip()!=y['view'].strip()),view=int(len(y['view'].strip())>1900),
               inv=int(len(y['inv'].strip())>330),history=int(len(hist)>5 or any(len(z)>220 for a,z in hist[-5:])))
def action(s):
    cmd=command(s)
    if cmd.startswith(('reset','teleport','debug','quit','restart','exit','load ','save ','get gold','gold ')):return 'invalid 529'
    return cmd
def link(y):
    return dict(digest=digest(y),public=hx(subset(y)),score=y['score'],reward=y['reward'],end=y['end'],moves=y['moves'],legal=len(y['menu']))
def batch(w,tr,pairs,actorfn):
    start=w.reset(pairs)
    g={i:q for i,(q,_)in start.items()};state={i:y for i,(_,y)in start.items()}
    rows={i:dict(case=hx(pairs[i]),goal=hx(g[i]),first=link(y),events=[])for i,y in state.items()}
    hist={i:[]for i in state}
    for t in range(50):
        need={i:prompt(g[i],subset(y),hist[i])for i,y in state.items()if not y['end']}
        if not need:break
        recs=actorfn({i:q for i,(q,_)in need.items()},t)
        assert set(recs)==set(need)
        cmds={i:action(decoded(tr,recs[i]))for i in need}
        changed=w.step(cmds)
        for i,y in changed.items():
            before=state[i]
            ev=dict(at=t,clip=need[i][1],cmd=cmds[i],rec=recs[i],canonical=int(cmds[i]in before['menu']),
                    same=int(subset(y)==subset(before)),**link(y))
            rows[i]['events'].append(ev)
            hist[i].append((cmds[i],y['obs']));state[i]=y
    return list(rows.values())
def run(m):
    import torch
    from lmcore import make_run
    torch.set_num_threads(1);torch.backends.cuda.enable_cudnn_sdp(False)
    assert m in ('olmo7','zd')
    t=time.monotonic();a=NS(m=m,k=10529,tag='bank')
    keys=approved()['bank'];assert len(keys)==87
    d=make_run(name(m),a,files());r=actor(m,d,a.k)
    runpath=d/'games.jsonl'
    with sessions(keys)as w,runpath.open('x')as f:
        print('ready',round(time.monotonic()-t,2),flush=True)
        for off in range(0,len(keys),16):
            block=keys[off:off+16]
            rows=batch(w,r.tok,block,lambda q,s:greedy(r,q,cap=24))
            for v in rows:print(json.dumps(v,separators=(',',':'),allow_nan=False),file=f)
            f.flush();print('played',off,w.n,w.commands,round(time.monotonic()-t,2),flush=True)
    assert w.n==len(keys)
    print('done',put(d/'complete.json',dict(model=m,job=os.environ['SLURM_JOB_ID'],pins=sources(),source=sha(runpath),
        cases=hx(keys),commands=w.commands,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()/2**20)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])

