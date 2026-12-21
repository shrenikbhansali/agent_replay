"""Development-only commands through AgentBoard. Expose only text; charge action-list requests."""
import sqlite3,os,sys,io,contextlib,time,collections
import layout577 as frame
from layout577 import ROOT,Path,sha,hx,put,load,grid,json
import read536 as parser
import interact536 as core
from bind515 import bind
OUT=ROOT/'results/program/578'
DOC=ROOT/'notes/577_pre.md'
ASK='check available actions'
PREFIX='You can take the following actions: '
def pins():
    files=[Path(__file__),frame.ENROLL,ROOT/'src/bind515.py',ROOT/'src/interact536.py',ROOT/'src/induce534.py']
    return dict(split=frame.pins(),core=core.pins('grid','olmo7'),
            files={str(f.resolve().relative_to(ROOT)):sha(f)for f in files})
class Board:
    def __init__(self,key,guard,cls,verified=False):
        level,seed=key
        grid.check(guard,'baby',level,seed)
        assert 31000<=seed<31032
        self.key=key;self.hash=hx(key)
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            self.w=w=cls(game_name=level,seed=seed,need_render=False)
        self.goal=str(w.env.unwrapped.mission)
        self.wrapper=str(w.goal)
        self.view=w._get_obs();self.last=self.view
        self.done=self.terminal=self.truncated=False
        self.reward=0.;self.calls=0;self.native=0;self.valid=0;self.queries=0
        self.wrapper_done=False
        self.log=[];self.silent=0;self.aborted=0
        self.checked=verified
        self._step=w.env.step;w.env.step=self.observe
        self._verify=w.verify_action;w.verify_action=self.verify
        self.response=[]
    def observe(self,step):
        # Record native termination, even if the wrapper would otherwise proceed.
        assert not self.done
        out=self._step(step);obs,r,end,trunc,_=out
        self.reward=float(r);self.native+=1
        self.done=bool(end or trunc);self.terminal=bool(end);self.truncated=bool(trunc)
        self.response.append([int(step),self.reward,self.terminal,self.truncated])
        return out
    def verify(self,step,raw):
        changed=bool(self._verify(step,raw))
        self.response[-1].append(changed)
        return changed and not self.done
    def command(self,cmd):
        assert not self.done and self.calls<50 and isinstance(cmd,str)
        self.calls+=1;self.response=[]
        action=cmd.lower().strip()
        n=0
        if self.checked:
            n=len(self.w.action_space.get(action,[]))
        obj,r,done,info=self.w.step(cmd)
        assert isinstance(obj,str)
        ok=bool(info.get('action_is_valid',False))
        self.valid+=int(ok)
        self.wrapper_done=bool(done)
        if self.checked:
            assert len(self.response)<=n
            if self.done and len(self.response)<n:self.aborted+=1
        self.log.append(dict(x=cmd,y=obj,valid=ok,ops=self.response,done=bool(done),reward=float(r)))
        assert not done or self.done
        assert not self.reward or self.terminal
        if 'check'in action:
            assert ok and obj.startswith(PREFIX)and not self.response
            self.queries+=1
        elif self.response:
            self.view=obj
        else:
            self.silent+=1
        self.last=obj
        return obj
    def panel(self):
        # Parse only the text returned by an actual billed query.
        note=self.last
        reply=self.command(ASK)
        items=reply[len(PREFIX):].split(', ')
        assert items.count(ASK)==1 and len(items)==len(set(items))
        if self.checked:assert list(self.w.action_space)==items
        menu=[v for v in items if v!=ASK];assert menu
        obs=self.view if note==self.view or note.startswith(PREFIX)else self.view+'\n'+note
        return obs,menu
    def finish(self):
        assert self.calls==len(self.log)and self.native==sum(len(v['ops'])for v in self.log)
        assert self.done or self.calls==50
        return dict(case=self.hash,mission=hx(self.goal),rewritten=int(self.goal!=self.wrapper),win=int(self.terminal and self.reward>0),
                    reward=self.reward,terminal=self.terminal,truncated=self.truncated,wrapper_end=self.wrapper_done,
                    actions=self.calls,queries=self.queries,valid=self.valid,native=self.native,silent=self.silent,
                    digest=hx(self.log),first_reward=next((i+1 for i,x in enumerate(self.log)if x['reward']>0),None))
    def close(self):
        self.w.env.step=self._step;self.w.verify_action=self._verify
        self.w.env.close()
def authorize(b,doc):
    item=doc['entries'][b.hash]
    assert hx(b.goal)==item['goal']and hx(b.view)==item['obs']and hx(b.wrapper)==item['wrapper']
    assert not b.done and b.calls==0
def simple(goal,obs,menu,past,rule):
    allowed=grid.control(menu,obs,{(x['obs'],x['cmd'])for x in past},'F')
    if rule=='T':
        x=dict(obs=obs,menu=menu,allowed=allowed)
        j,_=bind(goal,x,[a['cmd']for a in past],[a['obs']for a in past])
        return menu[j]
    assert rule=='R'
    return min((menu[i]for i in allowed),key=lambda opt:hx([10578,goal,obs,[a['cmd']for a in past],opt]))
def fixed(key,guard,cls,doc,rule,original=None):
    b=Board(key,guard,cls,original is not None)
    ref=None
    if original is not None:
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            ref=grid.Floor(*key,guard,cls)
    try:
        authorize(b,doc);past=[]
        for i in range(25):
            obs,menu=b.panel()
            cmd=simple(b.goal,obs,menu,past,rule)
            assert cmd in menu
            if ref:
                assert not ref.done and ref.goal==b.goal and ref.obs==b.view
                assert set(ref.state()[2])==set(menu)|{ASK}
                assert cmd==original['commands'][i]
                old=ref.step(cmd)
            b.command(cmd)
            if ref:
                assert [v[0]for v in b.response]==old['actions']and [v[4]for v in b.response]==old['changed']
                assert b.done==ref.done and b.reward==ref.score
                if not b.done:assert b.view==ref.obs
            past.append(dict(cmd=cmd,obs=obs,menu=menu))
            if b.done:break
        z=dict(b.finish(),commands=[p['cmd']for p in past])
        if ref:assert original==z
        return z,b.aborted
    finally:
        b.close()
        if ref:ref.close()
def run(mode,v):
    assert mode in ('run','check')and v in ('T','R')
    parser.prepare();a=frame.checked();start=time.monotonic()
    loc=OUT/v;job=os.environ['SLURM_JOB_ID'];path=loc/'commands.json'
    held={}
    if mode=='check':
        seal=load(loc/'played.json')
        assert seal['pins']==pins()and sha(path)==seal['actions']
        held=load(path)
    else:loc.mkdir(exist_ok=False,parents=True)
    games={};aborted=0
    with grid.world()as (guard,cls):
        for i in frame.BUNDLES:
            for key in frame.stream(a,i,'all'):
                uid=hx(key);assert uid not in games
                ref=held[uid]if mode=='check'else None
                games[uid],n=fixed(key,guard,cls,a,v,ref)
                aborted+=n
            print('verified'if held else'played',i,len(games),round(time.monotonic()-start,1),flush=True)
    assert set(games)==set(a['entries'])
    if not held:
        print('sealed',put(loc/'played.json',dict(actions=put(path,games),pins=pins(),job=job,seconds=time.monotonic()-start)))
        return
    assert games==held
    by=[]
    for key in a['layout']['0']:
        for i in frame.BUNDLES:
            part=[games[hx(k)]for k in frame.stream(a,i,key)]
            stat=dict(n=len(part),win=sum(x['win']for x in part),at12=sum(x['win']and x['actions']<=24 for x in part),
                 trunc=sum(x['truncated']for x in part),miss=sum(x['terminal']!=x['wrapper_end']for x in part),
                 raw=sum(x['reward']for x in part),actions=sum(x['actions']for x in part),native=sum(x['native']for x in part))
            by.append(dict(bundle=i,group=key,**stat))
        print(key,sum(x['win']for x in by if x['group']==key),sum(x['n']for x in by if x['group']==key))
    print('done',put(loc/'verified.json',dict(job=job,source=sha(loc/'played.json'),stats=by,aborted=aborted,seconds=time.monotonic()-start)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
