"""Apply frozen 558 or 568 systems to fresh layouts with charged AgentBoard queries."""
import sqlite3,sys,os,time,collections,contextlib,types
import board578 as board
import field568 as field
from board578 import ROOT,Path,sha,hx,put,load,json,frame,grid,core,parser
from field568 import own,up,deploy,t
from own560 import panel
DOC=ROOT/'notes/579_pre.md'
OUT=ROOT/'results/program/579'
def config(m,kind,v,job,mode):
    assert kind in ('warm','demo','own')
    assert mode in ('P','D')and v in ('-','U','G','E','N')
    assert (v=='-')==(kind=='warm')
    if kind=='own':return field.config('own',m,'1','I',v,job,v,job,mode,'666')
    a=panel.config(m,'1','I',v,job,v,job,mode,'000'if v=='-'else'666')
    a.protocol=kind
    return a
def name(a):return '_'.join(['transfer579',a.m,a.protocol,a.w,a.mode])
def loc(a,job):return ROOT/'runs'/(name(a)+'_'+job)
def dest(a):return OUT/a.m/a.protocol/(a.w+a.mode)
def pins(m):
    sig=field.pins(m)
    for f in (DOC,Path(__file__),board.DOC,Path(board.__file__),Path(frame.__file__),frame.ENROLL):
        sig['files'][str(f.resolve().relative_to(ROOT))]=sha(f)
    sig['interface']=board.pins()
    return sig
class Session:
    d='grid'
    def __init__(self,guard,cls,doc,check=False):
        self.guard=guard;self.cls=cls;self.doc=doc;self.check=check;self.games=[]
    def start(self,keys):
        assert not self.games
        self.games=[board.Board(k,self.guard,self.cls,self.check)for k in keys]
        for b in self.games:board.authorize(b,self.doc)
        self.first=[b.panel()for b in self.games]
        self.log=[]
        return [(b.goal,core.state(obs,menu,0,False))for b,(obs,menu)in zip(self.games,self.first)]
    def step(self,xs,cmds):
        res={}
        for i,c in cmds.items():
            b=self.games[i]
            assert b.calls%2==1 and b.calls<=49
            b.command(c)
            actions=[q[0]for q in b.response]
            if not b.done and b.calls<50:obs,menu=b.panel()
            else:obs,menu=b.last,[]
            res[i]=core.state(obs,menu,b.reward,b.done,dict(actions=actions))
        return res
    def close(self):
        for b in self.games:b.close()
        self.games=[]
    def finish(self):
        self.log=[b.finish()for b in self.games]
        self.close()
def execute(env,keys,q,tr,call,fixed=False):
    try:
        if fixed:rows=core.batch(env,keys,'T',[],None,None,None)
        else:rows=q.execute(env,keys,tr,call)
        assert len(env.log)==len(rows)==len(keys)
        for k,r,z in zip(keys,rows,env.log):
            assert r['case']==z['case']==hx(k) and r['mission']==z['mission']
            assert bool(r['end'])==bool(z['terminal']or z['truncated'])
            assert r['score']==z['reward']and r['win']==z['win']
            assert z['actions']==2*len(r['path'])<=50
            assert sum(v['native']for v in r['path'])==z['native']
            r['public_api']=z
        return rows
    finally:env.close()
@contextlib.contextmanager
def session():
    parser.prepare()
    assert core.LIMIT['grid']==12 and core.LIMIT is panel.validation.LIMIT
    core.LIMIT['grid']=25
    try:yield
    finally:core.LIMIT['grid']=12
def test():
    with session():
        a=frame.checked();where=board.OUT/'T';stamp=load(where/'played.json')
        assert stamp['actions']==sha(where/'commands.json')and sha(where/'played.json')==load(where/'verified.json')['source']
        table=load(where/'commands.json')
        with grid.world()as (guard,cls):
            env=Session(guard,cls,a,True)
            for u in frame.BUNDLES:
                keys=frame.stream(a,u,'all')
                out=execute(env,keys,None,None,None,True)
                for r in out:
                    actual=dict(r['public_api'],commands=[x['cmd']for x in r['path']])
                    assert table[r['case']]==actual
                print('checked',u,len(out),flush=True)
        print('done',put(OUT/'alignment.json',dict(job=os.environ['SLURM_JOB_ID'],interface=sha(Path(__file__)),
                         doc=sha(DOC),fixed=sha(where/'verified.json'),layout=sha(frame.ENROLL))))
def installed(a,verify):
    sig=load(OUT/'alignment.json')
    assert sig['interface']==sha(Path(__file__))and sig['doc']==sha(DOC)and sig['layout']==sha(frame.ENROLL)
    if a.protocol=='own':
        own.prepare()
        return field.preset(a,6,6,6,'grid',None,verify)
    return deploy.preset(a,*map(int,a.points),'grid',None,verify)
def stats(k,r,q,u):
    z=r['public_api'];events=r['path']
    b=panel.validation.measure('grid',k,r,'H',(set(),set()))
    extra=dict(bundle=u,level=k[0],seed=k[1],case_actions=sum(int(x['access']['fired'])for x in events),
               lookups=sum(int(bool(x['access']['neighbors']))for x in events),at12=int(r['win']and len(events)<=12),
               actions=z['actions'],queries=z['queries'],valid=z['valid'],truncated=int(z['truncated']),
               rule_slots=len(q.rules),rewritten=z['rewritten'],wrapper_end=int(z['wrapper_end']))
    for f in ('new','unseen_success','room','family','mode'):b.pop(f)
    return dict(**extra,**b)
def ref(a,job):
    path=loc(a,job)
    report=load(path/'complete.json')
    assert job==report['job']and vars(a)==load(path/'args.json')
    assert report['pins']==pins(a.m)and report['code']==sha(path/'source.tar.gz')
    assert report['games']==sha(path/'games.jsonl')
    env=load(path/'environment.json')
    assert env['model']==load(ROOT/'env'/(a.m+'.json'))and env['rank']==8 and env['target']=='full'and env['seed']==a.seed
    return report
def run(mode,*args):
    if mode=='test':return test()
    assert mode in ('play','grade')
    verify=mode=='grade'
    if verify:job,*args=args
    else:job=os.environ['SLURM_JOB_ID']
    a=config(*args)
    tic=time.monotonic();rows=[];meters=[]
    with session():
        doc=frame.checked();sig=pins(a.m)
        wp,q,cert=installed(a,verify)
        path=loc(a,job);file=path/'games.jsonl'
        if verify:
            proof=ref(a,job)
            assert cert==proof['state']
            tr=panel.FixedSize(t.tokenizer(a.m))
        else:
            import torch
            from schoollm import loadweights
            path.mkdir(parents=True,exist_ok=False)
            code=panel.snapshot(path,sig);put(path/'args.json',vars(a))
            torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
            r=t.actor(a.m,path,a.seed,.00005);loadweights(r,wp);r.net.eval()
            tr=r.tok;call=core.modelcall(r)
        with file.open('r'if verify else'x')as f,grid.world()as (guard,cls):
            env=Session(guard,cls,doc,verify)
            for u in frame.BUNDLES:
                keys=frame.stream(doc,u,'all')
                if verify:
                    old=[json.loads(next(f))for k in keys]
                    call=panel.validation.recorded(tr,old)
                out=execute(env,keys,q,tr,call)
                if verify:
                    assert hx(old)==hx(out)
                    rows.extend(stats(k,x,q,u)for k,x in zip(keys,out))
                else:
                    for x in out:print(json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':')),file=f)
                    f.flush()
                meters.append(panel.charge(out))
                print('verified'if verify else'played',u,len(out),round(time.monotonic()-tic,1),flush=True)
            if verify:assert not f.read().strip()
        assert pins(a.m)==sig and sha(wp)==cert['file']
        if verify:
            tr.check()
            assert meters==proof['meters']and len(rows)==896
            leaf=dest(a);leaf.mkdir(exist_ok=False,parents=True)
            print('locked',put(leaf/'graded.json',dict(job=job,verify=os.environ['SLURM_JOB_ID'],config=vars(a),
                      proof=sha(path/'complete.json'),file=put(leaf/'stats.json',rows),seconds=time.monotonic()-tic)))
        else:
            print('sealed',put(path/'complete.json',dict(job=job,pins=sig,code=code,games=sha(file),state=cert,
                       meters=meters,seconds=time.monotonic()-tic)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
