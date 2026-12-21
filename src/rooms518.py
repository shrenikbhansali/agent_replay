"""Isolated ALFWorld training clients with identical legal-menu and free-text transitions."""
from menu516 import (ROOT,Path,os,sys,sha,hx,json,put,contextlib,collections,time,zipfile,engine,Game,exercise,data,
     restore,memo,ready,fixed,RECORD,MAN,GAME,parts,frame,resource)
from rooms509 import PACK
from alphabet517 import KEYS
import math,random,hashlib,tempfile,multiprocessing as mp,subprocess,traceback,types,statistics
BASE=ROOT/'results/program/518'
FILE=BASE/'split.json';PROOF=BASE/'tested.json';PLAN=ROOT/'notes/518_pre.md'
def table():return json.loads(KEYS.read_text())['names']
def pins():
    return dict(fixed(),**{str(p.relative_to(ROOT)):sha(p)for p in [Path(__file__),RECORD,PLAN,KEYS]})
def old(x):return int(hashlib.sha256(x.encode()).hexdigest()[:8],16)
def hold(k):
    f,r=parts(k);obj=k.split('/')[2].split('-')[1].lower()
    return old('s228.'+str(r))%4==0,old('g228.'+obj)%3==0
def arrange():
    source=json.loads(MAN.read_text())
    exclude={x['path']for x in json.loads(RECORD.read_text())['items']}
    assert len(exclude)==72 and set(source['fixtures'])<=exclude
    keys=sorted(set(source['games'])-exclude,key=lambda k:hx([10518,k]))
    groups=collections.defaultdict(list);families=collections.defaultdict(list)
    for k in keys:
        if hold(k)[0]:groups['legacy'].append(k)
        elif int(hx([10518,'r',parts(k)[1]])[:8],16)%5==0:groups['transfer'].append(k)
        else:families[parts(k)[0]].append(k)
    assert len(families)==6
    for i,v in enumerate(['bank','probe']):
        for j in range(20):
            for t in sorted(families):groups[v].append(families[t][20*i+j])
    pilot=set(groups['bank']+groups['probe'])
    groups['development']=[k for k in keys if not hold(k)[0]and k not in pilot and k not in set(groups['transfer'])]
    assert len(keys)==len(sum(groups.values(),[]))==len(set(sum(groups.values(),[])))==3481
    rooms=lambda q:{parts(k)[1]for k in groups[q]}
    assert not (rooms('legacy')|rooms('transfer')) & (rooms('bank')|rooms('probe')|rooms('development'))
    assert not rooms('legacy')&rooms('transfer')
    matrix={}
    for name,ks in groups.items():
        matrix[name]=dict(n=len(ks),rooms=len(rooms(name)),families=dict(collections.Counter(parts(k)[0]for k in ks)),
               uncommon=sum(hold(k)[1]for k in ks),types=len(set(k.split('/')[2].split('-')[1]for k in ks)),
               bankrooms=len(rooms(name)&rooms('bank')))
        print(name,matrix[name],flush=True)
    return dict(pins=pins(),summary=matrix,groups=dict(groups),excluded=sorted(exclude))
def panels():
    report=json.loads(FILE.read_text());tested=json.loads(PROOF.read_text())
    assert report['pins']==pins() and tested['split']==sha(FILE)and tested['ok']==48
    return report['groups']
def child(lib,worker,pipe,cache):
    try:
        assert os.environ['PYTHONHASHSEED']=='0'
        sys.path.insert(0,lib);os.environ['ALFWORLD_DATA']=lib+'/data'
        random.seed(518)
        games={};engines={}
        with restore(cache),memo()as stats,zipfile.ZipFile(GAME)as z:
            while True:
                op,entries=pipe.recv()
                out={}
                if op=='end':
                    pipe.send((True,dict(rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,menu=dict(stats))))
                    return
                if op=='reset':games.clear()
                for i,v in entries:
                    if op=='reset':
                        if i not in engines:engines[i]=engine()
                        g=Game(engines[i],data(z,v));games[i]=g
                    else:
                        assert op=='step'and type(v)==str
                        g=games[i];g.step(v)
                    obs,commands=g.state
                    out[i]=(obs,commands,g.done)
                pipe.send((True,out))
    except BaseException:
        try:pipe.send((False,traceback.format_exc()))
        finally:raise
    finally:pipe.close()
class Cluster:
    def __init__(self,n,folder,cache,allow):
        assert 0<n<=int(os.environ['SLURM_CPUS_PER_TASK'])
        self.n=n;self.procs=[];self.socks=[];self.allowed=set(allow);self.stats=[]
        ctx=mp.get_context('spawn');os.environ['PYTHONHASHSEED']='0'
        for j in range(n):
            a,b=ctx.Pipe()
            p=ctx.Process(target=child,args=(folder,j,b,cache))
            p.start();b.close();self.socks.append(a);self.procs.append(p)
    def tell(self,op,requests):
        if op=='reset':assert set(requests.values())<=self.allowed
        parts=[[]for _ in self.procs]
        for i,v in requests.items():parts[i%self.n].append((i,v))
        sent=[]
        for s,block in zip(self.socks,parts):
            if block or op=='end':s.send((op,block));sent.append(s)
        results={}
        for s in sent:
            if not s.poll(180):raise TimeoutError(op)
            ok,y=s.recv()
            if not ok:raise RuntimeError(y)
            if op=='end':self.stats.append(y)
            else:results.update(y)
        assert set(results)==set(requests)
        return {i:results[i]for i in requests}
    def reset(self,keys):return self.tell('reset',dict(enumerate(keys)))
    def step(self,actions):return self.tell('step',actions)
    def close(self):
        try:
            if all(p.is_alive()for p in self.procs):self.tell('end',{})
        finally:
            for s in self.socks:s.close()
            for p in self.procs:
                p.join(timeout=8)
                if p.is_alive():p.terminate();p.join(timeout=3)
        assert all(p.exitcode==0 for p in self.procs)
@contextlib.contextmanager
def pool(n,allow,test=False):
    if not test:
        approved=panels()
        assert set(allow)<=set(approved['bank']+approved['probe']+approved['development'])
    cache,fixtures=ready()
    assert (set(allow)<=fixtures if test else not set(allow)&fixtures)
    with tempfile.TemporaryDirectory()as loc:
        subprocess.run(['tar','xf',str(PACK),'-C',loc],check=True)
        c=Cluster(n,loc,cache,allow)
        try:yield c
        finally:c.close()
def test():
    start=time.monotonic()
    plan=arrange();x=frame();keys=x['fixtures'];expected=x['validation']
    marks=[];menu=[];proof=[]
    with pool(3,keys,True)as c:
        for j in range(0,len(keys),24):
            tic=time.monotonic();st=c.reset(keys[j:j+24]);t1=time.monotonic()
            local={i:types.SimpleNamespace(done=False,state=(y[0],y[1]),mission=y[0].split('Your task is to: ')[1].strip())for i,y in st.items()}
            trace={i:[g.state]for i,g in local.items()}
            for x in range(12):
                actions={}
                for i,g in local.items():
                    if g.done:continue
                    g.step=lambda a:None;actions[i]=exercise(g,x)[0]
                fresh=c.step(actions)
                for i,(obs,choices,end)in fresh.items():
                    g=local[i];g.state=(obs,choices);g.done=end;menu.append(len(choices))
                    trace[i].append((actions[i],(g.state,end)))
            t2=time.monotonic();marks.append([len(local),t1-tic,t2-t1]);print('batch',marks[-1],flush=True)
            for i,tr in trace.items():
                assert hx(tr)==expected[j+i]['trace']
                proof.append(hx(tr))
    assert len(proof)==48
    sig=put(FILE,plan)
    print(put(PROOF,dict(split=sig,ok=len(proof),hashes=proof,workers=c.stats,maxmenu=max(menu),marks=marks,
                   job=os.environ['SLURM_JOB_ID'],total=time.monotonic()-start)),flush=True)
if __name__=='__main__':
    os.umask(0o077);test()
