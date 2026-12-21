"""Private, offline WebShop server. No request ever leaves this process."""
from site508 import *
from shop_world import h,norm
import socket,traceback
DEST=ROOT/'results/program/521'
REF=HERE/'replay.json'
SPLIT=DEST/'split.json'
def digest(x):return h(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False))
def sources():
    return {str(p.relative_to(ROOT)):sha(p)for p in [Path(__file__),ROOT/'notes/521_pre.md',REF,ROOT/'src/site508.py',
                 FOLDER/'train_public.json',FOLDER/'train_goals.json']}
def partition(goals,exclude):
    def targets(keys):return {goals[int(k)]['asin']for k in keys}
    def queries(keys):return {norm(goals[int(k)]['query'])for k in keys}
    allkeys=sorted([str(k).zfill(5)for k in goals],key=lambda k:h('521.u.'+k))
    bad=targets(exclude)
    drop=[k for k in allkeys if goals[int(k)]['asin']in bad]
    allowed=[k for k in allkeys if goals[int(k)]['asin']not in bad]
    xfer=[k for k in allowed if int(h('521.q.'+norm(goals[int(k)]['query']))[:8],16)%5==0]
    hold=targets(xfer);seen=set();skip=[];main=[];dupe=[]
    reserved=set(xfer)
    for k in allowed:
        if k in reserved:continue
        a=goals[int(k)]['asin']
        if a in hold:skip.append(k)
        elif a in seen:dupe.append(k)
        else:seen.add(a);main.append(k)
    groups=dict(fixtures=drop,transfer=xfer,conflicts=skip,bank=main[:384],probe=main[384:768],development=main[768:],repeat=dupe)
    assert len(allkeys)==6571 and len(exclude)==256 and len(main)>768
    assert sorted(sum(groups.values(),[]))==sorted(allkeys)
    assert not targets(xfer)&targets(main)and not queries(xfer)&queries(main)
    assert len(targets(main))==len(main)
    stats={}
    for name,ks in groups.items():
        stats[name]=dict(n=len(ks),products=len(targets(ks)),queries=len(queries(ks)),
            instructions=len({norm(goals[int(k)]['instruction_text'])for k in ks}),common=len(queries(ks)&queries(groups['bank'])))
    return dict(groups=groups,stats=stats)
class Live:
    def __init__(self,loc,test):
        self.ref=read(REF)
        assert self.ref['files']==manifest() and self.ref['source']==sha(HERE/'products.json')
        self.service=w=Site(loc,quick=True)
        self.tests=[z['u']for z in self.ref['tests']]
        assert set(w.public)=={str(k).zfill(5)for k in w.server.goals}
        self.split=partition(w.server.goals,self.tests)
        if test:self.allow=set(self.tests)
        else:
            rec=read(SPLIT)
            assert rec==dict(**self.split,sources=sources())
            testrec=read(DEST/'verified.json')
            assert testrec['split']==sha(SPLIT) and testrec['n']==256
            self.allow=set(sum([self.split['groups'][k]for k in ('bank','probe','development')],[]))
        self.slots=[];self.active=[];self.count=[];self.done=[]
        self.metrics=collections.Counter()
    def reset(self,ids):
        w=self.service
        assert 0<len(ids)<=128 and len(ids)==len(set(ids)) and set(ids)<=self.allow
        while len(self.slots)<len(ids):
            self.slots.append(w.klass(server=w.server,observation_mode='text',num_prev_obs=0,get_image=0,human_goals=1))
        w.server.user_sessions.clear()
        self.active=ids;self.count=[0]*len(ids);self.done=[False]*len(ids)
        out=[]
        for i,u in enumerate(ids):
            w.client=self.slots[i];x,space=w.start(u)
            assert w.client.session==str(int(u)) and space['has_search_bar']
            out.append([x,space,0.,False])
        self.metrics['n']+=len(ids)
        return out
    def turn(self,actions):
        w=self.service;out=[];issued=set()
        for i,cmd in actions:
            assert type(i)==int and 0<=i<len(self.active)and i not in issued and not self.done[i] and 0<=self.count[i]<50
            assert isinstance(cmd,str)and len(cmd)<2048
            self.count[i]+=1;issued.add(i)
            u=self.active[i];w.client=self.slots[i]
            assert w.client.session==str(int(u))
            x,space,reward,end=w.step(cmd)
            self.metrics['actions']+=1
            if end:
                sess=w.server.user_sessions[str(int(u))]
                assert sess['done'] and sess['goal']==w.server.goals[int(u)]
                product_row=product(w.db,sess['asin'])
                grade=w.api.get_reward(product_row,w.server.goals[int(u)],product_row['price'],options=sess['options'])
                assert abs(float(grade)-reward)<1e-10
                self.metrics['settled']+=1;self.done[i]=True
            out.append([i,[x,space,reward,end]])
        return out
def serve(fd,mode):
    assert mode in ('test','run')and sys.version_info[:2]==(3,10)
    t=time.monotonic()
    with socket.socket(fileno=fd) as sock,sock.makefile('rb')as f,tempfile.TemporaryDirectory()as tmp:
        def send(result):sock.sendall((json.dumps(result,allow_nan=False,separators=(',',':'))+'\n').encode())
        w=None
        try:
            w=Live(tmp,mode=='test')
            send([True,dict(sources=sources(),time=time.monotonic()-t,partition=digest(w.split))])
            for row in f:
                tag,items=json.loads(row)
                if tag=='reset':x=w.reset(items)
                elif tag=='turn':x=w.turn(items)
                elif tag=='close':
                    if mode=='test':
                        assert w.metrics['n']==256 and w.metrics['settled']==256
                        print('partition',w.split['stats'],flush=True)
                        print('sealed',put(SPLIT,dict(**w.split,sources=sources())),flush=True)
                    send([True,dict(w.metrics)])
                    break
                else:raise ValueError(tag)
                send([True,x])
        except BaseException:
            send([False,traceback.format_exc()])
            raise
        finally:
            if w:w.service.close()
if __name__=='__main__':
    os.umask(0o077);serve(int(sys.argv[1]),sys.argv[2])
