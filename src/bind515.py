"""Cheap public-information policies on the same 336 development episodes as study 510."""
from skill510 import *
from verify507 import summaries
import io,contextlib,csv,statistics
OUT=ROOT/'results/program/515'
PLAN=ROOT/'notes/515_pre.md'
def commitments515(m):
    return {str(k.relative_to(ROOT)):sha(k)for k in [Path(__file__),PLAN,*inputs('olmo7'if m in ('fixed','swap')else m)]}
def agenda(q):
    if ' after you 'in q:
        a,b=q.split(' after you ',1)
        return agenda(b)+agenda(a)
    return re.split(', then | and ',q)
def wordset(message,group):
    return next((s for s in words(message)if s in group),None)
def match(q,a):
    goal='pickup 'if q.startswith('pick')else 'toggle 'if q.startswith('open')else 'go to '
    color=wordset(q,COLOR);item=wordset(q,OBJECT)
    return a.startswith(goal)and (not color or color in a.split())and(not item or item in a.split())
def bind(q,state,past,observations):
    goals=agenda(q)
    j=0
    for a in past:
        if j<len(goals)-1 and match(goals[j],a):j+=1
    q=goals[j];color=wordset(q,COLOR)
    obs=state['obs'];menu=state['menu']
    hand=obs.split('You are carrying a ')[-1]if 'You are carrying a 'in obs else ''
    key=wordset(hand,COLOR)if 'key'in hand else None
    locks=[c for x in observations+[obs]for c in re.findall(r'(\w+) locked door',x)]
    if color and 'door'in q:locks=[c for c in locks if c==color]
    turn='turn right'if 'right'in q else 'turn left'
    def order(k):
        a=menu[k];c=wordset(a,COLOR)
        if match(q,a)and('locked'not in a or a.startswith('go to ')or c==key):score=200
        elif 'toggle'in a and 'locked'in a and c==key:score=182
        elif a.startswith('pickup')and c in locks and 'key'in a and not hand:score=172
        elif hand and (key is None or locks and key not in locks)and a=='drop':score=163
        elif a.startswith('turn ')and len(past)<3:score=145+int(a==turn)
        elif a.startswith('toggle and go through')and 'closed'in a:score=126
        elif a.startswith('go through'):score=121
        elif a.startswith('pickup ')and 'key'in a and not hand:score=116
        elif a.startswith('turn '):score=93+int(a==turn)
        elif a=='move forward':score=85
        elif a.startswith('go to ')and 'door'in a:score=73
        else:score=50
        return -score+4*past.count(a)+14*sum(p==a and o==obs for p,o in zip(past,observations)),hx([q,a])
    return min(state['allowed'],key=order),None
def vector(q,state,past):
    a,b,c,d=contexts(q,state,past)[0]
    return a,frozenset(b),c,d,frozenset(abstract(q,state['obs']).split())
class Retrieve:
    def __init__(self,bank):
        self.records=[]
        for i,v in enumerate(bank):
            q=v['goal'];past=[]
            for j,r in enumerate(v['steps']):
                self.records.append((vector(q,r['state'],past),abstract(q,r['action']),i,j))
                past.append(r['action'])
    def __call__(self,q,state,past,observations):
        a,b,c,d,e=vector(q,state,past)
        opts=collections.defaultdict(list)
        for i in state['allowed']:
            opts[abstract(q,state['menu'][i])].append(i)
        best=None
        for (u,v,w,x,y),answer,i,j in self.records:
            if answer not in opts:continue
            key=(a==u,overlap(b,v),c==w,d==x,overlap(e,y),-i,-j)
            if not best or key>best[0]:best=key,answer,[i,j]
        if not best:return decide(state,None),None
        return min(opts[best[1]],key=lambda i:hx([a,state['menu'][i]])),best[2]
def simulate(m,policy,guard,cls):
    keys=cases(guard)
    batch=[]
    for i,(t,s)in enumerate(keys):
        o=Game(t,s,guard,cls);q=o.env.goal
        if m=='swap':
            other,seed=keys[i//28*28+(i+1)%28]
            assert other!=t and s==seed
            temp=Game(other,seed,guard,cls)
            brief=temp.env.goal;temp.env.close()
        else:brief=q
        observations=[]
        while not o.ended():
            state,text=o.observe('F')
            # The order, command tags and messages are the same as in the real task.
            # No message digest or true mission goes to the binder.
            idx,borrowed=policy(brief,state,o.cmds,observations)
            o.move(state,idx,None);o.logs[-1]['example']=borrowed
            observations.append(state['obs'])
        r=o.finish();r['brief']=brief;batch.append(r)
    return batch
def execute(m):
    assert m in (*MODELS,'fixed','swap')
    start=time.monotonic()
    bank,goals=history('olmo7'if m in ('fixed','swap')else m)
    policy=bind if m in ('fixed','swap')else Retrieve(bank)
    dest=OUT/m;dest.mkdir(parents=True,exist_ok=False)
    pins=commitments515(m)
    with world()as(g,cls),contextlib.redirect_stdout(io.StringIO()):
        batch=simulate(m,policy,g,cls)
        job=os.environ['SLURM_JOB_ID']
        receipt=put(dest/'traces.json',batch)
        assert len(batch)==336
        for (t,s),rec in zip(cases(g),batch):
            game=Game(t,s,g,cls);seen=[]
            for r in rec['steps']:
                st,_=game.observe('F')
                assert st==r['state']and not game.ended()
                idx,example=policy(rec['brief'],st,game.cmds,seen)
                game.move(st,idx,None);game.logs[-1]['example']=example
                seen.append(st['obs'])
            assert dict(game.finish(),brief=rec['brief'])==rec
    rows=[dict(t=e['level'],s=e['seed'],goal=e['goal'],new=int(e['goal'] not in goals),win=e['success'],native=e['native'],
        same=int(e['brief']==e['goal']),high=len(e['steps']),retrieved=sum(x['example']is not None for x in e['steps']))for e in batch]
    with (dest/'episodes.csv').open('x')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result=dict(job=job,policy=m,matched=sum(v['same']for v in rows),trace=receipt,episodes=sha(dest/'episodes.csv'),
       states= sum(v['high']for v in rows),retrieved=sum(v['retrieved']for v in rows),
       all=summaries(batch),new=summaries([e for e in batch if e['goal']not in goals]),pins=pins,wall=time.monotonic()-start)
    print(put(dest/'report.json',result))
    print('done',m,result['all']['wins'],result['new']['wins'],result['matched'],result['wall'],flush=True)
if __name__=='__main__':
    os.umask(0o077);execute(sys.argv[1])
