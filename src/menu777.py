"""Rank legal commands from learned guard clauses and a vote over prior actions."""
import sqlite3,sys,os,collections,functools,math,itertools,time
from types import SimpleNamespace as NS
import games776 as env
from games776 import ROOT,Path,sha,hx,put,load,board,frame,grid,core,deploy,panel,t,json,interface,flow,c
from schoollm import tokenize
import generate526 as gen
OUT=ROOT/'results/program/777'
VARIANTS=('N','R','B','S')
VIEWS=('N','R','H','M')
SEED=12776
def config(m,v):
    assert m in ('olmo1','olmo7')and v in VARIANTS+('0',)
    return NS(m=m,policy=v,seed=SEED,lr=.0001,batch=16,rank=8,passes=2,cap=16)
def pins(m):
    paths=[Path(__file__),Path(env.__file__),env.LOCK,Path(c.__file__),Path(deploy.__file__),Path(deploy.memory.__file__),
       Path(deploy.grow.__file__),Path(t.__file__),Path(gen.__file__),ROOT/'env'/(m+'.json'),*gen.basefiles(),
       *(ROOT/'src'/f'{s}.py'for s in ('train500','schoollm','trace499','seal511','lmcore','panel558','flow555'))]
    return dict(files={str(f.resolve().relative_to(ROOT)):sha(f)for f in paths},base=env.pins())
def loc(m):return OUT/(m+'.json')
@functools.lru_cache(None)
def book():
    tx,panels,_=env.read()
    lessons=[flow.approved(tx[k])for k in ('earlier','incoming')]
    episodes={r['case']:r for g in lessons for r in g}
    assert len(episodes)==340 and set(episodes).isdisjoint(panels['entries'])
    assert all(s['legal']for g in episodes.values()for s in g['steps'])
    return episodes,lessons
def fold(key):return int(hx(['fold777',key])[:10],16)%4
def keep(games):
    return sorted(games,key=lambda r:hx(['keep777',r['case']]))[:96]
@functools.lru_cache(None)
def archive(i,omit=-1):
    assert i in (0,1)and omit in (-1,0,1,2,3)
    _,lessons=book()
    initial=keep(lessons[0])
    mem=initial if not i else keep(initial+lessons[1])
    assert len(mem)==96 and mem==keep(sum(lessons[:i+1],[]))
    return [r for r in mem if fold(r['case'])!=omit]
@functools.lru_cache(None)
def harness(i,omit=-1):
    mem=archive(i,omit)
    rules=c.programs(c.samples('grid',mem),len(mem))
    assert len(rules)<=48 and all(r['support']>=6 and 10*r['mistakes']<=r['support']for r in rules)
    return rules,deploy.memory.Memory('grid',mem)
def inventory():
    fees=[]
    for i,omit in itertools.product(range(2),range(-1,4)):
        bank=archive(i,omit);program,mem=harness(i,omit)
        assert len(mem.rows)==sum(len(r['steps'])for r in bank)
        fees.append(dict(i=i,omit=omit,records=len(bank),steps=len(mem.rows),retained=[x['case']for x in bank],rules=program))
    return fees
def recommend(q,obs,menu,past,i,omit=-1):
    rules,mem=harness(i,omit)
    desc=c.describe('grid',q,obs,menu,past)
    hit=c.propose(rules,desc)
    case=mem.retrieve(q,obs,past,desc,'both')
    val=case['action']if case['support']>=3 and case['conf']>=.8 else None
    pick=hit['action']if hit is not None else None
    assert val is None or val in desc[2]
    assert pick is None or pick in desc[2]
    return dict(r=pick,m=val,rule=hit['index']if hit else -1,neighbors=case['sources'],support=case['support'],conf=case['conf'])
def neutral(q,obs,menu,past):
    allowed=c.menus('grid',q,obs,menu,past)
    assert len(set(allowed))==len(allowed)>0
    ref=hx([q,obs,[p['cmd']for p in past]])
    return sorted(allowed,key=lambda cmd:hx(['neutral777',ref,cmd]))
def order(seq,rec,v):
    assert v in VIEWS
    if v=='N':return seq
    act=rec['r']if v=='H'else rec['m']if v=='M'else(rec['r']or rec['m'])
    if act is None:return seq
    assert act in seq
    return [act]+[x for x in seq if x!=act]
def message(q,obs,past,options):
    prefix=('You control a robot. Complete the mission with as few moves as possible. '
        'Your view is relative to the direction you face. You may need to turn to find the target. '
        'Choose exactly one available action. Copy its full text, including any color or number, without explanation.')
    return (prefix+'\nMission: '+q+'\nPrevious actions: '+(' | '.join(v['cmd']for v in past)or 'none')+
        '\nCurrent view: '+obs.strip()+'\nAvailable actions:\n'+'\n'.join(options)+'\nMission: '+q+'\nWrite only the next action.')
def picks(i):
    rows,lessons=book()
    slots=[(x['case'],p)for x in lessons[i]for p in range(len(x['steps']))]
    assert len(slots)==len(set(slots))
    exact=[x for n in range(math.ceil(512/len(slots)))for x in sorted(slots,key=lambda k:hx([SEED,i,n,k]))][:512]
    assert len(set(exact))==min(len(slots),512)
    return exact
def slot(x):return x[0]+'/'+str(x[1])
def items(i):
    earlier=picks(0)if i else []
    return [(k,1)for k in picks(i)]+[(k,0)for k in earlier]
def record(i,k,new):
    rows,_=book();uid,j=k;g=rows[uid];q=g['goal'];r=g['steps'][j];obs=r['obs'];menu=r['menu']
    past=[{z:x[z]for z in ('cmd','menu','obs')}for x in g['steps'][:j]]
    seq=neutral(q,obs,menu,past)
    assert r['cmd']in seq
    recs={}
    for p in {i,0 if not new else i}:
        assert all(x['case']!=uid for x in archive(p,fold(uid)))
        recs[p]=recommend(q,obs,menu,past,p,fold(uid))
    tables={v:order(seq,recs[i],v)for v in ('N','R')}
    tables['S']=order(seq,recs[0 if not new else i],'R')
    assert all(sorted(x)==sorted(seq)for x in tables.values())
    return {v:message(q,obs,past,tables[v])for v in tables},r['cmd'],dict(new=new,n=len(seq),
               nfirst=int(seq[0]==r['cmd']),rfirst=int(tables['R'][0]==r['cmd']),sfirst=int(tables['S'][0]==r['cmd']),
               changed=int(tables['R']!=seq),refresh=int(tables['S']!=tables['R']),
               rule=int(recs[i]['r']is not None),memory=int(recs[i]['m']is not None),recs=recs)
def cache(tok,i):
    detail={};work=[]
    for k,new in items(i):
        name=slot(k)
        if name in detail:continue
        prompts,out,d=record(i,k,new)
        detail[name]=d
        work.extend((name+'.'+v,text,out)for v,text in prompts.items())
    table={x[0]:x for x in tokenize(tok,work)}
    assert len(table)==len(work)
    assert all(len(y)<=16 and len(p)+16<3950 for k,p,y in table.values())
    for k in detail:
        xx=table[k+'.N']
        for v in 'RS':
            q=table[k+'.'+v]
            assert xx[2]==q[2] and collections.Counter(xx[1])==collections.Counter(q[1])
    return table,detail

def schedule(i,v):
    assert v in VARIANTS
    collection=items(i)
    width=8 if i else 16
    choices=[]
    for row in range(512//width):
        first=list(range(row*width,(row+1)*width))
        last=[j+512 for j in first]if i else []
        choices.append(first+last)
    seq=[];tags=[];modes=[];counts=collections.Counter()
    for ep in (0,1):
        for b in sorted(range(len(choices)),key=lambda j:hx([SEED,i,'batch',ep,j])):
            selected=choices[b]
            batch=[];order=[];views=[]
            for j in sorted(selected,key=lambda n:hx([SEED,i,'row',ep,n])):
                k,new=collection[j];u=slot(k)
                mode='NR'[(j%2)^ep]if new or v=='B'else v
                batch.append(u+'.'+mode);order.append(u);views.append(mode)
                counts[new,mode]+=1
            assert views.count('R')==((8 if not i else 4)+(4 if i and v=='B'else 8 if i and v=='R'else 0))
            seq.append(batch);tags.append(order);modes.append(views)
    assert counts[1,'R']==counts[1,'N']==512
    if i and v=='B':assert counts[0,'R']==counts[0,'N']==512
    assert len(seq)==64*(i+1)
    return seq,tags,modes
def prepare(tok,i,v,base=None):
    table,detail=cache(tok,i)if base is None else base
    steps,tags,modes=schedule(i,v)
    entries={k:table[k]for k in sorted(set(itertools.chain.from_iterable(steps)))}
    fees=collections.Counter();costs=[]
    for g in steps:
        cost=t.batchcost([entries[k]for k in g]);fees.update(cost);costs.append(cost)
    return entries,steps,dict(stage=i+1,n=fees['n'],steps=len(steps),distinct=len(entries),inputs=fees['inp'],
             outputs=fees['out'],padded=fees['padded'],costs=hx(costs),history=hx(detail),order=hx(tags),display=hx(modes),
             schedule=hx(steps),tensors=hx(entries),labels=hx([[entries[k][2]for k in g]for g in steps]),
             maxin=max(len(x[1])for x in entries.values()),maxout=max(len(x[2])for x in entries.values()))
def preflight(m):
    sig=pins(m);tic=time.monotonic()
    tr=panel.FixedSize(t.tokenizer(m));fees=[];info=inventory();summary=[]
    checks=load(env.LOCK)
    for i in (0,1):
        base=cache(tr,i)
        ledger={}
        for z in (0,1):
            items_z=[r for r in base[1].values()if r['new']==z]
            ledger[str(z)]={k:sum(x[k]for x in items_z)for k in ('nfirst','rfirst','sfirst','changed','refresh','rule','memory')}
            ledger[str(z)]['total']=len(items_z)
        stats={v:prepare(tr,i,v,base)[-1]for v in VARIANTS}
        for f in ('n','steps','inputs','outputs','padded','costs','history','order','labels','maxin','maxout'):
            assert len({r[f]for r in stats.values()})==1,f
        if i==0:assert all(r==stats['B']for r in stats.values())
        print('checked',m,i,ledger,stats['B']['inputs'],stats['B']['outputs'],round(time.monotonic()-tic,1),flush=True)
        fees.append(stats);summary.append(ledger)
    tr.check();assert sig==pins(m)and checks==load(env.LOCK)
    print('verified',put(loc(m),dict(job=os.environ['SLURM_JOB_ID'],model=m,pins=sig,history=fees,programs=info,counts=summary)))
if __name__=='__main__':os.umask(0o077);preflight(*sys.argv[1:])
