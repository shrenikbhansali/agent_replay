"""Repeat a fixed rehearsal pairing or vary it between uses. Counterbalance every optimizer step."""
import sqlite3,sys,os,collections,time,functools,itertools
import recall850 as rank
import couple833 as src
import joint674
from joint674 import view
from couple833 import ROOT,Path,hx,sha,put,load,t,gen,panel,old,basic,memory,code,cache,design,VIEWS
OUT=ROOT/'results/program/851'
REPS='123'
MODES='SCPRT'
ARMS=tuple(v+b for b in REPS for v in MODES)
SERVE=('D','F','RW','LW','RE','LE')
def config(m,o,v):
    assert o=='0'and v in ARMS and m in ('olmo7','olmo1')
    a=src.config(m,o,'B');a.policy=v;a.seed=8501+int(v[1])*10000
    return a
def loc(m):return OUT/(m+'.json')
def pins(m):
    assert rank.read()[1]==sha(rank.OUT/'checked.json')
    sig=src.pins(m)
    assert load(src.loc(m))['sig']==sig
    for p in (Path(__file__),Path(src.__file__),Path(joint674.__file__),src.loc(m),Path(rank.__file__),
              rank.OUT/'checked.json',rank.OUT/'sealed.json',rank.OUT/'rows.json',rank.extra.LOCK,rank.PLAN,
              Path(rank.extra.__file__),rank.extra.OUT/'questions.json'):
        sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return sig
def orientation(v,stage,pair,h,fixed,left,n):
    policy,seed=v
    if not fixed and policy=='S':return design.sign('X'+seed,stage,pair)
    # A held API pair has two matched pairs of archived requests. P gives opposite signs to its two members within an API.
    if policy=='P':
        return src.sign('P851',seed,stage,pair)*(-1)**h
    # For the unpaired API only, left and right are two requests for that API. They always get opposite signs.
    if fixed and policy=='S':return src.sign('S851',seed,left)
    first=src.sign('RX851',seed,left,0)
    if policy=='C':return first
    if policy=='T':return first*(-1)**n
    assert policy=='R'
    return src.sign('RX851',seed,left,n)
@functools.lru_cache(None)
def schedule(v):
    assert v in ARMS
    occurs=collections.Counter();signed=collections.defaultdict(list)
    allsteps=[]
    for i in range(4):
        steps=[]
        for j,(_,older)in enumerate(src.units(i)):
            planned={}
            for stage,pair,h,fixed,left,right in older:
                n=occurs[left];assert occurs[right]==n
                bit=orientation(v,stage,pair,h,fixed,left,n)
                planned[left]=bit;planned[right]=-bit
                occurs.update([left,right])
                signed[left].append(bit);signed[right].append(-bit)
            row=src.dispatch(i,'B')[j]
            assert len(planned)==(0 if i==0 else 4)
            step=[(k,src.PAIR[planned[k]][int(w in 'RL')]if k in planned else w)for k,w in row]
            assert all((k==z and (r in 'RL')==(s in 'RL'))for (k,r),(z,s)in zip(row,step,strict=True))
            assert all((k,s)in row for k,s in step if k not in planned)
            assert collections.Counter(s for _,s in step)==dict.fromkeys(VIEWS,4)
            steps.append(step)
        allsteps.append(steps)
    mem={x['key']:x for x in memory(2)}
    assert set(mem)==set(signed) and sum(occurs.values())==912
    groups=collections.defaultdict(list);report=[]
    for k,bits in sorted(signed.items()):
        if v[0]in 'SCP':assert len(set(bits))==1
        if v[0]=='T':assert all(b==-c for b,c in zip(bits,bits[1:]))
        x=mem[k];a=hx(x['action']);groups[a].append(k)
        report.append(dict(policy=v,level='request',unit=k,api=a,release=x['at']+1,n=len(bits),
                 plus=bits.count(1),excess=sum(bits),changes=sum(b!=c for b,c in zip(bits,bits[1:]))))
    for a,(k,l)in sorted(groups.items()):
        bits=signed[k]+signed[l]
        stage=mem[k]['at']
        if v[0]=='P':assert signed[k][0]!=signed[l][0]
        if v[0]=='S'and a in design.assignments('X'+v[1]):assert len(set(bits))==1
        report.append(dict(policy=v,level='api',unit=a,api=a,release=stage+1,n=len(bits),
                 plus=bits.count(1),excess=sum(bits),changes=''))
    return allsteps,report
def dispatch(i,v):return schedule(v)[0][i]
practice=view(src.practice,dispatch=dispatch)
@functools.lru_cache(None)
def questions():
    mem,asks=rank.queries();r,receipt=rank.read()
    msgs={};routes={}
    for k,q in sorted(asks.items()):
        row={}
        for view_ in SERVE:
            d=[mem[z]for z in r[k][view_[1]]]if len(view_)>1 else []
            h=old.state(3)[0]if view_[0]in 'FL'else []
            text=old.message(q,h,d)
            if view_[-1]!='E':assert text==basic.message(3,q,view_[0])
            z=hx(text);row[view_]=z
            assert msgs.setdefault(z,text)==text
        routes[k]=row
    assert len(routes)==1169
    assert len(msgs)==6*1169-2*load(rank.OUT/'sealed.json')['stats']['identical']
    return msgs,routes
def audit(m):
    start=time.monotonic();sig=pins(m);tr=panel.FixedSize(t.tokenizer(m))
    ref=load(src.loc(m))
    fees=collections.defaultdict(list)
    for i in range(4):
        idx,table=cache(tr,i)
        for k in idx:
            def bag(v):return collections.Counter(table[code(k,v)][1])
            assert bag('D')+bag('L')==bag('F')+bag('R')
        for v in ARMS:
            a=config(m,'0',v)
            _,steps,bill=practice(a,i,(idx,table))
            standard=ref['bills']['B'][i]
            for key in standard:
                if key in ('tensors','schedule','signs','policy','padded'):continue
                assert standard[key]==bill[key]
            if not i:assert bill['schedule']==standard['schedule']
            fees[v].append(bill)
        print(m,i,bill['steps'],bill['inputs'],bill['outputs'],round(time.monotonic()-start,2),flush=True)
    for seed in REPS:
        for j in range(4):
            assert all(config(m,'0',v+seed).seed==config(m,'0','C'+seed).seed for v in MODES)
        first={}
        for v in 'CRT':
            for i in range(1,4):
                mem={z['key']for z in memory(i-1)}
                for st in dispatch(i,v+seed):
                    for k,h in st:
                        if k in mem:first.setdefault((v,k),1 if h in 'DL'else -1)
        assert len(first)==222
        for k in memory(2):assert len({first[v,k['key']]for v in 'CRT'})==1
    msg,routes=questions()
    widths=[len(gen.prepare(tr,x))for x in msg.values()];assert max(widths)+a.cap<=3950
    serve=dict(data=hx(msg),index=hx(routes),n=len(routes),distinct=len(msg),inputs=sum(widths),maxin=max(widths))
    tr.check();assert sig==pins(m)
    meta={v:schedule(v)[1]for v in ARMS}
    p=loc(m);p.parent.mkdir(exist_ok=True,parents=True);assert not p.exists()
    print('verified',put(p,dict(job=os.environ['SLURM_JOB_ID'],sig=sig,practice=meta,bills=fees,serve=serve)),serve,flush=True)
if __name__=='__main__':
    os.umask(0o077)
    for m in sys.argv[1:]:audit(m)

