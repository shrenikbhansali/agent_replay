"""Three independent ALFWorld studies of source pairings. No simulator outcomes or scoring labels."""
import sqlite3,os,sys,time,collections,itertools,functools
import format823 as base
from format823 import ROOT,Path,hx,sha,put,load,t,panel,lib,ref,prev,fit,gen,cur,choose,loss,CAP,FORMS,original,cold,data
from joint674 import view
import joint674
OUT=ROOT/'results/program/855'
DOC=ROOT/'notes/855_pre.md'
ARMS='BXYPQ'
def config(tag,s,v):
    assert len(tag)==2 and tag[0]in 'AOT'and tag[1]in '17'and len(v)==1 and v in ARMS
    a=base.config('olmo'+tag[1],s,'B');a.batch=8;a.tag=tag;a.copy=v
    assert a.policy=='B'
    return a
def loc(tag,s):return OUT/tag/(s+'.json')
def pins(a):
    refconf=base.config(a.m,a.order,'B')
    p=base.pins(refconf);src=base.loc(a.m,a.order);assert load(src)['pins']==p
    for q in (Path(__file__),src,DOC,Path(base.__file__),Path(joint674.__file__)):
        p['files'][str(q.resolve().relative_to(ROOT))]=sha(q)
    return p
def form(tag,v):
    assert v in FORMS
    return v if tag[0]=='T'else 'F'
def message(tag,x,bank,near,v):
    msg=base.message(x,bank,near,form(tag,v))
    menu='\nAvailable routines:\n'+'\n'.join(sorted(bank))
    assert msg.count(menu)==1
    if v=='F':
        if tag[0]=='A':return msg.replace(menu,'')
        if tag[0]=='O':return msg.replace(menu,'\nAvailable routines:\n'+'\n'.join(sorted(bank,reverse=True)))
    return msg
def episodes(tag,s,i,v):
    return view(base.episodes,message=functools.partial(message,tag))(s,i,v)
serving=base.serving
@functools.lru_cache(None)
def order(s,i):
    xs,_,_,_=base.source(s,i)
    pools=[[j for j,x in enumerate(xs)if (x['at']==i)==z] for z in (False,True)]
    assert list(map(len,pools))==[64*int(bool(i)),64]
    for ns in pools:ns.sort(key=lambda j:hx(['age855',s,i,j]))
    n=2 if i else 4
    out=[]
    for k in range(0,64,n):
        step=[]
        for pool in pools:
            for z,j in enumerate(pool[k:k+n]):
                step.append((j,1 if z%2 else -1))
        assert len(step)==4 and sum(p for j,p in step)==0
        out.append(step)
    assert sorted(j for g in out for j,p in g)==list(range(len(xs)))
    return out
def encode(tr,tag,s,i):
    xs,near,bank,_=base.source(s,i);samples=[]
    for j,x in enumerate(xs):
        for v in FORMS:
            form0=form(tag,v)
            target=base.render(x['call'].split(' | '),form0)
            assert base.interpret(target,bank,form0)==x['call']
            for h in 'DR':
                text=message(tag,x,bank,near[j]if h=='R'else[],v)
                samples.append((base.name(j,v,h),text,target))
    table=cold.encoded(tr,samples)
    for j in range(len(xs)):
        def packed(v,h):return table[base.name(j,v,h)][1:]
        for h in 'DR':
            x,y=packed('F',h);z,w=packed('L',h)
            if tag[0]in 'OT':assert collections.Counter(x)==collections.Counter(z)
            if tag[0]=='A':assert len(z)>len(x)
            if tag[0]in 'AO':assert y==w
            assert collections.Counter(y)==collections.Counter(w)
        for v in FORMS:assert packed(v,'D')[1]==packed(v,'R')[1]
        def bag(v,h):return collections.Counter(packed(v,h)[0])
        assert bag('F','D')+bag('L','R')==bag('F','R')+bag('L','D')
    return table
def choose_subset(a,i,table):
    xs,near,bank,_=base.source(a.order,i);steps=[];costs=collections.Counter()
    signs=[];layout=[];widths=[];info={};picked={};stable=[]
    for r,g in enumerate(order(a.order,i)):
        slots=[];byage=collections.Counter()
        for j,p in g:
            later=xs[j]['at']==i
            if i and a.copy!='B':p=(1 if a.copy in 'XP'else -1)*(1 if later else -1)
            signs.append(p);byage[later,p]+=1
            for h in 'DR':
                v='L'if (h=='R')==(p==1)else 'F'
                key=base.name(j,v,h);slots.append((j,h,key))
                assert key not in picked
                picked[key]=table[key];n=len(table[key][2])
                ix=4*int(not later)+2*int(h=='R')+int(v=='L')
                info[key]=([1.0]*n,[ix]*n)
        if i and a.copy=='B':assert sorted(byage.values())==[1,1,1,1]
        slots.sort(key=lambda q:hx(['slot855',a.order,i,r,q[0],q[1]]))
        keys=[k for j,h,k in slots]
        assert len(keys)==8 and collections.Counter(k[-2:]for k in keys)==dict(FD=2,FR=2,LD=2,LR=2)
        steps.append(keys);layout.append([(j,h)for j,h,k in slots])
        fee=t.batchcost([table[k]for k in keys])
        widths.append([[len(u)for u in table[k][1:]]for k in keys])
        stable.append((fee['inp'],fee['out']));costs.update(fee)
    assert len(picked)==costs['n']==len(xs)*2 and len(steps)==(32 if i else 16)
    freq=loss.classify(*loss.weights(info,list(itertools.chain.from_iterable(steps))))
    assert sum(freq['size'])==costs['out']and freq['size']==freq['mass']and not freq['zero']
    fee=dict(copy=a.copy,release=i+1,inputs=costs['inp'],outputs=costs['out'],padded=costs['padded'],
             steps=len(steps),features=hx(picked),order=hx(steps),n=costs['n'],layout=hx(layout),logical=hx(stable),
             signs=hx(signs),size=freq['size'],mass=freq['mass'],n_zero=freq['zero'],widths=hx(widths),
             near=hx([[u['key']for u in z]for z in near]),targets=hx([x['call']for x in xs]))
    return picked,steps,info,fee
def audit(tag,s,tr):
    tic=time.monotonic()
    a=config(tag,s,'B');sig=pins(a)
    former=load(base.loc(a.m,s));run=[];tests={}
    for i in range(6):
        table=encode(tr,tag,s,i)
        budgets={v:choose_subset(config(tag,s,v),i,table)[3]for v in ARMS}
        common=['steps','inputs','outputs','layout','logical','targets','near','n_zero','n']
        if tag[0]in'OT':common+=['widths','padded']
        for v in ARMS:
            assert budgets[v]['near']==former['training'][i]['B']['near']
            for k in common:assert budgets[v][k]==budgets['B'][k]
            if not i:assert dict(budgets[v],copy='B')==budgets['B']
        if i:
            assert dict(budgets['X'],copy='P')==budgets['P']
            assert dict(budgets['Y'],copy='Q')==budgets['Q']
            assert len({budgets[v]['signs']for v in ARMS})==3
            doc={};counts={}
            for v in FORMS:
                msg,paths,bank,index=episodes(tag,s,i,v);seq={k:gen.prepare(tr,x)for k,x in msg.items()}
                counts[v]={k:{h:collections.Counter(seq[u])for h,u in vals.items()}for k,vals in paths.items()}
                doc[v]=serving(msg,paths,index,{k:len(u)for k,u in seq.items()})
                if v=='L'or tag[0]=='T':assert doc[v]==former['serving'][str(i)][form(tag,v)]
                assert doc[v]['maxlen']+CAP<=3950
            if tag[0]in 'OT':assert counts['F']==counts['L']
            else:
                for k in counts['F']:
                    ff=counts['F'][k];ll=counts['L'][k]
                    assert ff['D']+ll['R']==ll['D']+ff['R']
            tests[str(i)]=doc
        run.append(budgets)
        print('checked',tag,s,i+1,budgets['B']['inputs'],budgets['B']['outputs'],round(time.monotonic()-tic,2),flush=True)
    tr.check();assert pins(a)==sig
    p=loc(tag,s);p.parent.mkdir(exist_ok=True,parents=True);assert not p.exists()
    print('verified',put(p,dict(job=os.environ['SLURM_JOB_ID'],pins=sig,grammar=former['grammar'],training=run,serving=tests)),flush=True)
def main(tag,orders):
    tr=panel.FixedSize(t.tokenizer('olmo'+tag[1]))
    for s in orders:audit(tag,s,tr)
if __name__=='__main__':os.umask(0o077);main(*sys.argv[1:])

