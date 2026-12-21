"""Two sources of support in a continual SGD service curriculum. No assessment targets."""
import sqlite3,sys,os,collections,functools,itertools
import dialog763 as old
from dialog763 import ROOT,Path,load,sha,hx,put,t,panel,tokenize,gen,src,message,rank,state,canonical,seq
OUT=ROOT/'results/program/866'
DOC=ROOT/'notes/866_pre.md'
CELLS=('FD','FR','LD','LR')
ALL='BXYPQ'
def config(m,o,v):
    assert v in tuple(ALL)and m in ('olmo7','olmo1')
    a=src.config(m,o,'M');a.style=a.policy=v
    return a
def pins(m,o):
    s=src.pins(m)
    for p in (Path(__file__),Path(old.__file__),DOC):s['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return s
def loc(m,o):return OUT/m/(o+'.json')
def coin(*k):return int(hx(['join866',*k])[:8],16)%2
def messages(x,bank,near):
    return {v:message(x,bank if v[0]=='L'else [],near if v[1]=='R'else [])for v in CELLS}
def pack(k,v):return v+'_'+k
def present(s,b):
    assert s in (-1,1)and b in (0,1)
    r=('FD','LR')if s>0 else ('FR','LD')
    return r[b]
@functools.lru_cache(64)
def schedule(o,i):
    a=src.config('olmo7',o,'M')
    roster,history,fresh,mem=state(o,i)
    sel,n=src.choose(a,i)
    assert n==len(fresh)*int(i>0)and sel[n:]==fresh
    # Index individual occurrences so repeated replay slots never collapse.
    groups=[sorted(range(n,len(sel)),key=lambda k:hx(['join866',o,i,'new',k]))]
    if i:groups.append(sorted(range(n),key=lambda k:hx(['join866',o,i,'past',k])))
    per=2 if i else 4
    bins=[];at=[];pairs=[]
    for j in range(0,len(fresh),per):
        sub=sum([a[j:j+per]for a in groups],[])
        assert 1<=len(sub)<=4
        arranged=sorted([(k,b)for k in sub for b in (0,1)],key=lambda t:hx(['place866',o,i,t]))
        bins.append(arranged)
    for j,u in enumerate(zip(*groups,strict=True)):
        for idx,k in enumerate(u):pairs.append((k,j,idx))
    basis={k:(j,g)for k,j,g in pairs}
    assert set(basis)==set(range(len(sel)))
    assert sorted(sum(bins,[]))==list(itertools.product(range(len(sel)),(0,1)))
    mix=coin('start',o,i)
    for x in sel:at.append(x['at']==i)
    signs={}
    for v in ALL:
        s=[]
        for k,x in enumerate(sel):
            j,g=basis[k]
            assert at[k]==(g==0)
            f=1 if at[k]else -1
            if not i or v=='B':f*=1-2*((mix+j)%2)
            elif v in 'YQ':f*=-1
            s.append(f)
        signs[v]=s
    if i:
        assert signs['X']==signs['P']==[-x for x in signs['Q']]==[-x for x in signs['Y']]
        assert all(s==1-2*int(not z)for s,z in zip(signs['X'],at,strict=True))
    else:assert all(x==signs['B']for x in signs.values())
    return sel,bins,signs
def encode(tr,o,i):
    sel,bins,signs=schedule(o,i)
    bank,_,_,mem=state(o,i)
    subjects={x['key']:x for x in sel}
    pairs={k:rank(x,mem)for k,x in subjects.items()}
    entries=[(pack(k,v),q,canonical(x))for k,x in subjects.items()for v,q in messages(x,bank,pairs[k]).items()]
    table={x[0]:x for x in tokenize(tr,entries)}
    assert len(table)==4*len(subjects)and all(0<len(y)<=src.CAP and len(x)+src.CAP<3950 for _,x,y in table.values())
    bags={};lens={}
    for k in subjects:
        data={v:table[pack(k,v)]for v in CELLS}
        assert len({tuple(x[2])for x in data.values()})==1
        def both(sign):
            return sum([data[present(sign,b)][1]for b in (0,1)],[])
        a,b=both(1),both(-1)
        counter=collections.Counter(a)
        assert counter==collections.Counter(b),(k,counter-collections.Counter(b),collections.Counter(b)-counter)
        bags[k]=hx(sorted(counter.items()));lens[k]=len(a)
    chosen={k:[x['key']for x in z]for k,z in pairs.items()}
    return sel,table,bins,signs,chosen,bags,lens
def prepare(a,i,compiled):
    sel,table,bins,signs,chosen,bags,lens=compiled
    v=a.policy
    plans=[];steps=[];tags=[];assist=[];sizes=[];labels=[];fees=[];stock=[];summaries=[]
    for row in bins:
        step=[];tags0=[];exposure=[];y=[];counts=collections.Counter()
        for k,b in row:
            key=sel[k]['key'];cell=present(signs[v][k],b)
            r=pack(key,cell);step.append(r);counts.update([cell])
            tags0.append([k,key,b]);y.append(table[r][2])
            if cell[1]=='R':exposure.append([k,key,chosen[key]])
        ids=sorted(set(k for k,b in row))
        if i:assert counts=={cell:len(row)//4 for cell in CELLS}
        assert all({present(signs[v][k],b)[1]for u,b in row if u==k}==set('DR')for k in ids)
        assert all({present(signs[v][k],b)[0]for u,b in row if u==k}==set('FL')for k in ids)
        assert len(exposure)==len(ids)
        fee=t.batchcost([table[k]for k in step])
        assert fee['inp']==sum(lens[sel[k]['key']]for k in ids)
        plans.append(step);tags.append(tags0);assist.append(sorted(exposure))
        labels.append(y);sizes.append(fee['inp']);fees.append(fee);summaries.append(dict(counts))
        stock.append([bags[sel[k]['key']]for k in ids])
    bank,_,fresh,mem=state(a.order,i)
    assert sum(map(len,plans))==2*len(sel)
    picks={k:table[k]for row in plans for k in row}
    z=dict(stage=i+1,n=2*len(sel),new=2*len(fresh),old=2*(len(sel)-len(fresh)),steps=len(plans),
           inputs=sum(sizes),outputs=sum(x['out']for x in fees),padded=sum(x['padded']for x in fees),
           targets=hx(labels),sizes=hx(sizes),schedule=hx(tags),multiset=hx(stock),examples=hx(assist),
           displays=hx(summaries),registry=hx(bank),memory=hx(mem),capacity=len(mem),
           assignment=hx(signs[v]),plan=hx(plans),tensors=hx(picks))
    return picks,plans,z
@functools.lru_cache(14)
def questions(o,i):
    msgs={};routes={};near={}
    bank,_,_,mem=state(o,i)
    for x in old.roster(o,i):
        k=x['key'];neigh=rank(x,mem);near[k]=[u['key']for u in neigh]
        links={}
        for v,q in messages(x,bank,neigh).items():
            h=hx(q)
            assert msgs.setdefault(h,q)==q
            links[v]=h
        routes[k]=links
    assert len(routes)==len(near)and len(msgs)==4*len(routes)
    return msgs,routes,near
def test(m,o,tok):
    cert=pins(m,o);bill={z:[]for z in ALL};reads=[]
    for i in range(8):
        token=encode(tok,o,i)
        check={}
        for v in ALL:
            a=config(m,o,v)
            data,steps,b=prepare(a,i,token);bill[v].append(b)
            for k,x in b.items():
                if i==0 or k not in ('assignment','plan','tensors','padded'):assert check.setdefault(k,x)==x
        assert bill['X'][i]==bill['P'][i]and bill['Y'][i]==bill['Q'][i]
        if i:
            msgs,links,near=questions(o,i)
            oldmsgs,oldlinks,oldnear=old.questions(o,i)
            assert oldnear==near and set(links)==set(oldlinks)
            for k,v in oldlinks.items():assert links[k]['LD']==v['F']and links[k]['LR']==v['L']
            assert all(msgs[k]==q for k,q in oldmsgs.items())
            packed=tok([gen.chat(tok,v)for v in msgs.values()],add_special_tokens=False).input_ids
            counts={k:len(x)for k,x in zip(msgs,packed,strict=True)}
            width=max(counts.values());assert width+a.cap<3950
            reads.append(dict(i=i,messages=hx(msgs),routes=hx(links),pairs=hx(near),tokens=hx(counts),
                 distinct=len(msgs),queries=len(links),maxin=width,inputs=sum(counts.values())))
        print('audit',m,o,i+1,b['n'],b['steps'],round(b['inputs']/1000,1),flush=True)
    assert cert==pins(m,o);tok.check()
    f=loc(m,o);f.parent.mkdir(parents=True,exist_ok=True)
    print('verified',m,o,put(f,dict(job=os.environ['SLURM_JOB_ID'],pins=cert,history=bill,questions=reads)),flush=True)
def main(m,orders):
    tr=panel.FixedSize(t.tokenizer(m))
    for o in orders:test(m,o,tr)
if __name__=='__main__':os.umask(0o077);main(*sys.argv[1:])
