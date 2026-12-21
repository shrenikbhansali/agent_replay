"""Next-service dialogues with the newly published signatures and the updated teaching archive."""
import sqlite3,os,sys,functools,itertools,collections,time
import call690 as prev
from call690 import ROOT,Path,hx,sha,put,load,src
from api689 import t,gen,panel,tokenize,NS,canonical,seq,released,state,rank,message,norm,history
OUT=ROOT/'results/program/763'
DOC=ROOT/'notes/763_pre.md'
VIEWS=('F','L')
KNOWN=('M','L')
FRESH=('B','P')
ARMS=KNOWN+FRESH
def config(m,o,v):
    assert v in ARMS and m in ('olmo7','olmo1')
    a=src.config(m,o,'M');a.style=a.policy=v
    return a
def path(m,o):return OUT/m/(o+'.json')
def pins(m,o):
    sig=prev.pins(src.config(m,o,'M'))
    for p in [Path(__file__),DOC,Path(prev.__file__),*(prev.dest(src.config(m,o,v))/'checked.json'for v in KNOWN)]:
        sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return sig
@functools.lru_cache(12)
def source(m,o,v):
    assert v in KNOWN
    a=src.config(m,o,v);read,z,ref=prev.access(a)
    assert all(z['adapters'])and len(read)==8
    return prev.folder(a,z['job']),read,z,ref
def permute(rows,near,i,epoch,b):
    n=len(rows);assert 1<=n<=8
    sig=[tuple(z['key']for z in pair)for pair in near]
    assert all(len(x)==2 for x in sig)
    queries=[norm(history(y))for y in rows]
    contexts=[{norm(history(z))for z in pair}for pair in near]
    dialogues=[{z['dialogue']for z in pair}for pair in near]
    def value(x,y):
        if rows[x]['dialogue']in dialogues[y]or queries[x]in contexts[y]:return -999
        return 10*int(sig[x]!=sig[y])+int(x!=y)
    order=sorted(range(n),key=lambda k:hx([11763,i,epoch,b,k]))
    costs=[[value(x,y)for y in range(n)]for x in range(n)]
    assert all(costs[j][j]==0 for j in range(n))
    @functools.lru_cache(None)
    def best(mask):
        x=mask.bit_count()
        if x==n:return 0,()
        top=-1;p=()
        for y in order:
            if mask&(1<<y)or costs[x][y]<0:continue
            score,solution=best(mask|(1<<y))
            if score>=0 and costs[x][y]+score>top:
                top=score+costs[x][y];p=(y,)+solution
        return top,p
    score,assignment=best(0);best.cache_clear()
    assert score>=0 and sorted(assignment)==list(range(n))
    return assignment
@functools.lru_cache(None)
def schedule(o,i):
    a=src.config('olmo7',o,'M')
    bank,seen,new,mem=state(o,i)
    selected,n=src.choose(a,i)
    choices={x['key']:rank(x,mem)for x in selected}
    info=[]
    for epoch in (0,1):
        ids=sorted(range(len(selected)),key=lambda j:hx([src.SEED,'schedule',epoch,i,j]))
        for b in range(0,len(ids),a.batch):
            js=ids[b:b+a.batch]
            items=[selected[j]for j in js]
            near=[choices[x['key']]for x in items]
            match=permute(items,near,i,epoch,b)
            grouping=[]
            for l,(j,x)in enumerate(zip(js,items,strict=True)):
                bit=(int(hx(['switch763',o,i,j])[:8],16)%2)^epoch
                group={'M':[],'L':near[l],'B':near[l]if bit else [],'P':near[match[l]]}
                assert all(k['dialogue']!=x['dialogue']and norm(history(x))!=norm(history(k))for p in group.values()for k in p)
                grouping.append((x,group))
            info.append(grouping)
    assert n in (0,len(new))and sum(map(len,info))==2*len(selected)
    return info
def prepare(tr,a,i):
    bank,seen,new,mem=state(a.order,i)
    schedule_rows=schedule(a.order,i)
    inputs={};pairs=[];tags=[];blocks=[];cost=collections.Counter()
    for b in schedule_rows:
        keys=[];items=[];positions=[]
        for x,g in b:
            near=g[a.policy]
            ids=[q['key']for q in near]
            k=hx([x['key'],ids]);keys.append(k);positions.append(x['key']);items.append(ids)
            if k not in inputs:inputs[k]=k,message(x,bank,near),canonical(x)
            tag='new_'if x['at']==i else'old_'
            cost[tag+'total']+=1
            if near:
                cost[tag+'show']+=1
                cost[tag+'move']+=int(ids!=[z['key']for z in g['L']])
                cost[tag+'method']+=int(any(r['method']==x['method']for r in near))
                cost[tag+'copy']+=int(any(canonical(r)==canonical(x)for r in near))
        pairs.append(keys);tags.append(positions);blocks.append(sorted(items))
    rows={x[0]:x for x in tokenize(tr,list(inputs.values()))}
    assert all(0<len(x[2])<=a.cap and len(x[1])+a.cap<3950 for x in rows.values())
    fees=[t.batchcost([rows[u]for u in g])for g in pairs]
    counts={f+q:cost[f+q]for f in ('new_','old_')for q in ('total','show','move','method','copy')}
    budget=dict(**counts,stage=i+1,policy=a.policy,n=sum(map(len,tags)),steps=len(pairs),distinct=len(inputs),
        inputs=sum(x['inp']for x in fees),outputs=sum(x['out']for x in fees),padded=sum(x['padded']for x in fees),
        maxin=max(len(x[1])for x in rows.values()),maxout=max(len(x[2])for x in rows.values()),sizes=hx([x['inp']for x in fees]),
        memory=hx(mem),capacity=len(mem),registry=hx(bank),schedule=hx(tags),tensors=hx(rows),prompts=hx(inputs),
        targets=hx([[rows[u][2]for u in g]for g in pairs]),plan=hx(pairs),demonstrations=hx(blocks))
    if a.policy=='B':assert 2*(counts['new_show']+counts['old_show'])==budget['n']
    return rows,pairs,budget
@functools.lru_cache(64)
def roster(o,i):
    assert 1<=i<8
    q=sum([released(s,'public')for s in seq(o)[:i+1]],[])
    assert all(set(x)=={'key','text','dialogue','turn','first'}for x in q)
    assert len(q)==len({x['key']for x in q})
    assert not {x['dialogue']for x in q}&{z['dialogue']for z in state(o,i)[1]}
    return sorted(q,key=lambda x:hx(['read763',x['key']]))
@functools.lru_cache(50)
def questions(o,i):
    bank,seen,new,mem=state(o,i)
    routes={};messages={};pairs={}
    for x in roster(o,i):
        k=x['key'];near=rank(x,mem);pairs[k]=[z['key']for z in near]
        lines=routes[k]={}
        for u in VIEWS:
            text=message(x,bank,near if u=='L'else[])
            key=hx(text)
            assert messages.setdefault(key,text)==text
            lines[u]=key
    return messages,routes,pairs
def validate(m,o,tr):
    p=path(m,o);assert not p.exists()
    stamp=pins(m,o);studies={v:[]for v in ARMS};asks=[];files={}
    for v in KNOWN:files[v]=source(m,o,v)[3]
    for i in range(8):
        table={}
        for v in ARMS:
            a=config(m,o,v)
            data,steps,bill=prepare(tr,a,i)
            if v in KNOWN:
                old,order,meta=src.practice(tr,src.config(m,o,v),i)
                assert meta==source(m,o,v)[2]['bills'][i]['train']
                for f in ('inputs','outputs','padded','schedule','registry','steps'):assert meta[f]==bill[f],(v,f)
                assert all(data[x][1:]==old[y][1:] for g,b in zip(steps,order,strict=True)for x,y in zip(g,b,strict=True))
            studies[v].append(bill);table[v]=bill
        for k in ('targets','schedule','memory','registry','steps','outputs','n'):
            assert len({z[k]for z in table.values()})==1,k
        for k in ('sizes','demonstrations','inputs'):assert table['L'][k]==table['P'][k],(k,i)
        if i:
            msgs,routes,near=questions(o,i)
            for v,w in zip(KNOWN,VIEWS,strict=True):
                existing=source(m,o,v)[1][i]
                for k,q in existing['routes'].items():
                    assert routes[k][w]==q['prompt']and (w=='F'or near[k]==q['examples'])
            tokens={k:len(gen.prepare(tr,x))for k,x in msgs.items()}
            assert max(tokens.values())+src.CAP<3950
            asks.append(dict(i=i,messages=hx(msgs),routes=hx(routes),pairs=hx(near),tokens=hx(tokens),distinct=len(msgs),
                             queries=len(routes),maxin=max(tokens.values()),inputs=sum(tokens.values())))
    assert len(asks)==7 and asks[-1]['queries']==520
    assert pins(m,o)==stamp
    return dict(job=os.environ['SLURM_JOB_ID'],sources=files,model=m,order=o,history=studies,questions=asks,pins=stamp)
def main(m,orders):
    tic=time.monotonic();tr=panel.FixedSize(t.tokenizer(m));allproposals={}
    for s in orders:
        proposal=validate(m,s,tr);allproposals[s]=proposal
        print('checked',m,s,sum(x['queries']for x in proposal['questions']),max(x['maxin']for x in proposal['questions']),
               sum(x['old_move']for x in proposal['history']['P']),round(time.monotonic()-tic,1),flush=True)
    tr.check()
    for s,c in allproposals.items():assert not path(m,s).exists();print('verified',put(path(m,s),c),flush=True)
if __name__=='__main__':
    os.umask(0o077);main(*sys.argv[1:])
