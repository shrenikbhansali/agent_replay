"""Block release with identical training opportunities. No reward from any deployment panel."""
import sqlite3,sys,os,collections,time
import mark550 as prediction
import govern553 as grow
from mark550 import ROOT,Path,sha,hx,put,load,json,source as src,core,t,tokenize,parser
from govern553 import memory,c
DOC=ROOT/'notes/555_pre.md'
OUT=ROOT/'results/program/555'
DS=tuple(src.frame.SHAPE)
MAX=256
SIZE=96
BASIC=core.describe
def files(m):
    paths=[*prediction.files(m),DOC,Path(__file__),grow.NOTE,ROOT/'src/govern553.py',ROOT/'src/case543.py',memory.NOTE]
    assert len(paths)==len({p.name for p in paths})
    return paths
def pins(m):return {p.name:sha(p)for p in files(m)}
def select(d,available,draw):
    return sorted(available,key=lambda v:hx(['555/retain',draw,d,*v]))[:MAX]
def targets(rows):
    return [(g['case'],j)for g in rows if g['approved']for j,r in enumerate(g['steps'])if r['legal']]
def approved(rows):return[g for g in rows if g['approved']]
def index(rows):
    ix={r['case']:r for r in rows};assert len(ix)==len(rows)
    return ix
def stagepath(m,draw,order):return OUT/m/('bank'+draw)/order
def memory_keys(mem):return [r['case']for r in mem]
class Without(memory.Memory):
    """Mask all steps from the source episode before the five-neighbor cutoff."""
    omit=None
    def take(self,order):
        return super().take(i for i in order if self.rows[i][0]!=self.omit)
def warm(d):
    rows,doc=t.archive(d)
    assert len(rows)==len(index(rows))
    return rows,doc['program']
def fallback(program,s):
    r=grow.act(program,s)
    return r if r is not None else s['sel'].get('case/both/8')
def init(d,draw):
    rows,program=warm(d)
    return rows,program,select(d,targets(rows),draw),rows[-SIZE:]
def packet(d,prior,examples,buf,mem,draw,tr,detail=False):
    begin=time.monotonic()
    given=memory_keys(mem);lookup={k:i for i,k in enumerate(given)}
    assert len(given)==len(lookup)<=SIZE
    allgames=index(prior+examples)
    assert set(given)<=set(index(prior)) and set(buf)<=set(targets(prior))
    new=targets(examples)
    combined=buf+new
    assert len(set(combined))==len(combined)>0 and len(buf)<=MAX
    queries=collections.defaultdict(set)
    keys=sorted(combined)
    for u,j in keys:queries[u].add(j)
    rank=Without(d,mem)
    records=[];prompts=[]
    phases=set(buf);old={k for k,j in buf}
    for i,(case,chosen)in enumerate(queries.items()):
        g=allgames[case];past=[];q=g['goal']
        rank.omit=lookup.get(case)
        if rank.omit is not None:assert case in old
        for j,v in enumerate(g['steps']):
            cmd=v['cmd'];x=core.state(v['obs'],v['menu'],0,False)
            if j in chosen:
                assert g['approved']and v['legal']and core.legal(d,q,x,past,cmd)
                base=BASIC(d,q,x,past)
                obs=v['obs'];desc=grow.extend(rank,q,obs,past,base)
                guards,sel,actions=desc
                if rank.omit is not None and (detail or j==min(chosen)):
                    order=rank.rank(q,obs,past,base)
                    assert all(rank.rows[l][0]!=rank.omit for l in order)
                assert set(sel.values())<=set(actions)
                msg=t.question(tr,d,q,obs,v['menu'],past)
                k=hx([case,j]);isold=int((case,j)in phases)
                assert isold==int(case in old)
                prompts.append((k,msg,cmd))
                records.append(dict(id=k,case=case,i=i,j=j,prior=isold,domain=d,target=cmd,guard=sorted(guards),sel=sel))
            past.append(dict(obs=v['obs'],menu=v['menu'],cmd=cmd))
    assert [(r['case'],r['j'])for r in records]==keys
    code=tokenize(tr,prompts)
    assert [e[0]for e in code]==[v['id']for v in records]
    nextbuf=select(d,combined,draw)
    # A separate check of the streaming top-k equivalence.
    full=select(d,targets(prior+examples),draw)
    assert nextbuf==full and len(nextbuf)==min(MAX,len(targets(prior+examples)))
    after=(mem+approved(examples))[-SIZE:]
    assert after==(prior+approved(examples))[-SIZE:]
    c0=c.programs(grow.seq(records,False),len(queries))
    memrules=c.programs(grow.seq(records),len(queries))
    zero=grow.fit(grow.packed(grow.seq(records),len(queries)),0)
    info=dict(d=d,requests=len(examples),successful=len(approved(examples)),
        success_steps=sum(len(g['steps'])for g in approved(examples)),eligible=len(new),
        old=len(buf),old_games=len(old),excluded_self=len(set(given)&old),
        before=given,after=memory_keys(after),retained=nextbuf,
        origin=hx(examples),initial=hx(mem),final=hx(after),memory_bytes=len(json.dumps(after,ensure_ascii=False,separators=(',',':')).encode()),
        reservoir=hx(buf),records=hx(records),tokens=hx(code),prompts=hx(prompts))
    for part in (0,1):
        nums=[(len(x),len(y))for v,(_,x,y)in zip(records,code)if v['prior']==part]
        info['training'if part==0 else'replay']=dict(count=len(nums),x=sum(a for a,b in nums),y=sum(b for a,b in nums))
    assert info['training']['count']==len(new)and info['replay']['count']==len(buf)
    obj=dict(info=info,rows=records,xy=code,programs=dict(H=c0,L=memrules,Q=zero))
    return obj,nextbuf,after
def verify_source(m,draw,order):
    parser.prepare()
    path=stagepath(m,draw,order);d=load(path/'lock.json')
    assert d['pins']==pins(m)and d['order']==order and d['draw']==draw and d['m']==m
    for key in DS:assert d['sources'][key]==sha(src.folder(key,'T','I')/'verified.json')
    return d
def obtain(m,draw,order,stage):
    assert type(stage)==int and 1<=stage<=6
    receipt=verify_source(m,draw,order)
    path=stagepath(m,draw,order)/('block'+str(stage)+'.json')
    assert sha(path)==receipt['blocks'][stage-1]
    block=load(path)
    for d,x in block.items():
        q=x['info']
        assert hx(x['rows'])==q['records']and hx(x['xy'])==q['tokens']
        assert q==receipt['index'][stage-1][d]and d==q['d']
        assert len(x['rows'])==len(x['xy'])==q['old']+q['eligible']
        assert [r['id']for r in x['rows']]==[k for k,x,y in x['xy']]
    assert set(block)==set(DS)
    return block
def build(m,draw,order):
    parser.prepare();job=os.environ['SLURM_JOB_ID'];start=time.monotonic()
    assert m in t.NAMES and draw.isdecimal() and order in ('I','B','R')
    hashes=pins(m)
    tr=t.tokenizer(m)
    facts={};streams={};past={};buf={};mem={};program={}
    path=stagepath(m,draw,order);path.mkdir(exist_ok=False,parents=True)
    blocks=[];details=[]
    for d in DS:
        facts[d]=sha(src.folder(d,'T','I')/'verified.json')
        streams[d]=index(src.history(d))
        past[d],program[d],buf[d],mem[d]=init(d,draw)
        assert set(streams[d])==set(map(hx,src.frame.requests(d,order)))
        assert not set(streams[d])&set(index(past[d]))
    for stage in range(1,7):
        block={};infos={}
        for d in DS:
            cases=[streams[d][hx(k)]for k in src.frame.requests(d,order,stage)]
            out,buf[d],mem[d]=packet(d,past[d],cases,buf[d],mem[d],draw,tr,True)
            past[d]=past[d]+approved(cases)
            block[d]=out;infos[d]=x=out['info']
            print('packet',order,stage,d,x['eligible'],x['old'],x['excluded_self'],len(x['after']),round(time.monotonic()-start,1),flush=True)
        blocks.append(put(path/('block'+str(stage)+'.json'),block));details.append(infos)
    assert sum(x[d]['requests']for x in details for d in DS)==2400
    assert sum(x[d]['eligible']for x in details for d in DS)==9727-36
    assert pins(m)==hashes
    lock=put(path/'lock.json',dict(job=job,pins=hashes,sources=facts,m=m,draw=draw,order=order,blocks=blocks,
             index=details,initial=program,seconds=time.monotonic()-start))
    for i in range(1,7):obtain(m,draw,order,i)
    print('done',lock)
if __name__=='__main__':
    os.umask(0o077);build(*sys.argv[1:])
