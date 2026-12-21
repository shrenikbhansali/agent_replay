"""Ordered operation lists that compare a proposal with the actor it will override."""
import sqlite3,sys,os,time,math,collections
import case543 as memory
import collect548 as ext
from case543 import ROOT,Path,sha,put,hx,c,load,practice
from timeline547 import SHAPE
NOTE=ROOT/'notes/553_pre.md'
OUT=ROOT/'results/program/553'
def extend(mem,q,obs,past,desc):
    """No future or target argument. A form of binding with or without a vote cutoff."""
    g,s,a=desc
    order=mem.rank(q,obs,past,desc);extra={}
    for v in ('both','raw'):
        pred=mem.vote(order,desc,v);cmd=pred['action']
        if cmd is None:continue
        assert cmd in a
        name='case/'+v
        for cut in (0,6,8,10):
            if pred['conf']>=cut/10 and (cut<8 or pred['support']>=3):
                extra[name+'/'+str(cut)]=cmd
    assert not set(s)&set(extra)
    return (g,{**s,**extra},a)
def stamp(d,cases,bank,offset):
    assert not {x['case']for x in cases}&{y['case']for y in bank}
    mem=memory.Memory(d,bank)
    out=[]
    for i,j,(q,obs,past,desc),cmd in memory.prior(d,cases):
        g,s,a=extend(mem,q,obs,past,desc)
        out.append(dict(i=i+offset,j=j,id=hx([cases[i]['case'],j]),guard=sorted(g),sel=s,target=cmd))
    return out
def seq(data,using=True):
    result=[]
    for r in data:
        s=r['sel']if using else{k:v for k,v in r['sel'].items()if not k.startswith('case/')}
        result.append((r['i'],r['j'],r['guard'],s,None,r['target'],None))
    return result
def packed(cases,n):
    # Reserve one 64-bit word per trajectory. Only observable proposals enter the candidates.
    g=collections.defaultdict(int);s=collections.defaultdict(int);h=collections.defaultdict(int)
    allbits=0;start=sum(1<<(c.STRIDE*i)for i in range(n))
    for i,j,guards,sel,_,cmd,_ in cases:
        assert 0<=i<n and 0<=j<c.STRIDE
        b=1<<(c.STRIDE*i+j);assert not allbits&b
        allbits|=b
        for u in guards:g[u]|=b
        for v,a in sel.items():
            s[v]|=b
            if a==cmd:h[v]|=b
    table={}
    for u,mask in g.items():
        if mask.bit_count()<6:continue
        for v,ok in h.items():
            good=mask&ok
            if good.bit_count()<6:continue
            key=(mask&s[v],good)
            if key not in table or c.complexity((u,v))<c.complexity(table[key]):table[key]=(u,v)
    return start,allbits,[(f,p,u,v,c.complexity((u,v)))for(f,p),(u,v)in table.items()]
def maskof(cases,correct):
    assert len(cases)==len(correct)and set(correct)<={0,1}
    return sum(1<<(c.STRIDE*i+j)for (i,j,*_),b in zip(cases,correct)if b)
def fit(table,w,bonus=.03,limit=48):
    start,left,hypotheses=table
    assert not w&~left
    rules=[]
    for _ in range(limit):
        best=None;pick=None
        for area,ok,u,v,complexity in hypotheses:
            hit=left&area;n=hit.bit_count()
            if n<6:continue
            good=left&ok
            if 4*good.bit_count()<3*n:continue
            support=c.episodes(hit,start).bit_count()
            if support<6:continue
            recover=(good&~w).bit_count()
            lose=(hit&w&~good).bit_count()
            value=recover-1.5*lose-math.sqrt(recover+lose)+bonus*n
            if value<=0:continue
            criterion=(-value,*complexity)
            if best is None or criterion<best:
                best=criterion
                pick=hit,dict(guard=u,selector=v,support=support,covers=n,fix=recover,lost=lose,value=value)
        if pick is None:break
        covered,rule=pick;rules.append(rule);left^=covered
    return rules
def act(rulelist,row):
    p=c.propose(rulelist,(row['guard'],row['sel'],None))
    return None if p is None else p['action']
def verify_fit(rules,data,correct):
    tab=[collections.Counter()for _ in rules]
    for r,w in zip(data,correct):
        p=c.propose(rules,(r['guard'],r['sel'],None))
        if p is None:continue
        x=tab[p['index']];ok=p['action']==r['target']
        x.update(dict(covers=1,fix=int(ok and not w),lost=int(not ok and w)))
    for x,r in zip(tab,rules):
        assert all(r[k]==x[k]for k in ('covers','fix','lost'))
def pins():
    fs=[Path(__file__),NOTE,ROOT/'src/case543.py',ROOT/'src/induce534.py',ROOT/'src/collect548.py',ext.frame.FILE]
    return {str(p.relative_to(ROOT)):sha(p)for p in fs}
def build():
    tic=time.monotonic();meta={};OUT.mkdir(exist_ok=False,parents=True)
    for d,(width,unused)in SHAPE.items():
        previous,doc=practice.archive(d)
        train=ext.history(d);data=[];before=0;versions=[]
        assert len(train)==6*width
        for i in range(6):
            rows=[g for g in train[i*width:(i+1)*width]if g['approved']]
            old=previous[-96:]
            versions.append(dict(keys=hx([e['case']for e in old]),n=len(old),attempts=width,eligible=len(rows)))
            fresh=stamp(d,rows,old,before)
            for r in fresh:r['stage']=i+1
            data.extend(fresh);previous.extend(rows);before+=len(rows)
        assert len({x['id']for x in data})==len(data)
        meta[d]=dict(rows=put(OUT/(d+'.json'),data),life=versions,data=hx(train),prior=doc['data'])
        print('checked',d,before,len(data),round(time.monotonic()-tic,1),flush=True)
    print('done',put(OUT/'audit.json',dict(pins=pins(),sources=meta,job=os.environ['SLURM_JOB_ID'])))
def fetch(d):
    z=load(OUT/'audit.json')
    assert z['pins']==pins()
    filename=OUT/(d+'.json')
    assert sha(filename)==z['sources'][d]['rows']
    return load(filename)
if __name__=='__main__':
    os.umask(0o077);build()
