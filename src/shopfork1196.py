"""Action exchanges in complete shopping histories. Every alternative was executed and successful."""
import sqlite3,sys,os,random
from pathlib import Path
import shopnext1191 as s
from shopnext1191 import o,l,b,w,hx,ROOT,sha,load
from bxproof import freeze
OUT=ROOT/'results/program/1196'
PLAN=ROOT/'notes/1196_pre.md'
INDEX=OUT/'inventory.json'
NODES={'o37':'7928114','qwen3':'7928289'}
original=s.dataset
older=s.pins
def sources():
    return {**o.pins(),**{str(p.relative_to(ROOT)):sha(p)for p in
          [PLAN,Path(__file__),Path(s.__file__),*[o.OUT/j/'checked.json'for j in NODES.values()]]}}
def pins(m,node):
    root=s.OUT
    try:
        s.OUT=o.OUT
        baseline=older(m,node)
    finally:s.OUT=root
    return {**baseline,**sources(),str(INDEX.relative_to(ROOT)):sha(INDEX)}
def aligned(node,donor,view):
    assert node==NODES[donor]
    logs=[o.read_folder(node,donor,z,view)for z in ('I','A')]
    common=o.common(*logs)
    candidates=[];shared=0
    for j,(x,y)in enumerate(zip(*common,strict=True)):
        assert x['id']==y['id']and x['goal']==y['goal']
        for k,(fx,fy)in enumerate(zip(*(s.schedule(z,'common')for z in (x,y)),strict=True)):
            if fx!=fy or x['cmds'][:fx]!=y['cmds'][:fy]or x['views'][:fx+1]!=y['views'][:fy+1]:continue
            shared+=1
            a,c=x['cmds'][fx],y['cmds'][fy]
            if a==c:continue
            assert x['legal'][fx]and y['legal'][fy]
            first,second=[b.observation(z['goal'],z['cmds'][:fx],z['views'][:fx+1])for z in (x,y)]
            assert first==second and all(b.present(first,v)==b.present(second,v)for v in (True,False))
            sug=first['suggestion'];hit=[bool(sug and w.click(sug)==q.lower())for q in (a,c)]
            assert sum(hit)<=1
            candidates.append(dict(index=10*j+k,order=j,step=fx,offered=bool(sug),either=any(hit),
                          search=all(q.lower().startswith('search[')for q in (a,c)),I=hit[0],A=hit[1]))
    return candidates,len(common[0])*10,shared
def select(rows,change):
    use={'agreement':lambda x:x['either'],'all':lambda x:True,'other':lambda x:not x['either'],
         'absent':lambda x:not x['offered']}[change]
    return [x for x in rows if use(x)]
def inventory():
    stats={}
    for m,j in NODES.items():
        for view in ('cue','none'):
            table,n,shared=aligned(j,m,view)
            splits={}
            for change in ('agreement','all','other','absent'):
                rows=select(table,change)
                splits[change]=dict(slots=len(rows),games=len(set(x['order']for x in rows)),
                      decisions=len(set((x['order'],x['step'])for x in rows)),hash=hx([x['index']for x in rows]),
                      **{k:sum(v[k]for v in rows)for k in ('offered','I','A','search')})
            stats[m+'/'+view]=dict(n=n,shared=shared,sets=splits)
            print(m,view,n,shared,*[r['slots']for r in splits.values()],splits['agreement'],flush=True)
    freeze(INDEX,dict(job=os.environ['SLURM_JOB_ID'],sources=sources(),panels=stats))
def changed(tk,node,donor,arm,view,subset,mode,seed,change):
    assert subset=='common'and mode in ('none','cue')
    inv=load(INDEX)
    assert inv['sources']==sources()
    reference,meta=original(tk,node,donor,arm,view,subset,mode,seed)
    data=[s.examples(node,donor,z,view,subset,mode,seed)for z in ('I','A')]
    if arm=='A':data.reverse()
    (ids,states,show,stats),(other,alt,_,_)=data
    candidates,n,shared=aligned(node,donor,view)
    chosen=select(candidates,change)
    z=inv['panels'][donor+'/'+view]
    assert n==z['n']and shared==z['shared']and n==len(ids)
    indices=[x['index']for x in chosen]
    assert hx(indices)==z['sets'][change]['hash']and indices
    selected=set()
    for i in indices:
        k,y,j=ids[i]
        assert k==other[i][0]and y!=other[i][1]and j==other[i][2]and states[i]==alt[i]
        ids[i]=other[i];selected.add(k)
    assert len(selected)==len(indices)
    msgs,_=b.prepare(tk,states,show);order=list(range(n));random.Random(seed).shuffle(order)
    steps=[[(ids[i][0],msgs[i],ids[i][1],1.)for i in order[j:j+8]]for j in range(0,n,8)]
    xs=l.tokenize(tk,steps)
    for old,new in zip(reference,xs,strict=True):
        for (k,p,y,v),(key,q,t,wgt)in zip(old,new,strict=True):
            assert (k,p,v)==(key,q,wgt)and (t!=y)==(k in selected)
    sizes=[len(y)for batch in xs for _,_,y,_ in batch]
    shift=sum(int(z['A'])-int(z['I'])for z in chosen)*(1 if arm=='I'else -1)
    return xs,dict(meta,original=meta,inputs=hx(xs),labels=hx([ids[i]for i in order]),matches=meta['matches']+shift,
                        count=len(indices),positions=hx(indices),edit=change,stats=l.summarize(xs),
                        max_answer=max(sizes),above_cap=sum(v>b.OUTPUT for v in sizes))
def run(args,job,check):
    *base,change=args
    s.pins=pins;s.OUT=OUT
    s.dataset=lambda *a:changed(*a,change)
    s.run(base,job,check)
if __name__=='__main__':
    os.umask(0o077)
    op=sys.argv[1]
    if op=='inventory':inventory()
    elif op=='run':run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
    elif op=='check':run(sys.argv[3:],sys.argv[2],True)
    else:raise ValueError(op)
