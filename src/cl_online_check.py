"""Independent oracle audit of all rehearsal choices. Training needs no raw truth except oracle."""
from cl_online import *
from cl_calendar import base
from cl_delta import data,default,DSETS,SEEDS,wording
from cl_delta_report import save,grouped,DEST
from itertools import product
import numpy as np

def proof():
    # With a known ordinary action, enumerate hidden keys plus nonmember on a small universe.
    # A live event on a subset suffices. Equal-valued entries and absent targets are possible.
    names=('alpha','beta','gamma')
    boards=[{k:v for k,v in zip(names,q) if v!=-1}for q in product((-1,0,1,2),repeat=3)]
    y=0;n=0;pred=0
    for a,b,z,v in product(boards,boards,range(3),range(3)):
        events=[(0,{},'live',y),(1,a,'live',z),(2,b,'live',v)]
        may={s for s in (*names,None)if a.get(s,y)==z and b.get(s,y)==v}
        t=infer(events)
        if not may or (z,v)==(y,y):
            assert not t
            continue
        assert t[0]==y and t[1]==0 and set(t[-1])==may and t[2]==(1 if z!=y else 2)
        for c in boards:
            possible={c.get(s,y)for s in may};claim={w for w in (1,2) if all(c.get(k)==w for k in t[-1])}
            assert (possible if len(possible)==1 and y not in possible else set())==claim
            pred+=len(claim)
        n+=1
    print('enumerated',n,'informative logs',n*len(boards),'hypotheses',pred,'entailed changes')
    assert not infer([(0,{'q':1},'live',1)])
    assert not infer([(0,{},'live',0),(1,{},'review',1),(2,{'q':2},'live',2)])
    assert not infer([(0,{},'live',0),(1,{'r':2},'live',2),(2,{'r':2},'live',0)])
    assert infer([(0,{'r':2},'live',2),(1,{'r':2},'review',1)])==(1,1,0,('r',))

def inspect(ds,s,sc,design):
    refs={x[0]:x for x in data(ds,s,'new','train')}
    records=[];seen=defaultdict(list)
    for method in ARMS:
        full,steps,rows=assemble(ds,s,sc,method,design,True)
        codes=[]
        unique=set();marked=set()
        catalog=defaultdict(lambda:defaultdict(set))
        past=[r for j,r in enumerate(rows)if j%(2*B)<B]
        for t,d in enumerate(steps):
            j=(2*B+EXTRA)*t
            assert full[j:j+2*B]==rows[t*2*B:(t+1)*2*B]
            assert d['step']==t and d['past']==t*B
            current=full[j+2*B:j+2*B+EXTRA]
            for r in past[B*max(0,t-1):B*t]:
                pre,g,n,v,x,m,suf=parse(r[0])
                for h,w in zip(n,v):catalog[g][h].add(w)
            if not t:
                assert current==rows[B:B+2];continue
            ok=[]
            for p,(text,y,i,role,k)in enumerate(current):
                assert i<t*B
                src=past[i];uid=src[2];ref=refs[uid]
                key=wording(ref[2]['labels'][ref[3]])
                pre,g,names,vals,x,mode,suf=parse(text)
                assert role==mode and x==ref[1]and g==uid.split('-')[0]+' '+str(ref[2]['group'])
                if k=='repeated':assert (text,y,role)==(src[0],src[1],src[3])
                w=default(ref)
                gold=w if mode=='review'else dict(zip(names,vals)).get(key,w)
                ok.append(gold==y)
                if 'keys'in d and d['witness']==i:
                    options=d['keys']
                    assert 1<=len(options)<=4
                    marked.add((g,x))
                    if k=='hypothetical':
                        assert len(names)==4 and set(options)<=set(names) and y!=d['default']
                        for a,z in zip(names,vals):
                            if a in options:
                                if method!='single'or d['guess']==a:assert z==y
                            else:assert z in catalog[g][a]
                        unique.add(text)
            if 'keys'in d:
                i=d['witness'];j=d['proof']
                assert j<t*B and i<t*B and past[j][1]==d['default']!=past[i][1]
                assert past[i][3]=='live'
                if method=='entailed':seen[t]=[i,j,current,d['keys']]
                else:
                    b,c,main,options=seen[t]
                    assert [i,j,d['keys']]==[b,c,options]
                    if method=='literal':assert current[0][0]==past[i][0]
                    if method=='evidence':assert current[0][0]==past[j][0]and current[1][0]==past[i][0]
                    if method=='unpaired':assert current[0]==main[0]and current[1][3]=='review'
                    if method=='single':
                        for l in (0,1):
                            a=parse(current[l][0]);b0=parse(main[l][0])
                            assert a[:3]==b0[:3]and a[4:]==b0[4:] and current[l][1:]==main[l][1:]
            codes.append([*ok,len(d.get('keys',[])),d['type']not in('resample','start')])
        q=np.array(codes)
        sel=q[:,3]>0
        def mean(v):return float(v.mean())if v.size else -1.
        records.append(dict(ds=ds,seed=s,sched=sc,method=method,hash=fp(full),evidence=fp(steps),
             final=steps[-1]['eligible'],sampled=len(marked),unique=len(unique),used=sel.sum(),
             correct=mean(q[:,:2]),correct_live=mean(q[sel,0]),correct_second=mean(q[sel,1]),
             ambiguous=mean((q[sel,2]>1)),width=mean(q[sel,2]),noise=int((1-q[:,:2]).sum()),
             **{'q'+str(i):steps[N*i//4-1]['eligible']for i in range(1,5)}))
        if method=='entailed':
            print(ds,s,sc,'eligible',records[-1]['final'],'used',sel.sum(),'correct',mean(q[sel,0]),'ambiguous',mean(q[sel,2]>1))
    return records
def main():
    proof()
    records=[]
    for ds,s in product(DSETS,SEEDS):
        design=base(ds,s)
        for sc in BLOCKED:records+=inspect(ds,s,sc,design)
        save(DEST/'online_check.csv',records)
    m=list(grouped(records,['ds','method'],list(records[0])[6:],True))
    save(DEST/'online_check_means.csv',m)
    for x in m:
        print(x['ds'],x['method'],*(round(x[k],4)for k in ('final','sampled','unique','used','correct_live','correct_second','ambiguous','noise')))
    assert len(records)==192
if __name__=='__main__':main()
