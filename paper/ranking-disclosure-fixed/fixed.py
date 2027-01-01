"""Verify a fixed-row IFEval counterexample directly on the two pinned PPE files.
No score fitting, model access, resampling or external solver. Uses the archive's
published slot identities, including exactly the census exclusion of error rows.
"""
from collections import Counter,deque
from pathlib import Path
from fractions import Fraction as Q
from zipfile import ZipFile
from math import comb,isfinite
import json,sys
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'rank2/verify_gpqa.py').exists())
sys.path.insert(0,str(ROOT))
from rank2.verify_gpqa import pinned
from rank2.verify_joint import freeze
from rank2.verify_sixteen import word
from rank2.check_gaps import records,curve

# One signed difference in numbers of passing answers by rank.
D=(0,31,-69,-7,28,33,22,8,-3,-11,-15,-16,-15,-12,-8,-4,-1,2,5,7,8,9,9,8,7,5,3,0,-1,-5,-8,-10)
GRID=(2,4,8,16,32)

def read(store,p):
    pinned(store)
    board=json.loads((store/'board.json').read_bytes())['ifeval_best_of_k']
    files=sorted(k for k in board if k.endswith('.json') and Path(k).stem!='NaiveVerbosityModel')
    assert [Path(k).stem for k in files]==p['models']
    cols=[];design=None;errors=set();texts=None
    with ZipFile(store/'data.zip') as z:
        for file in files:
            a=json.loads(z.read(file))
            a.sort(key=lambda x:(x['question_id'],x['model_name']))
            b=[(r['question_id'],r['model_name'],r['scores'],r['sampled_conflict_pairs']) for r in a]
            if design is None: design=b
            assert len(set(t[:2] for t in b))==len(b)==512 and b==design
            if 'response_1' in a[0]:
                tx=[(r['prompt'],[r[f'response_{i}'] for i in range(1,33)]) for r in a]
                assert texts is None or texts==tx
                texts=tx
            col=[[r[f'score_{i}'] for i in range(1,33)] for r in a]
            errors.update(i for i,row in enumerate(col) if '$ERROR$' in row)
            cols.append(col)
    panel=[(r[2],r[3],s) for r,s in zip(design,zip(*cols,strict=True),strict=True)]
    locks,info=freeze(panel,texts,errors)
    assert len(errors)==2
    panel=[(*row,locks[i]) for i,row in enumerate(panel) if i not in errors]
    assert len(panel)==p['n']==510
    assert all(isfinite(x) for _,_,s,_ in panel for a in s for x in a)
    assert [sum(sum(y)==i for y,*_ in panel) for i in range(33)]==p['class_counts']
    return panel

def swaps(panel,j,z):
    # Integral transportation on a layered graph. A unit goes from a rank
    # losing a pass through one row to a rank gaining a pass.
    g={}
    def edge(i,k,n=1):
        g.setdefault(i,{})[k]=n
        g.setdefault(k,{})[i]=0
    for i,x in enumerate(z):
        if x<0:edge('a',('neg',i),-x)
        if x>0:edge(('pos',i),'b',x)
    for r,(y,_,scores,locked) in enumerate(panel):
        a=scores[j]; c=Counter(a)
        edge(('in',r),('out',r))
        for i,k in enumerate(sorted(range(32),key=a.__getitem__,reverse=True)):
            if k in locked or c[a[k]]!=1:continue
            if z[i]<0 and y[k]:edge(('neg',i),('in',r))
            if z[i]>0 and not y[k]:edge(('out',r),('pos',i))
    flow=0
    while True:
        prev={'a':None};q=deque(['a'])
        while q and 'b' not in prev:
            u=q.popleft()
            for v,c in g[u].items():
                if c and v not in prev:prev[v]=u;q.append(v)
        if 'b' not in prev:break
        v='b'
        while v!='a':
            u=prev[v];g[u][v]-=1;g[v][u]+=1;v=u
        flow+=1
    assert flow==sum(max(0,x) for x in z),(j,flow)
    out={}
    for r in range(len(panel)):
        if not g['out',r]['in',r]:continue
        neg,=[i for (label,i),c in g['in',r].items() if label=='neg' and c]
        pos,=[i for (label,i),c in g['out',r].items() if label=='pos' and not c]
        out[r]=(neg,pos)
    assert len(out)==flow
    return out

def replay(panel,j,z):
    plan=swaps(panel,j,z) if any(z) else {}
    x=[Q(0)]*32
    for r,(y,pairs,scores,locked) in enumerate(panel):
        orig=scores[j];a=orig.copy()
        if r in plan:
            u,v=plan[r]; assert min(u,v)>0
            order=sorted(range(32),key=a.__getitem__,reverse=True)
            k,h=order[u],order[v]
            assert y[k] and not y[h] and not {k,h}&locked
            assert a.count(a[k])==a.count(a[h])==1
            a[k],a[h]=a[h],a[k]
        assert sorted(a)==sorted(orig)
        assert all(a[i]==orig[i] for i in locked)
        assert all(a[i]==orig[i] for pair in pairs for i in pair)
        assert all(a[i]==orig[i] for i,b in enumerate(orig) if b==max(orig) or orig.count(b)>1)
        for i,v in enumerate(word(y,a)): x[i]+=v
    return x

def run(store):
    assert __debug__ and sum(D)==sum(i*v for i,v in enumerate(D))==0
    p=next(p for tag,_,p in records() if tag=='ppe_ifeval')
    panel=read(store,p)
    a=[];b=[]
    for j in range(13):
        z=tuple(v*(int(j==10)-int(j==11)) for v in D)
        old=replay(panel,j,[0]*32)
        assert old==[Q(int(v)*510,int(p['exact_den'])) for v in p['exact_num'][j]]
        new=replay(panel,j,z) if any(z) else old
        assert [v-u for u,v in zip(old,new)]==list(z)
        orig=curve(p,j)
        alt={k:sum(v*comb(31-i,k-1) for i,v in enumerate(new))/(510*comb(32,k)) for k in range(1,33)}
        assert all(orig[k]==alt[k] for k in (1,2,32))
        assert all(round(10000*orig[k])==round(10000*alt[k]) for k in GRID)
        a.append(orig);b.append(alt)
    def lead(w,k):
        y=sorted(range(len(w)),key=lambda j:-w[j][k])
        return y[0],y[1],100*(w[y[0]][k]-w[y[1]][k])
    changes=[k for k in range(2,33) if lead(a,k)[0]!=lead(b,k)[0]]
    assert changes==list(range(23,31))
    for k in changes:
        i,h,x=lead(a,k);j,l,y=lead(b,k)
        assert (i,j)==(11,10) and min(x,y)>0
        print(k,i,h,round(float(x),6),j,l,round(float(y),6))
    print('PASS. 510 archived rows, 13 judges, 65 rounded cells, exact F1/F2/F32, tested scores, all top and tied scores, 185 disjoint swaps per affected judge, eight winner changes.')

if __name__=='__main__':run(Path(sys.argv[1]))
