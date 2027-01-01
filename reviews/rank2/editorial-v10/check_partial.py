"""Independent arithmetic using chord bounds on row contributions.

Read only saved aggregate numbers and archived coefficient vectors.
No optimizer, model fitting, sampling, or calls to the prefix checker.
"""
from pathlib import Path
from fractions import Fraction as Q
from itertools import accumulate
from math import comb,lcm
import json,gzip
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
DATA=ROOT/'rank2/evidence'

def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))

def run():
    assert __debug__
    old=read(DATA/'reporting/gap_witnesses.json.gz')
    full=read(HERE.parent/'practical-v9/histogram_proofs.json.gz')
    proved=[set() for _ in range(6)]
    strong=[set() for _ in range(6)]
    measured=set()
    design=set()
    common=set()
    for tag,item in old.items():
        p=json.loads((DATA/'census'/f'{tag}_census.json').read_bytes())
        t,n,j=p['t'],p['n'],p['j']
        band=Q(str(p['bands']['fband'][0]))
        h=p['class_counts']
        total=sum(i*v for i,v in enumerate(h))
        omitted=set(range(2,t+1))
        columns=[1<<s for s in range(1,t.bit_length())]
        omitted.difference_update(columns)
        den=lcm(*(comb(t,k) for k in range(1,t+1)))
        weights={k:[comb(t-i,k-1)*(den//comb(t,k)) for i in range(1,t+1)] for k in range(1,t+1)}
        assert sum(h)==n and len(h)==t+1
        grade=[[int(m) for m in v] for v in p['exact_num']]
        scores=[[Q(sum(x*y for x,y in zip(w,row,strict=True)),den*int(p['exact_den'])) for w in weights.values()] for row in grade]
        assert all(u[0]==Q(total,n*t) for u in scores)
        for k in omitted:
            key=(tag,k)
            order=sorted(range(j),key=lambda i:-scores[i][k-1])
            best,second=order[:2]
            gap=scores[best][k-1]-scores[second][k-1]
            if gap>band:measured.add(key)
            if t==32 and k not in [2,5,10,20,30]:
                common.add(key)
                low,high=zip(*(map(Q,z['bounds'][str(k)]) for z in item['exchange']))
                if low[best]-max(high[i] for i in order[1:])>band:design.add(key)
            bounds=[]
            for i in order:
                sign=1 if i!=best else -1
                co=item['powers'][i]['proofs'][str(k)][int(sign>0)]['coef']
                scale=10**9
                vecs=[[round(Q(co.get(str(s),0))*scale) for s in columns]]
                z=full[tag].get(f'{i},{k},{sign}')
                if z:vecs.append(z[0])
                options=[]
                for vec in vecs:
                    disclosed=sum(2*val*round(10000*scores[i][s-1])+abs(val) for val,s in zip(vec,columns,strict=True))
                    residue=[sign*scale*value-sum(val*weights[s][l] for s,val in zip(columns,vec)) for l,value in enumerate(weights[k])]
                    # f(m) is the largest sum over m ranks. Its integer
                    # increments decrease, so the line through adjacent
                    # tail counts bracketing the mean is an upper bound.
                    f=[0]+list(accumulate(sorted(residue,reverse=True)))
                    group=[]
                    for r in [0,1,2,3,4,t]:
                        tail=n-sum(h[:r])
                        mass=total-sum(m*h[m] for m in range(r))
                        base=sum(f[m]*h[m] for m in range(r))
                        if tail:
                            a=min(mass//tail,t-1)
                            slope=f[a+1]-f[a]
                            line=lambda v:f[a]+slope*(v-a)
                            assert all(f[v]<=line(v) for v in range(r,t+1))
                            base+=f[a]*tail+slope*(mass-a*tail)
                        assert sum(w*v for w,v in zip(f,h,strict=True))<=base
                        group.append(Q(disclosed,20000*scale)+Q(base,n*scale*den))
                    options.append(group)
                bounds.append([min(col) for col in zip(*options)])
            for r,byjudge in enumerate(zip(*bounds)):
                guarantee=-byjudge[0]-max(byjudge[1:])
                assert guarantee<=gap
                if guarantee>0:proved[r].add(key)
                if guarantee>band:strong[r].add(key)
    assert [len(x) for x in proved]==[251,297,310,316,324,377]
    assert [len(x&measured) for x in proved]==[38,53,55,57,58,58]
    assert [len(x) for x in strong]==[2,7,8,8,8,15]
    assert len(common)==242 and len(common&strong[0])==2 and len(design)==15
    print('Strong leads in common between full histogram and grid design:',len(design&strong[-1]))
    print('Only histogram:',sorted(strong[-1]-design))
    print('Only design:',sorted(design-strong[-1]))
    print('Verified all six disclosures independently.')
    return proved,strong,measured
if __name__=='__main__':run()
