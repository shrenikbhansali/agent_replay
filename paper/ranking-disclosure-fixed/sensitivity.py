"""Compare reported within-panel bands and pointwise thresholds using saved data."""
import json,gzip
from itertools import accumulate
from histogram_check import Panel,records,MATERIAL,PROOFS,HERE,Q
from coverage_counts import DEST

def run():
    def data(p):return json.loads(gzip.decompress(p.read_bytes()))
    m=json.loads((HERE/'map.json').read_bytes())
    widths=json.loads((HERE/'widths.json').read_bytes())
    old=data(MATERIAL)
    extra=[data(DEST),data(PROOFS)]
    rows=[]
    for tag,_,p in records():
        a=old[tag]['powers']
        panel=Panel(p,a)
        v=Panel(p,a)
        cap=v.c[0];s=sum(v.c)
        v.c=[min(cap,max(0,s-i*cap)) for i in range(v.t)]
        v.prefix=list(accumulate(v.c))
        assert set(widths[tag])==set(m[tag])
        for key,(j,z,w) in widths[tag].items():
            k=int(key)
            order=sorted(range(panel.j),key=lambda i:-panel.u[i][k])
            assert order[:2]==[j,z]
            g=panel.u[j][k]-panel.u[z][k]
            b=panel.b
            w=Q(str(w))
            assert 0<=w<=b
            t=Q(a[j]['bounds'][key][0])-max(Q(a[i]['bounds'][key][1]) for i in order[1:])
            low=[t];high=[t]
            for x,proofs in zip([v,panel],extra):
                def bound(i,d):
                    f=f'{i},{k},{d}'
                    if f in proofs[tag]:
                        alpha,prof=proofs[tag][f]
                        y=x.inside(i,k,d,prof)
                    else:
                        alpha=x.initial(i,k,d)
                        y=d*panel.u[i][k]
                    top=x.outside(i,k,d,alpha)
                    assert top>=y
                    return y,top
                r=bound(j,-1)
                peers=list(zip(*(bound(i,1) for i in order[1:])))
                low.append(-r[1]-max(peers[1]))
                high.append(-r[0]-max(peers[0]))
            assert all(l<=h<=g for l,h in zip(low,high))
            assert [int(l>0) for l in low]+[int(g>b)]+[int(l>b) for l in low]==m[tag][key]
            rows.append((tag,k,g,b,w,low,high))
    assert len(rows)==515
    for title,f in [('panel',lambda b,w:b),('point',lambda b,w:w),('90%',lambda b,w:b*9/10),('110%',lambda b,w:b*11/10)]:
        z=[(tag,k,l,h,f(b,w)) for tag,k,g,b,w,l,h in rows if g>f(b,w)]
        print(title,len(z),len(set(t for t,*_ in z)),[sum(l[i]>0 for _,_,l,h,d in z) for i in range(3)],
              [(sum(l[i]>d for _,_,l,h,d in z),sum(h[i]>d for _,_,l,h,d in z)) for i in range(3)])
    print('closest observed clearance in pp',min((float(100*(g-b)),tag,k) for tag,k,g,b,w,l,h in rows if g>b))
    print('closest missed threshold in pp',min((float(100*(b-g)),tag,k) for tag,k,g,b,w,l,h in rows if g<b))
    for tag,k,g,b,w,l,h in rows:
        if (tag,k) in [('h6',28),('ppe_ifeval',25),('ppe_gpqa',25)]:
            print(tag,k,'gap, simultaneous, pointwise, pointwise limits pp',[round(float(100*d),6) for d in [g,b,w,g-w,g+w]])
    return rows
if __name__=='__main__':run()
