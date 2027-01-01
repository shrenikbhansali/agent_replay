"""Recover and cross-check every entry in the panel figure and disclosure table."""
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from collections import Counter
from fractions import Fraction as Q
import sys,json
import prefix,check_partial,coverage_counts,crosscheck,rounded,gzip
from rank2.check_gaps import records,curve
from rank2.shape import variation
HERE=Path(__file__).resolve().parent

def data(allkeys,c,b,m,x):
    result={}
    for t,k in sorted(allkeys):
        result.setdefault(t,{})[str(k)]=[int((t,k) in c[0]),x[t,k][0],int((t,k) in c[5]),int((t,k) in m),int((t,k) in b[0]),x[t,k][4],int((t,k) in b[5])]
    return result

def audit():
    with redirect_stdout(StringIO()):
        keys,c,b,m=prefix.run()
    assert check_partial.run()==(c,b,m)
    assert len(c[5]-c[0]-m)==106
    assert len(set(t for t,k in m))==3
    assert len((m-c[0])&b[5])==2
    assert [len(o&m) for o in c]==[38,53,55,57,58,58]
    assert [[len(m&{(t,k) for k in range(2,65)}),t] for t in sorted(set(t for t,k in m))]==[[21,'h6'],[18,'h7'],[19,'llama_gsm']]
    assert len({t for t,k in b[5]})==3
    totals=Counter()
    for tag,stats,p in records():
        rows=stats['records']['powers']['rows']
        u=[curve(p,i) for i in range(p['j'])]
        for j,r in enumerate(rows):
            x=[Q(int(v),int(p['exact_den'])) for v in p['exact_num'][j]]
            assert r['model']==p['models'][j] and Q(r['variation'])==variation(x)
            totals.update(profiles=1,within=variation(x)<=Q(1,10))
        band=Q(str(p['bands']['fband'][0]))
        if tag=='ppe_gpqa':
            assert (p['n'],p['clusters'])==(508,301)
            assert round((u[1][32]-u[12][32])*100000)==886 and round(band*100000)==8891
        for k in range(2,p['t']+1):
            if k&(k-1)==0:continue
            winner=max(range(len(u)),key=lambda i:u[i][k])
            caps=[z['shapes']['actual'] for z in rows]
            assert all(x['lo'][k-2]<=float(u[i][k])<=x['hi'][k-2] for i,x in enumerate(caps))
            l=caps[winner]['lo'][k-2]-max(r['hi'][k-2] for i,r in enumerate(caps) if i!=winner)
            assert min(abs(l),abs(l-float(band)))>1.e-10
            totals.update(capped=l>0,strong=l>float(band))
    assert totals==dict(profiles=120,within=43,capped=461,strong=46)
    scalar=coverage_counts.verify(json.loads(gzip.decompress(coverage_counts.DEST.read_bytes())))
    assert scalar==crosscheck.main(True)
    full=crosscheck.main()
    assert {v for v in keys if full[v][0]}==c[5]
    rounded_results=rounded.replay()
    for key,(forced,loss,large,cert,strong) in scalar.items():
        assert (forced,1-loss,large,cert,strong)==rounded_results[key]
        assert (key in c[0])<=forced<=full[key][0]
        assert (key in b[0])<=strong<=full[key][4]
        assert large==(key in m) and cert==large
    assert len(set(t for (t,k),v in scalar.items() if v[0] and (t,k) not in c[0]))==9
    assert sum(scalar[k][4] for k in m-c[0])==0
    return data(keys,c,b,m,scalar)
if __name__=='__main__':
    assert __debug__
    payload=audit()
    f=HERE/'map.json'
    if sys.argv[1:]==['--record']:
        with f.open('x') as dest:json.dump(payload,dest,separators=(',',':'))
    assert payload==json.loads(f.read_bytes())
    print('PASS. Full and partial disclosure counts agree at every panel and size. Coverage survives rounding.')
