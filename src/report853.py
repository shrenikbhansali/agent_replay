"""Read only the aggregated and verified reports of the persistence study."""
import hashlib,json,collections,csv
from pathlib import Path
def read(b,k):
    p=Path(__file__).resolve().parents[1]/'results/program/853'/('olmo'+b)
    f=p/(k+'.csv')
    assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((p/'checked.json').read_text())['files'][k]
    with f.open()as src:return list(csv.DictReader(src))
def table(b):
    fields=['part','subset','retrieval','block','policy','view','metric']
    result={}
    for k in ('means','effects'):
        for r in read(b,k):
            keys=tuple(r[t]for t in fields)
            assert keys not in result
            result[keys]=[float(r[q])*100 for q in ('value','lo','hi')]
    return result
def spec(b):
    d=table(b)
    def v(h,p='earlier',s='all',r='W',j='mean',view='mean',k='joint',ci=False):
        values=d[p,s,r,j,h,view,k]
        return ('%.2f [%.2f,%.2f]'%tuple(values))if ci else '%.2f'%values[0]
    for r in 'WE':
        for part,s in [('earlier','all'),('earlier','novel'),('all','all'),('last','all')]:
            print(b,r,part,s,*[v(h,part,s,r,ci='-'in h)for h in [*'SCPRT','T-R','R-C','R-S']])
    for h in ('R-S','T-R','R-C'):
        print(h,*[v(h,view=q,ci=True)for q in 'DFRL'])
        print(h,*[v(h,k=k,ci=True)for k in ('method','arguments','valid')])
    for j in '123':print(j,*[v(h,j=j,ci='-'in h)for h in [*'SCPRT','T-R','R-S','R-C']])
    print(collections.Counter(x['device']for x in read(b,'costs')))
    for k in ('request','api'):
        rows=read(b,'discrepancy')
        print(k,*[h+' %.3f'%(sum(float(z['absolute_share'])for z in rows if z['policy']==h and z['level']==k)/3)
                    for h in 'SCPRT'])
if __name__=='__main__':
    for b in '71':spec(b)
