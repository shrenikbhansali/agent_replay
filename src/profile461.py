"""Measure hardware variation on the setup jobs with no reference outcome access."""
from seal461 import *
def run(jobs):
    doc=load();tok=tokenizer('7')
    measures=[];body={};w=public();question=doc['ids'][:32]
    for j in jobs:
        [p]=(ROOT/'runs').glob('panel461_*_profile_'+j)
        a,z,r=check(p,doc,tok)
        assert a.stage=='profile'
        r.update(arm=a.v,job=j)
        measures.append(r)
        gpu='H200' if 'H200'in r['gpu'] else 'H100'
        body[a.v,gpu]=z
    q={v+'_'+g+'_'+k:{u:r['sql']for u,r in rows.items()}for (v,g),z in body.items()for k,rows in z.items()}
    ex,n=execute(dict(w,dev=question),q)
    events=[]
    for v,m in itertools.product('DM','OC'):
        keys=[m+'N0'+str(i) for i in range(3)]
        H=collections.Counter()
        for u,k in itertools.product(question,keys):
            h,j=[v+'_'+g+'_'+k for g in ('H100','H200')]
            pair=[ex[u][i]for i in (h,j)]
            H['n']+=1;H['same']+=int(q[h][u]==q[j][u]);H['equal_result']+=int(pair[0][1]==pair[1][1])
            for g,(a,b)in zip(('H100','H200'),pair):
                H[g+'_'+a[0]]+=1
        events.append(dict(v=v,m=m,**H));print(events[-1],flush=True)
    print('complete',write(OUT/('profile_'+os.environ['SLURM_JOB_ID']+'.json'),dict(summary=events,measures=measures,spent=n,code=sha(Path(__file__)))))
if __name__=='__main__':run(sys.argv[1:])
