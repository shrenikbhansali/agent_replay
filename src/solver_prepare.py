"""Verify the logs and compact only the observations used in the paired simulator."""
import sys,json
from solver_data import OUT,read,path,sha,write,ROOT
from solver_report import collect,ROLES
from solver_grade import inspect

def minimal(r):
    return dict(role=r['role'],text=r['response'],pred=r['pred'],eos=r['eos'],
                generated=len(r['ids']),inp=r['inp'])

def get(m,split):
    if split=='v0':
        (d,)=(ROOT/'runs').glob(f'student250_{m}_base_none_v0_*')
        inspect(d)
        a=read(d/'args.json')
        assert a['split']=='dev' and a['start']==0 and a['end']==320 and a['epochs']==0
        qs=list(read(path('dev','tasks')))[:320]
        g={k:{} for k in qs}
        for line in (d/'solutions.jsonl').open():
            r=json.loads(line)
            if r['view'] in ROLES[1:]:
                assert r['view']==r['role']
                g[r['key']][r['role']]=minimal(r)
        assert all(set(v)==set(ROLES[1:])for v in g.values())
        return {k:[g[k][r]for r in ROLES[1:]]for k in qs},[sha(d/'solutions.jsonl')]
    keys,grid,jobs=collect(split,m,'g1')
    truth=read(path(split,'keys'))
    g={k:[dict(**minimal(grid[k,r]),**{'pass':grid[k,r]['pred']==truth[k]})for r in ROLES]for k in keys}
    assert all(not z['pass']or z['pred']is not None for row in g.values()for z in row)
    return g,[j['records']for j in jobs]

def main(m,split):
    grid,records=get(m,split)
    f=OUT/f'sim257_{m}_{split}.json'
    digest=write(f,grid)
    write(f.with_suffix('.sha'),dict(sha=digest,records=records))
    print(m,split,len(grid),digest)
if __name__=='__main__':
    for arg in sys.argv[2:]: main(sys.argv[1],arg)
