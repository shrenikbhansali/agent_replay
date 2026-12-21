"""Independently verify the 7B principal contrasts before the complete factorial report."""
from cl_roles_report import *
from statistics import mean
if __name__=='__main__':
    panel={(int(r['seed']),r['method']):r for r in csv.DictReader(open(DEST/'roles7_check.csv'))}
    assert sha(DEST/'roles7_check.csv')==sha(DEST/'roles_check.csv')
    out=[]
    for s,k in product(SEEDS,('MU','UU','VU')):
        assert panel[s,k]['sha']==fp(edited(s,k))
        rows,words,cost=verify('olmo7',s,k,panel)
        z=[t for t in rows if t['rule']=='direct'and t['style']=='familiar']
        assert len(z)==256
        a=dict(seed=s,arm=k,**{key:100*mean(v[key]for v in z)for key in ('D','A','replay','E','J','both_assignments')})
        print(a,flush=True)
        out.append(a)
    save(DEST/'roles_olmo7_preliminary.csv',out)
