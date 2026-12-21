"""Two offline tests. No new model predictions. Keep outputs in memory."""
import sqlite3,os
import score780 as mini
import complete787 as house
from house783 import hx
import numpy as np
def test_grid():
    from types import SimpleNamespace
    import joint674
    # Duplicate the two scored non-language controls into each layout slot for algebra only.
    fixed=mini.trial.access('fixed','first','IT')
    def get(m,v,w):
        if m=='fixed':return fixed
        return [dict(x,model=m,weights=v,view=w[int(x['view']=='I')])for x in fixed[0]],{},'copy'
    fn=joint674.view(mini.gather,trial=SimpleNamespace(access=get,dest=lambda *args:mini.trial.dest('fixed','first','IT')))
    for block in ['base','all']:
        _,data,names,groups=fn('olmo7',block)
        tables=mini.analyze('olmo7',data,names,groups)
        residual=max(abs(x[k])for x in tables['effects']if x['contrast']=='R-N.interaction'for k in ('estimate','lo','hi'))
        print('machine residual',residual,flush=True)
        assert residual<1e-12
        for table in tables.values():assert all(set(row)==set(table[0])for row in table)
        print('BabyAI',block,len(data),len(names),len(tables['effects']),flush=True)
def test_home():
    # Use earlier VX games and the existing between-update shift as an answer key.
    tables={};m='olmo7'
    for s in '123':
        for x in house.sheet(house.ROOT/'results/program/755'/m/s/'cases.csv'):
            if x['variant']!='VX':continue
            k=(s,int(x['release']),x['case'])
            tab=tables.setdefault(k,{})
            # Compare old outcomes across the same two time points. This does not estimate a new policy.
            y=dict(x,arrival=x['arrived'],D_limit=0,R_limit=0)
            for v in ('A'if x['state']=='before'else house.ARMS.replace('A','')):
                assert v not in tab;tab[v]=dict(y,arm=v)
    data=house.analyze(m,'123',tables)
    source=house.sheet(house.ROOT/'results/program/756'/m/'123'/'effects.csv')
    truth={x['group']:x for x in source if x['variant']=='VX'and x['measure']=='substitution'}
    rows=0
    for x in data['effects']:
        if x['contrast']=='A-M'and x['view']=='R-D'and x['metric']=='win':
            old=truth[x['group']]
            for k in ('value','lo','hi'):
                if x[k]==''and old[k]=='':continue
                assert abs(float(old[k])-x[k])<1e-10,(x,old)
            rows+=1
    assert rows==8
    for table in data.values():assert all(set(row)==set(table[0])for row in table)
    print('ALFWorld',rows,len(tables),len(data['effects']),flush=True)
if __name__=='__main__':test_grid();test_home()
