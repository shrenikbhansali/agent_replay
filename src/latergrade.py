"""Private comparison of fixed contexts, paired assignments and sampling controls."""
from laterpanel import setup,paircheck
from panelgrade import check,panelout,finish,read,sha,contrasts,diff
from overlap import dst
from rep373 import OUT
import csv,itertools,numpy as np,sys
FOCUS=('single','union','chosen','duplicate','miss','distinct')
def compare_prior(a):
    first=a.k=='379'
    d=dst(a.s)if first else OUT/f'panels_{a.s}_3731'
    obj=read(d/'scores.json');assert sha(d/'cases.csv')==obj['data'if first else'files']['cases.csv']
    with open(d/'cases.csv')as f: rows=list(csv.DictReader(f))
    assert [(r['uid'],r['db'])for r in rows]==list(zip(a.ids[a.n:],a.db[a.n:]))
    for v in (['D','M','X','DM']if first else['D','M']):
        for t in 'DMX'if first else'DMXG':
            g=v+'.'+t
            assert np.array_equal(a.fx[g][a.dev],[int(r[g])for r in rows])
        for key in ['set','vote']if first else['set','vote','known']:
            src=('w'+v if first else v+'_DMX')+'_'+key
            assert np.array_equal(a.fx[v+'_DMX_'+key][a.dev],[int(r[src])for r in rows]),src
def calc(a,tags):
    metrics=[];first=a.k=='379'
    for tag in dict.fromkeys(g for h in a.configs.values()for g in h):
        table={v:tags[v+'_'+tag]for v,ts in a.configs.items()if tag in ts}
        if first:
            pairs=[('help','hinder'),('help','coin'),('hinder','coin'),('coin','shuffled')]
            if tag=='DMX':pairs+=[(v,u)for v in paircheck.COND for u in ('D','M','X','DM')]
        else:pairs=[('M','D')]
        assert all(x in table and y in table for x,y in pairs)
        data=contrasts(a.s,table,pairs)
        a.fx.update({tag+'_'+h:x for h,x in data.items()})
        metrics.extend(tag+'_'+k+'_'+m for k in table for m in ('single','union','chosen'))
        metrics.extend(tag+'_'+u+'-'+v+'_'+m for u,v in pairs[:4] for m in FOCUS)
    if not first:
        for tag in ['DMG','DAB','MCE','DCE','MAB','DMC','DMA']:
            for v in ('M-D','M','D'):
                for m in FOCUS:
                    key=v+'_'+m
                    h='DMX-'+tag+'_'+key
                    diff(a,h,'DMX_'+key,tag+'_'+key)
                    if m=='union'and v=='M-D':metrics.append(h)
    return metrics
def run(s,k):
    a=check(setup(s,k))
    tags=panelout(a)
    compare_prior(a)
    metrics=calc(a,tags)
    finish(a,['latergrade','laterpanel'],metrics)
if __name__=='__main__':run(*sys.argv[1:])
