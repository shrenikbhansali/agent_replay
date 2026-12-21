"""336. Independent grading of one-use workflows and evolving model, harness and archive."""
from graphslate import locate,OUT,ROOT,read,sha,load,AREACODES
from graph_engine import boards,references
from graphonestats import world
from factor307 import read as csvread,write
from shop_summary import boot
import sys,numpy as np,time
def predictions(m,a,tag):
    d,=[p for p in (ROOT/'runs').glob(f'struct336_{m}_{a}_{tag}_*')if(p/'verified.json').exists()]
    v=read(d/'verified.json')
    if tag in ('first','controls'):assert v['code']==sha(ROOT/'src'/'structcheck.py')
    assert v['source']==sha(d/'complete.json')
    cfg=read(d/'complete.json');report=v['stats']
    assert cfg['tag']==tag and cfg['m']==m and cfg['a']==a
    for k,r in cfg['cases'].items():
        path=d/(k+'_plandev.json')
        assert sha(path)==r['dev']
        yield k,read(path),report[k],r,d
def original(m,a,ctrl,ids):
    prefix='eval_live334_'+m+'_'+a+'_'+ctrl+'_portable_normal_full_307_q307_cases.csv'
    table=[s for s in csvread(OUT/prefix)if s['agent']=='full']
    assert [s['uid']for s in table]==ids
    return np.array([float(s['first'])for s in table])
def score(ref,actions):
    assert list(ref)==list(actions)
    nodes=[];joint=[];wiring=[]
    for u,(ns,es)in actions.items():
        n,l=ref[u]['nodes'],ref[u]['links']
        ok=tuple(i for i,j in n)==tuple(ns)
        edges=l==tuple(map(tuple,es))
        assert not edges or ok
        nodes.append(float(ok));joint.append(float(edges and ok))
        wiring.append(len(set(l)&set(map(tuple,es)))/len(l))
    return np.array(joint),np.array(nodes),np.array(wiring)
def run(m,a,label,tags):
    z,D=load(m,a)
    y,g,n=world(z,'dev');outside=y.sum(1)==0
    area=AREACODES[a];bs=boards(area,'dev')
    ref=references(area,'dev',bs);ids=list(bs)
    assert ids==z['dev']
    tab=[];stages=[];results={};seen={}
    for tag in tags:
        for key,predict,ev,cfg,d in predictions(m,a,tag):
            exact,nd,ed=score(ref,predict)
            assert key not in results;results[key]=exact
            usable=len(z['train'])
            metrics=np.zeros(5)
            for section,r in zip(cfg['stages'],ev['phases']):
                assert section['passed']==r['hits']
                metrics+=np.array([r[k]for k in ('size','hits','expected','nll','brier')])
                stages.append(dict(size=m,area=a,arm=key,stage=section['idx'],n=r['size'],earned=r['hits'],expected=r['expected'],
                    nll=r['nll']/r['size'],brier=r['brier']/r['size'],rate=r['hits']/r['size'],grad=ev['versions'][section['idx']]['gradient']))
            assert metrics[0]==usable
            row=dict(size=m,area=a,arm=key,job=d.name.split('_')[-1],n=len(ids),groups=len(set(g)),exact=exact.mean(),nodes=nd.mean(),edge_recall=ed.mean(),
                wins=int(exact.sum()),outside=int(exact[outside].sum()),uncovered=int(outside.sum()),inside_rate=exact[~outside].mean(),
                outside_rate=exact[outside].mean(),short=exact[n==2].mean(),long=exact[n>2].mean(),train=usable,hits=int(metrics[1]),rate=metrics[1]/usable,
                nll=metrics[3]/usable,brier=metrics[4]/usable,expected=metrics[2]/usable,elapsed=cfg['wall'])
            tab.append(row)
            print('graded',m,a,key,round(100*row['exact'],3),row['wins'],row['outside'],'train',row['hits'],round(row['brier'],4),round(row['nll'],4),flush=True)
    if 'first'in tags:
        results['previous']=original(m,a,'uniform',ids)
        results['fixed']=original(m,a,'off',ids)
    diffs={}
    for k in ('full','portable','porthit','hit','wide','soft','cold'):
        if k not in results:continue
        for l in results:
            if l!=k and l+'-vs-'+k not in diffs:diffs[k+'-vs-'+l]=results[k]-results[l]
    intervals=boot(diffs,g)
    for v in intervals:
        if v['contrast']in ['full-vs-hit','full-vs-previous','full-vs-cold','portable-vs-previous','portable-vs-porthit']:
            print('paired',m,a,v['contrast'],*[round(100.*v[j],3)for j in ['mean','low','high']],flush=True)
    samples=[dict(uid=u,group=w,tools=int(nn),outside=int(o),**{k:int(y[j])for k,y in results.items()})for j,(u,w,nn,o)in enumerate(zip(ids,g,n,outside))]
    for k,rows in [('summary',tab),('stages',stages),('groups',intervals),('cases',samples)]:
        p=OUT/f'fit336_{m}_{a}_{label}_{k}.csv'
        assert not p.exists()
        write(p,rows)
if __name__=='__main__':run(*sys.argv[1:4],sys.argv[4:])

