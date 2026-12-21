"""Offline 278. Fit shared and keyed priorities against approved plans, then evaluate on new requests."""
from agent_signals import problem,inputs,correct,addresses,AREAS
from graph_store import recover,mixed,lexical,alternatives,tx
from graph_engine import scores,planner,route_path,references,OUT
from graph_public import AREACODES,SPLITS
from graph_split import part
from graph_tasks import read,write,sha
from api_report import save
import numpy as np,sys,time
def material(model,a):
    area=AREACODES[a];bs=inputs(area)
    table=scores(model,area)
    tt={u:s for s,u in table}
    assert len(tt)==len(table)==len(bs)
    values={u:table[tt[u],u]for u in bs}
    dev={u:b for u,b in bs.items()if tt[u]=='dev'}
    return bs,values,dev
def view(board,fraw,lex,assist):
    if assist=='blend':return mixed(fraw,lex)
    if assist=='raw':return fraw
    if assist=='lex':return lex
    raise ValueError(assist)
def outcomes(b,r,raw,full=False):
    nodes=r['nodes'];edges=r['links']
    true=tuple(i for i,j in nodes)
    guess=planner(b,'node').first(raw)
    tree=planner(b,'typed_tree',true).first(raw)
    path=route_path(b,true,raw)
    preferred=path if path is not None else tree
    assert guess and tree
    out=dict(nodes=int(guess==nodes),tree=int(tree==edges),path=int(preferred==edges),
        nodefrac=len(set(nodes)&set(guess))/len(nodes),edgefrac=len(set(edges)&set(tree))/len(edges),
        joint=int(guess==nodes and preferred==edges),jointtree=int(guess==nodes and tree==edges))
    if full:
        attempts=list(alternatives(b,raw))
        ranks=[k+1 for k,(z,g,law)in enumerate(attempts)if z==nodes and g==edges]
        out.update(first=int(bool(ranks)and ranks[0]==1),solved=int(bool(ranks)),cost=ranks[0]if ranks else len(attempts))
    return out
def summarize(rows):
    return {k:np.mean([r[k]for r in rows])for k in rows[0]}
def policy_eval(dev,ref,raw,dictionary,fits):
    return summarize([outcomes(b,ref[u],correct(b,raw[u],dictionary,fits))for u,b in dev.items()])
def run(model,a,src,tag):
    tick=time.monotonic()
    area=AREACODES[a]
    bs,vals,dev=material(model,a)
    plans=recover(model,a,src)
    # Include only these successes when fitting priorities.
    assert not(set(plans)&set(dev))
    ref=references(area,'dev',dev)
    probs={law:problem(bs,plans,law)for law in ['node','typed_tree']}
    lex={u:lexical(b,area)for u,b in bs.items()}
    table=[];summary=[]
    for base in ['raw','blend','lex']:
        raw={u:view(bs[u],s,lex[u],base)for u,s in vals.items()}
        common=dict(model=model,area=a,collector=src,base=base)
        adr=addresses(plans,bs,0)
        zero=policy_eval(dev,ref,raw,adr,[])
        summary.append(dict(**common,method='prior',**zero))
        print(a,base,'none',*[round(zero[k],3)for k in ('nodes','tree','path','joint','jointtree')],flush=True)
        options=[('global',0,0,0.,0.,np.inf,'query'),('global_l1',0,0,1.,0.,2.,'query'),
                 ('small',8,.5,0.,0.,np.inf,'query'),('many',64,.5,0.,0.,np.inf,'query'),
                 ('joint8',8,.5,1.,.5,2.,'query'),('joint64',64,.5,1.,.5,2.,'query'),
                 ('joint64cost',64,1.,1.,1.,3.,'query'),('random64',64,.5,1.,.5,2.,'hash'),
                 ('local64',64,.5,0,.5,0.,'query')]
        for method,num,B,price,read_,cap,kind in options:
            adr=addresses(plans,bs,num,kind)
            fits=[]
            for law,p in probs.items():
                fit=p.flow(raw,adr,B,margin=.5,price=price,read=read_,R=cap)
                stats=p.statistics(raw,fit)
                table.append(dict(**common,method=method,law=law,**stats))
                fits.append(fit)
            res=policy_eval(dev,ref,raw,adr,fits)
            summary.append(dict(**common,method=method,**res))
            print(a,base,method,*[round(res[k],3)for k in ('nodes','tree','path','joint','jointtree')],
                      'losses',*[round(f.value/len(plans),4)for f in fits],
                      'mass',*[round(f.flow.sum(),1)for f in fits],round(time.monotonic()-tick,1),flush=True)
    dest=f'priority278_{model}_{a}_{src}_{tag}_'
    save(OUT/(dest+'scores.csv'),summary)
    save(OUT/(dest+'fit.csv'),table)
if __name__=='__main__':run(*sys.argv[1:])
