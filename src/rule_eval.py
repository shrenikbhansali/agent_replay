"""Evaluate learned program edits and memory interventions on development cases."""
import numpy as np,argparse,time
from rule_program import rulebook,derive,build,apply,similarity
from archive_graph import frozen,score,summarize,checks
from graph_store import AREACODES,OUT,write,read
from graph_engine import references
from api_report import save
import json
# (R, threshold as fraction of task count, H, M)
TREAT={'both':(.25,.005,0.,4.),'program':(.25,.005,0.,0.),'memory':(0.,.005,0.,4.),
   'plus':(.25,.005,1.,4.),'shared':(0.,.005,1.,4.),'dense':(.25,0.,0.,4.),
   'light':(.25,.001,0.,4.),'short':(.25,.015,0.,4.),'tiny':(.25,.04,0.,4.),
   'nomemshort':(.25,.015,0.,0.),'nomemdense':(.25,0.,0.,0.)}
def stem(m,a,method,seed,tag):return f'rule285_{m}_{a}_{method}_{seed}_{tag}'
def evaluate(m,a,method='base',tag='a',seed=279,scope='all'):
    tic=time.monotonic()
    x=AREACODES[a]
    bs,dev,vals,lex,plans=frozen(m,a,method,seed,tag)
    book={u:rulebook(b,x)for u,b in bs.items()}
    print('init',m,a,len(book),len(plans),len(dev),time.monotonic()-tic,flush=True)
    basis,coeff=build(bs,plans,book)
    k=similarity(bs,plans,dev)[1]
    perm=np.random.default_rng(285).permutation(k.shape[1])
    y=references(x,'dev',dev);labels=checks(dev,y)
    prefix=stem(m,a,method,seed,tag)
    fixed=dict(model=m,area=a,method=method,tag=tag,seed=seed)
    summary=[];individual=[];log=[];programs={}
    for kind in ('raw','zero')if scope=='all'else ('raw',):
        raw=vals if kind=='raw'else {u:np.zeros_like(s)for u,s in vals.items()}
        def record(name,values):
            base=dict(**fixed,tier=kind,treatment=name)
            rows=score(dev,y,values)
            sm=summarize(rows)
            summary.append(dict(**base,**sm))
            individual.extend(dict(**base,**label,**s)for label,s in zip(labels,rows))
            print(m,a,method,kind,name,*[round(sm[f],4)for f in ('joint','nodes','path','jointtree','solved')],round(time.monotonic()-tic,1),flush=True)
        record('none',raw)
        if kind=='raw':record('lexical',{u:raw[u]+lex[u]for u in dev})
        for cfg,(R,price,H,M)in TREAT.items():
            if kind=='zero'and cfg not in ('program','memory','both','shared','plus'):continue
            if scope=='main'and cfg not in ('both','program','plus','dense','memory','shared','light','short'):continue
            s=derive(basis,book,coeff,raw,R=R,price=price,H=H,M=M)
            log.extend(dict(**fixed,tier=kind,treatment=cfg,mode=z,**info)for z,info in s.budgets().items())
            program=s.artifacts()
            programs[kind+'_'+cfg]=program
            idf,mem=s.fields(k)
            record(cfg,apply(dev,raw,book,program,idf,mem))
            if cfg=='both':
                record('drop_rules',apply(dev,raw,book,None,idf,mem))
                record('drop_memory',apply(dev,raw,book,program,idf,None))
                record('shuffle',apply(dev,raw,book,program,idf,s.fields(k[:,perm])[1]))
            if cfg=='program':
                assert np.max(abs(mem))==0 and np.max(abs(idf))==0
                record('independent',apply(dev,raw,book,program,idf,derive(basis,book,coeff,raw,R=0.,M=4.).fields(k)[1]))
        dest=OUT/(prefix+'_programs.json')
        save(OUT/(prefix+'_summary.csv'),summary)
        save(OUT/(prefix+'_fit.csv'),log)
        save(OUT/(prefix+'_cases.csv'),individual)
    write(dest,programs)
    print('validated',prefix,len(programs),len(individual),time.monotonic()-tic,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('sizes')
    p.add_argument('areas')
    p.add_argument('methods',nargs='+')
    p.add_argument('--seed',type=int,default=279)
    p.add_argument('--tag',default='a')
    p.add_argument('--scope',choices=['all','main'],default='all')
    a=p.parse_args()
    for size in a.sizes:
        for area in a.areas:
            for method in a.methods:evaluate('olmo'+size,area,method,a.tag,a.seed,a.scope)
