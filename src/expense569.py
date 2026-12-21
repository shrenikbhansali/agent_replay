"""Resource and practice audit. Does not open any deployment outcomes."""
import sqlite3,sys,os,collections,time
import field568 as field
from field568 import Path,ROOT,sha,load,put,hx,up,spend,DS
from audit514 import write
OUT=ROOT/'results/program/569'
def get(m,draw,order,v):
    obj=spend if v in 'VJ'else up
    loc=obj.OUT/m/('bank'+draw)/order/v/'checked.json'
    z=load(loc);job=z['job']
    raw=ROOT/'runs'/('_'.join(['spend567'if obj is spend else'update556',m,draw,order,v,job]))
    a=obj.config(m,draw,order,v,load(raw/'args.json')['initial'])
    q,pin=(spend if obj is spend else spend.check).locked(a,job)
    assert q==raw and sha(loc)==pin
    return raw,z,pin,load(raw/'complete.json')
def total(counts,items):
    counts.update({k:x for k,x in items.items()if isinstance(x,(int,float))})
def run(m,draw,order,arms):
    up.parser.prepare()
    assert len(arms)==len(set(arms))and 'U'in arms
    receipts={};practices=[];trials=[];summary=[];overlap=[];sets={}
    base=None;initial=None
    for v in arms:
        raw,z,pin,proof=get(m,draw,order,v)
        receipts[v]=dict(job=z['job'],verification=pin,complete=z['complete'],validator=z['validator'])
        match=(proof['source'],proof['lock'])
        if base is None:base=match
        assert base==match
        env=load(raw/'environment.json')
        totals=collections.Counter();records=set();sets[v]=[]
        for i,x in enumerate(z['stages'],1):
            where=raw/str(i);doc=load(where/'receipt.json')
            assert sha(where/'receipt.json')==proof['steps'][i-1]
            assert sha(where/'selected.json')==doc['selected']
            actual=load(where/'selected.json')
            keys=[];paid=collections.Counter()
            for label,n in x['choices'].items():
                piece=actual[label];assert len(piece['keys'])==n['n']and n=={k:x for k,x in piece.items()if k!='keys'}
                assert hx(piece['keys'])==x['samples'][label]
                keys.extend(piece['keys'])
                paid.update({k:piece[k]for k in ('n','unique','goals')})
                paid.update(old=int(label[-1])*piece['n'],supported=piece.get('supported',0),matches=piece.get('matches',0))
                practices.append(dict(arm=v,step=i,domain=label[:-1],old=int(label[-1]),n=n['n'],goals=n['goals'],
                    unique=n['unique'],available=n['available'],supported=n.get('supported',''),matches=n.get('matches',''),fired=n.get('fired','')))
            assert len(keys)==paid['n']and len(set(keys))==paid['unique']
            assert x['n']==2*len(keys)
            sets[v].append(set(keys));records.update(keys)
            if i==1 and v not in 'VJ':
                initial=initial or x['pre']
                assert initial==x['pre']
            times=x['time'];sweeps=0 if v=='J'else 1 if v=='V'else 2
            need=2 if v in 'GE'else 0 if v=='J'else 1
            timing=dict(trained=times['train'],scoring=times['score'],internal=times['total'],
                  estimated_required=times['total']-(0 if not sweeps else times['score']*(1-need/sweeps)))
            fields=dict(**paid,updates=x['n']//16,inputs=x['inp'],targets=x['out'],padded=x['padded'],
                            score=x['score'],necessary_positions=x['score']*need//max(sweeps,1),**timing)
            total(totals,fields)
            if v in 'JV':fields.update(supported='',matches='')
            trials.append(dict(arm=v,step=i,**fields))
        if v in 'JV':totals.update(supported=0,matches=0);totals['supported']=totals['matches']=''
        summary.append(dict(arm=v,gpu=env['gpu'],unique_all=len(records),wall=proof['seconds'],verification=z['seconds'],**totals))
    for j,v in enumerate(arms):
        for w in arms[:j]:
            for i,(x,y)in enumerate(zip(sets[v],sets[w]),1):
                overlap.append(dict(a=v,b=w,step=i,n1=len(x),n2=len(y),common=len(x&y),jaccard=len(x&y)/len(x|y)))
    loc=OUT/m/('bank'+draw)/order/arms;loc.mkdir(parents=True,exist_ok=False)
    files={k:write(loc/(k+'.csv'),rows)for k,rows in dict(summary=summary,stages=trials,practices=practices,overlap=overlap).items()}
    print('done',put(loc/'audit.json',dict(receipts=receipts,files=files,code=sha(Path(__file__)),base=base,
           job=os.environ['SLURM_JOB_ID'],initial_prediction=initial)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
