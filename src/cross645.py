"""Two practice choices, two installations. Evaluate an announced policy and every fixed choice."""
import sqlite3,sys,os,collections,itertools
import score630 as course
import play632 as update
from score630 import ROOT,Path,hx,sha,put,load,data,lib,np,write,trend,play,sim,choose
from play632 import fit
OUT=ROOT/'results/program/645'
MEASURES=('win','at15','steps','manual','model_calls','inputs','outputs','invalid','called','wrong_routine')
def sources(m,d,c,j,n,context,decode,loc):
    assert n in fit.STEPS
    f=fit.config(m,d,'32')
    where,ledger,lock=fit.access(f,j)
    assert all(fee['budget']['unique']==fee['budget']['fresh']for fee in ledger.values())
    actor={};links={'fit':lock}
    for v in ('N','A','B','M'):
        if v=='N':
            direct,links[v]=play.certified(play.options(m,d,'menu'))
        else:
            direct,links[v]=update.certified(update.options(m,d,'32',j,v+str(n)))
        actor[v]={r['case']:r for r in direct}
        assert len(direct)==len(actor[v])==120
    a=sim.config(m,c,decode,loc)
    info,paths,links['proposal']=sim.checked(a)
    assert set(actor['N'])==set(info['questions'])
    plan={};proposals={}
    for mem in '0LRU':
        arm=choose.name(context,'J',mem)
        for case,x in info['questions'].items():
            decision=info['trials'][arm][case];effect=paths[decision]
            kind=info['calls'][decision]['form']
            code=kind['code']if kind else None
            msg=info['msgs'][info['routes'][arm][case]]
            assert all(e['first']==effect['first']==x['reset']and e['mission']==effect['mission']==hx(x['q'])and e['case']==case
                   for e in [actor[v][case]for v in actor])
            if decode=='syntax':assert kind
            proposals[mem,case]=(kind,msg)
            for h in 'EABJ':
                available=choose.history(context,h)[0];use=code in available
                if use:assert available[code]['steps']==kind['steps']
                plan[mem,h,case]=(use,effect if use else None)
    keys=list(info['questions'])
    meta,links['meta']=course.proofs()
    _,desc=lib.audit.enrolled()
    samples=[]
    for mem,h in [('P','P')]+list(itertools.product('0LRU','EABJ')):
        for case in keys:
            if mem=='P':use=False;kind=None;msg=dict(inputs=0,outputs=0)
            else:
                use,effect=plan[mem,h,case];kind,msg=proposals[mem,case]
            correct=bool(kind and lib.label(kind)[0]==lib.audit.triple(desc[case])[0])
            for v in actor:
                obj=effect if use else actor[v][case]
                nstep=obj['steps'];w=obj['win']
                assert nstep<=50 and w in (0,1)
                mcall=0 if use else nstep
                samples.append(dict(case=case,role=meta['roles'][case],room=desc[case]['room'],memory=mem,installed=h,practice=v,
                   win=w,at15=int(w and nstep<=15),steps=nstep,manual=int(not use),model_calls=mcall+int(mem!='P'),
                   inputs=msg['inputs']+(0 if use else obj['inputs']),outputs=msg['outputs']+(0 if use else obj['outputs']),
                   invalid=obj['invalid'],called=int(use),wrong_routine=int(use and not correct)))
    return keys,samples,links,ledger
def changes(table):
    def pair(h,v):return table[h,v]
    for h in 'EABJ':
        yield h+'_A-B',pair(h,'A')-pair(h,'B')
        for v in 'ABM':yield h+'_'+v+'-N',pair(h,v)-pair(h,'N')
    switch=pair('B','A')-pair('B','B')-pair('A','A')+pair('A','B')
    yield 'switch',switch
    policies={v:(pair('A',v)+pair('B',v))/2 for v in 'ABMN'}
    policies['unavailable']=(pair('A','B')+pair('B','A'))/2
    policies['enabled']=(pair('A','A')+pair('B','B'))/2
    assert np.array_equal(2*(policies['unavailable']-policies['enabled']),switch)
    assert np.array_equal(2*(policies['unavailable']+policies['enabled']),2*(policies['A']+policies['B']))
    for x in ('A','B','M','N','enabled'):yield 'policy-'+x,policies['unavailable']-policies[x]
    for k,z in policies.items():yield 'value_'+k,z
def summarize(keys,rows,decode):
    by={(x['memory'],x['installed'],x['practice'],x['case']):x for x in rows}
    assert len(by)==len(rows)==17*4*120
    outcomes=[];scores=[]
    for g,roles in [('all','EAB'),('early','E'),('later','AB'),('A','A'),('B','B')]:
        subset=[k for k in keys if by['P','P','N',k]['role']in roles]
        rooms=[by['P','P','N',k]['room']for k in subset]
        weights,omit=trend.plan(rooms,course.SEED)
        for mem in 'P0LRU':
            table={}
            for h,v in itertools.product('P'if mem=='P'else'EABJ','NABM'):
                arr=np.array([[by[mem,h,v,k][metric]for metric in MEASURES]for k in subset])
                table[h,v]=arr[:,0]
                stats=dict(zip(MEASURES,map(int,arr.sum(0))))
                outcomes.append(dict(group=g,n=len(subset),rooms=len(set(rooms)),memory=mem,installed=h,practice=v,**stats))
                if v!='N':assert stats['manual']==outcomes[-1-('NABM'.index(v))]['manual']
            if mem=='P':continue
            if decode=='syntax':assert all(np.array_equal(table['J','N'],table['J',v])for v in 'ABM')
            series=dict(changes(table))
            mat=np.array(list(series.values())).T
            quant=np.quantile(weights@mat,[.025,.975],axis=0)
            loss=omit@mat
            for i,label in enumerate(series):
                values=mat[:,i]
                scores.append(dict(group=g,n=len(subset),rooms=len(set(rooms)),memory=mem,contrast=label,
                    estimate=values.mean(),lo=quant[0,i],hi=quant[1,i],minimum=loss[:,i].min(),maximum=loss[:,i].max(),
                    up=int((values>0).sum()),down=int((values<0).sum())))
    return dict(outcomes=outcomes,effects=scores,cases=rows)
def run(m,d,c,j,quantity,memory,decode='syntax',loc='fixed'):
    n=int(quantity);context=int(memory);assert context in (8,32)
    keys,rows,refs,ledger=sources(m,d,c,j,n,context,decode,loc)
    tables=summarize(keys,rows,decode)
    out=OUT/m/j/decode/loc/quantity/memory
    out.mkdir(parents=True,exist_ok=False)
    files={k:write(out/(k+'.csv'),v)for k,v in tables.items()}
    print('verified',put(out/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],args=sys.argv[1:],keys=hx(keys),files=files,
      links=refs,ledger=ledger,code={p.name:sha(p)for p in map(Path,[__file__,ROOT/"notes/644_pre.md",course.__file__,fit.__file__,update.__file__])})))
    doc=ROOT/'notes/644_pre.md'
    print('plan',sha(doc))
    for r in tables['effects']:
        if r['group']in ('later','all')and r['memory']=='L'and r['contrast']in ('switch','policy-A','policy-B','policy-M','policy-N'):
            print(r['group'],r['contrast'],*[round(r[k]*100,2)for k in ('estimate','lo','hi')])
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
