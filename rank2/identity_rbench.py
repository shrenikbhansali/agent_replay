"""Assemble verified reward scores. Access assessment acceptances only after all locks."""
import json,os,sys
from pathlib import Path
import numpy as np
from rank2.identity_data import DIR,Table,require_locks,ROOT,sha,hid,check
from rank2.rbench_enroll import check as enrollment,ids,part
from rank2.rbench_bank import SUITES,load,norm
from rank2.rbench_score import process,OUT
from rank2.decision import save

TAGS=['l1','q17','q4','tulu']
TASKS=['livecodebench','mmlupro']
PRIMARY=DIR/'rbench_primary.json'

def matrices(task,rec):
    n,t=rec['rows'],len(rec['systems'])
    z=[];lens=[];reports={}
    for tag in TAGS:
        s,l,r=process(tag,task)
        assert (n,t)==s.shape==l.shape
        bank=json.loads((DIR/f'rbench_enc_{tag}.json').read_text())[task]
        fem=OUT/tag/task
        assert len(list(fem.glob('block*.npz')))==r['plan']['shards']
        assert bank['file']==r['plan']['source'] and bank['meta']==r['plan']['inputs']
        assert r['plan']['tokens']==bank['tokens']['tokens']
        assert r['parity']['correlation']>.98 and r['parity']['n']==48
        reports[tag]=r;z.append(s);lens.append(l)
    return np.stack(z,axis=2).astype(float),np.stack(lens,axis=2),reports

def data(task,bank,design,assess):
    if assess:require_locks()
    record=bank['suites'][task]
    ix,g,fmt=ids(bank,task)
    names=record['systems']
    scores,lengths,reports=matrices(task,record)
    assert design[task]['records']==reports
    v=load(task,names)
    def get(side):
        # Filter first. The JSON decoder stores every number as a string.
        items=[i for i,u in enumerate(g) if part(u)==side]
        lab=None
        if side=='select' or assess:
            lab=np.empty((len(items),len(names)))
            for i,k in enumerate(items):
                for j,data in enumerate(v):
                    r=data[ix[k]]
                    assert hid(norm(r['origin_query']))==g[k]
                    lab[i,j]=float(r['score'])
            assert np.isin(lab,[0.,1.]).all(),(task,'nonbinary')
        table=Table('rbench/'+task,task,names,TAGS,
             np.array([hid(task+'/'+str(ix[i])) for i in items]),
             np.array(['rbench:'+g[i] for i in items]),scores[items],lab)
        return table
    a,b=get('select'),get('assess')
    check(a,b)
    return a,b

def rbench(assess=False):
    if assess:require_locks()
    bank,z=enrollment()
    meta=json.loads(PRIMARY.read_text())
    assert meta['tasks']==TASKS and meta['enrollment']==sha(DIR/'rbench_enroll.json')
    pairs={}
    for s in TASKS:
        a,b=data(s,bank,meta['evidence'],assess)
        for side,d in zip(('select','assess'),(a,b)):
            ref=z['panels'][s][side]
            assert len(d.ids)==ref['n'] and len(set(d.groups))==ref['groups']
        pairs[a.name]=(a,b)
    return pairs

def technical(which):
    tasks={'primary':TASKS,'aux':SUITES[2:]}[which]
    bank,_=enrollment()
    logs={}
    for s in tasks:
        _,l,reports=matrices(s,bank['suites'][s])
        logs[s]=dict(records=reports,fit=int((l<=8192).all((1,2)).sum()),
            fit_tulu=int((l[:,:,TAGS.index('tulu')]<=2048).all(1).sum()))
    z=dict(job=os.environ['SLURM_JOB_ID'],tasks=tasks,code=sha(Path(__file__)),
        enrollment=sha(DIR/'rbench_enroll.json'),evidence=logs)
    save(Path(os.environ['RANK_PRIVATE'])/f'rbench_{which}.json',z)
    print('PASS',which,len(tasks)*len(TAGS))
if __name__=='__main__':technical(*sys.argv[1:])
