"""Audit the four forecast scores and aggregate macro losses over the named tasks."""
from rank2.source_transfer import ROOT,sha,TASKS
from pathlib import Path
from math import isclose
from statistics import mean
from collections import defaultdict
import json,sys,shutil

def report(job=None):
    out=ROOT/'rank2/evidence/transfer'
    source=out
    if job:
        source=ROOT/'.bench/rank2'/job
        log,=(source.parent/'logs').glob(f'*-{job}.log')
        assert f'COMPLETE {job}' in log.read_text()
    estimates=defaultdict(list)
    def eq(a,b):assert isclose(a,b,rel_tol=0,abs_tol=1e-12)
    for task in TASKS:
        path=out/f'{task}_transfer.json'
        data=json.loads(path.read_text())
        p=source/f'{task}_forecast_score.json'
        z=json.loads(p.read_text())
        if job:assert z['job']==job
        assert z['task']==task and z['main']==sha(path) and z['lock']==data['lock']
        c=data['curve']
        eq(z['bands']['ci95'],c['bootstrap']['uniform95'])
        assert z['bands']['ci9875']>=z['bands']['ci95']
        assert len(z['certified_reversals'])==sum(r['weakest_reversal']>z['bands']['ci9875'] for r in c['pairs'])
        t=c['t'];u=c['utility']
        for origin,item in z['forecasts'].items():
            assert item['all']==(t-1)*len(c['pairs'])
            estimates[origin,'sign_error'].append(item['errors']/item['all'])
            estimates[origin,'curve_mae'].append(item['mae'])
            for k in [2,8,t]:
                for method,res in item['results'][str(k)].items():
                    loss=max(v[k-1] for v in u)-mean(u[i][k-1] for i in res['chosen'])
                    eq(loss,res['loss'])
                    assert (loss<1e-13)==res['hit']
                    name=f'{method}_at_{k if k!=t else "full"}'
                    estimates[origin,name].append(loss)
                    estimates[origin,name+'_hit'].append(res['hit'])
        v=z['intervention']
        eq(v['gain'],data['results']['96']['primary']['gain'])
        for a in ['gain','pilot','pilot_error','zero_error','source_sign_correct','pilot_sign_correct']:
            estimates['intervention',a].append(v[a])
        for name,q in v['predictions'].items():
            for m in ('regret','switch','disagree','utility','spent','completed'):
                a=q[m];eq(a['actual'],data['results']['96']['methods'][name][m]);eq(a['error'],abs(a['actual']-a['forecast']))
                estimates['policy_'+name,m+'_mae'].append(a['error'])
        if job:shutil.copyfile(p,out/p.name)
        print(task,z['worst_k'],round(100*z['bands']['ci9875'],3))
    result=defaultdict(dict)
    for (origin,key),v in estimates.items():
        assert len(v)==4
        result[origin][key]=mean(v)
    return dict(result)

if __name__=='__main__':
    r=report(*sys.argv[1:])
    for name in ['source','pilot','shrunk','selection','intervention']:
        print(name,{k:round(v*100,4) for k,v in r[name].items() if k.startswith(('at_k','sign','curve')) or name=='intervention'})
    p=ROOT/'rank2/evidence/transfer/macro.json'
    if len(sys.argv)>1:p.write_text(json.dumps(r,indent=2)+'\n')
    else:assert json.loads(p.read_text())==r
