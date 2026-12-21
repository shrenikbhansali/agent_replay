"""Evaluate the reliable-field intervention, including whether both roles were learned."""
from cl_sourcekey import *
from cl_calls_report import point_tests,audit
from cl_calls_memory import extract
from cl_delta_report import DEST,save,grouped
from cl_visit import public,assignment
from roster_policy import scores,by_cycles
from collections import defaultdict
import argparse,numpy as np
def checked(meta):
    m,s,h,b,f,r=[meta[n]for n in ('model','seed','h','branch','first','role')]
    src=target(m,s,h,b,f,r);d=loads(src/'complete.json')
    assert all(d[k]==v for k,v in meta.items())
    assert sha(STAMP)==d['proof']and sha(inputfile(s,'tokens_'+m))==d['tokens']
    assert all(sha(src/'code'/fi)==val for fi,val in loads(src/'hashes.json').items())
    assert loads(src/'environment.json')['target']=='full'
    parent=folder(m+'full',s,h,BEFORE[b])
    assert parent.name==d['parent']and sha(parent/'complete.json')==d['parent_sha']
    assert all(sha(src/file)==d[name]for name,file in [('curve','curve.npy'),('adapter','adapter/adapter_model.safetensors'),
        ('scores','scores.npy'),('answers','answers.json')])
    tag0=sample(b,f,r)
    t=d['train'];a=d['counts']
    assert t['fp']==fp(records(s,tag0))and t['rows']==B*STEPS and t['batches']==a['steps']==STEPS
    u=loads(inputfile(s,'tokens_'+m))['audit'][tag0]
    assert (t['tokens'],t['scored'],t['pad'])==(u['tokens'],u['scored'],u['padded'])
    assert t['tokens']==a['train']and t['pad']==a['train_padded']
    tr=np.load(src/'curve.npy',allow_pickle=False)
    assert tr.shape==(STEPS,2) and np.isfinite(tr).all()
    test=fetch(s,'test');conf=records(s,testfile(b,f))
    assert fp([q['prompt']for q in test]+conf)==d['test']
    assert sha(pick(s,'probes'))==d['probes']
    words=loads(src/'answers.json')
    gen=d['generated']
    assert gen['rows']==len(words['words'])==len(words['ids'])==2560
    cut=[d['eos']not in x for x in words['ids']]
    assert gen['truncated']==sum(cut)
    assert all(0<len(x)<=56 and (not ended or len(x)==56)for x,ended in zip(words['ids'],cut))
    assert gen['generated']==sum(len(x)if last else x.index(d['eos'])+1 for x,last in zip(words['ids'],cut))
    z=np.load(src/'scores.npy',allow_pickle=False)
    assert z.shape==(1920,2)and np.isfinite(z).all() and d['scoring']['scored']==z[:,1].sum()
    check_eval_count(d,t,a,gen)
    spec=fetch(s,'schema')
    assert d['scoring']['fp']==fp([(q['prompt'],y)for q in fetch(s,'probes')for y in candidates(q,spec)])
    conflict=records(s,'truth_'+b)
    other='account'if r=='customer'else'customer'
    tests=[]
    for i,q in enumerate(conflict):
        assert conf[i]==pair(f,q['q']['name'],fetch_name(s,b,q['acct']),q['q']['prompt'])
        j=i+len(test)
        pred=None if cut[j]else execute(q['q'],spec,words['words'][j])
        assert q[r]!=q[other]
        tests.append(dict(**meta,i=i,tool=q['q']['tool'],own=int(pred==q[r]),other=int(pred==q[other]),
                          valid=int(pred is not None),truncated=int(cut[j])))
    assert len(tests)==320
    cost=dict(**meta,run=src.name,seconds=d['seconds'],train_s=d['train_s'],probe_s=d['probe_s'],
              decode_s=d['decode_s'],early=tr[:128,0].mean(),final=tr[-128:,0].mean(),peak=d['peak_mib'],**a)
    return words['words'][:2240],cut[:2240],z,cost,tests
@lru_cache(None)
def fetch_name(s,b,i):return fetch(s,'people')[PERIOD[b]][i]
def check_eval_count(d,t,a,gen):
    extra=a['eval']-d['scoring']['tokens']-gen['input']-gen['generated']+gen['rows']
    # The fast loss check forwards one batch through the decoder once.
    assert 0<extra<=B*t['max_length']

def summarize(s,h,words,cut,z):
    spec=fetch(s,'schema')
    programs,obs=extract(spec,fetch(s,'probes'),z)
    data=list(point_tests(s,h,{},fetch(s,'test'),spec,words,cut,programs,fetch(s,'truth')))
    implicit=[u for u in data if u['team']=='primary'and u['kind']=='implicit']
    assert len(implicit)==640
    def fraction(team='primary',kind='implicit',field='correct'):
        return np.mean([u[field]for u in data if u['team']==team and u['kind']==kind])
    pub=public(s);truth=assignment(s,h)
    w,_=scores({k:spec[k]for k in BASE},pub['roster'],pub['names'],obs)
    chosen=by_cycles(w).argmax(1)
    correct=pub['index'][truth]==pub['index'][chosen]
    return dict(implicit=fraction(),single=fraction(kind='single'),explicit=fraction(kind='explicit'),
        validity=fraction(field='valid'),slot=fraction(field='slot'),raw=fraction(field='render_raw'),
        centered=fraction(field='render_center'),roster=correct.mean(),profiles=correct.all(1).mean(),
        current=fraction(team='current'),familiar=fraction(team='familiar'),fresh=fraction(team='fresh')),implicit

def comparison(x,y):
    assert len(x)==len(y)==640 and all(a['idx']==b['idx']for a,b in zip(x,y))
    return dict(both=np.mean([a['correct']and b['correct']for a,b in zip(x,y)]),
            same=np.mean([bool(a['valid']and a['choice']==b['choice'])for a,b in zip(x,y)]),
            both_center=np.mean([a['render_center']and b['render_center']for a,b in zip(x,y)]))

MEAS='implicit single explicit validity slot raw centered roster profiles current familiar fresh both same both_center'.split()
def collect(m,seeds,label):
    logs=defaultdict(list)
    dest=DEST/('sourcekey_'+m+label)
    for s in seeds:
        refs={}
        for checkpoint in ('initial','shuffle','steady','familiar'):
            x=[];rates=[]
            for h in (0,1):
                a,b,c,charge=audit(m+'full',s,h,checkpoint,fetch(s,'test'),fetch(s,'probes'),fetch(s,'schema'))
                rate,choices=summarize(s,h,a,b,c)
                x.append(choices);rates.append(rate)
            result={field:np.mean([v[field]for v in rates])for field in rates[0]}
            result.update(comparison(*x))
            logs['baselines'].append(dict(model=m,seed=s,stage=checkpoint,**result))
            refs[checkpoint]=result
        for b,f,k in product(BEFORE,KEYS,KEYS):
            x=[];rates=[]
            for h in (0,1):
                info=dict(model=m,seed=s,h=h,branch=b,first=f,role=k)
                a,c,z,charge,extra=checked(info)
                rate,choices=summarize(s,h,a,c,z)
                rate.update({field:np.mean([w[field]for w in extra])for field in ['own','other','valid','truncated']})
                rate.update(early=charge['early'],final=charge['final'])
                logs['agents'].append(dict(**info,**rate))
                logs['costs'].append(charge);logs['conflicts'].extend(extra)
                x.append(choices);rates.append(rate)
            result={field:np.mean([v[field]for v in rates])for field in rates[0]}
            result.update(comparison(*x))
            result.update(from_start=result['implicit']-refs[BEFORE[b]]['implicit'],
                          from_single=result['implicit']-refs[SCHEDULE[b]]['implicit'])
            logs['by_order'].append(dict(model=m,seed=s,branch=b,first=f,role=k,**result))
            print('checked',m,s,b,f,k,*(round(result[v],4)for v in ('implicit','own','other','explicit')),flush=True)
    metrics=[*MEAS,*'own other valid truncated early final from_start from_single'.split()]
    logs['by_seed']=list(grouped(logs['by_order'],['model','seed','branch','role'],metrics))
    logs['ref_mean']=list(grouped(logs['baselines'],['model','stage'],MEAS,True))
    for name,source,keys in [('order','by_order',['model','branch','first']),('role','by_seed',['model','branch'])]:
        means=list(grouped(logs[source],[*keys,'role'],metrics,True))
        logs[name+'_mean']=means
        block=defaultdict(dict)
        for row in logs[source]:block[tuple(row[v]for v in [*keys,'seed'])][row['role']]=row
        diffs=[]
        for group,tbl in block.items():
            a=tbl['customer'];b=tbl['account']
            diffs.append(dict(**dict(zip([*keys,'seed'],group)),**{k:a[k]-b[k]for k in metrics}))
        logs[name+'_diff']=diffs
        logs[name+'_effects']=list(grouped(diffs,keys,metrics,True))
        for r in logs[name+'_effects']:
            for term in ('implicit','centered','roster','own','both'):
                vals=[d[term]for d in diffs if all(r[v]==d[v]for v in keys)]
                assert len(vals)==len(seeds)
                r[term+'_positive']=sum(z>1e-12 for z in vals)
    for branch in BEFORE:
        cells=[r for r in logs['order_mean']if r['branch']==branch]
        gap=max(abs(d['own'])for d in logs['order_effects']if d['branch']==branch)
        mastery=min(row['own']for row in cells)
        explicit=min(row['explicit']for row in cells)
        eligible=int(gap<=.05+1e-9 and mastery>=.9 and explicit>=.95)
        z=dict(model=m,branch=branch,eligible=eligible,max_gap=gap,worst_own=mastery,worst_explicit=explicit)
        logs['match'].append(z)
        print(z)
    for key,arr in logs.items():save(dest/(key+'.csv'),arr)
    for r in logs['role_effects']:
        print(r['branch'],*[round(r[t],5)for t in 'implicit implicit_min implicit_max own centered roster both'.split()])
    print('verified dual prompts',m,len(logs['costs']),len(logs['conflicts']),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['olmo1','olmo7'])
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    p.add_argument('--label',default='')
    a=p.parse_args()
    assert a.label or tuple(a.seeds)==SEEDS
    collect(a.model,a.seeds,a.label)

