"""Can personalized practice outside the old population improve responsiveness to old identities?"""
from cl_label import *
from cl_travel_report import output
from cl_newclients_report import audit as initial_audit,calibrate,assess,decision,execute
from cl_delta_report import save,grouped,DEST
import argparse
def audit(m,s,h,k):
    if k not in VARIANTS:
        cost,z=initial_audit(m,s,h,k)
        cost['restore']=int(k!='warm')
        return cost,z
    p=locate(m,s,h,k)
    a=load(p/'complete.json')
    assert tuple(a[key] for key in ('model','seed','h','arm'))==(m,s,h,k)
    assert a['corpus']==sha(FEED)and a['proof']==sha(PROOF)
    assert all(sha(p/'code'/t)==x for t,x in load(p/'hashes.json').items())
    assert a['answers']==sha(p/'answers.json')and a['scores']==sha(p/'scores.npz')
    assert a['adapter']==sha(p/'adapter/adapter_model.safetensors')
    assert sha(p/'curve.npy')==a['curve']
    arr=np.load(p/'curve.npy',allow_pickle=False)
    assert arr.shape==(N,2)and np.isfinite(arr).all()
    y=proof(s,h,k);log=training(s,h,k)
    assert y['train']==fp(log)==a['train']['fp']and a['train']['rows']==len(log)==int(y['rows'])
    assert a['train']['batches']==a['counts']['steps']==N
    assert a['train']['tokens']==a['counts']['train'] and a['train']['pad']==a['counts']['train_padded']
    if k!='warm':
        old=locate(m,s,h,'batch')
        assert a['parent']==old.name and a['parent_sha']==sha(old/'complete.json')
        assert load(old/'hashes.json').items()<=load(p/'hashes.json').items()and a['exact_restore']
    other=proof(s,1-h,k)
    assert y['prompts']==other['prompts']and ((y['train']==other['train'])==(k not in ('warm','replay')))
    questions=tests(s)
    assert a['prompts']==fp([q['request']for q in questions])and y['eval']==a['eval']==test_fp(s)
    c=load(p/'answers.json')
    words=c['words'];ids=c['ids'];cut=np.array([a['eos'] not in z for z in ids])
    assert len(words)==len(ids)==len(questions)==4096
    assert all(0<len(v)<=40 for v in ids)and cut.sum()==a['generated']['truncated']
    assert all(len(v)==40 for v,x in zip(ids,cut)if x)
    with np.load(p/'scores.npz',allow_pickle=False) as v:data=dict(v)
    assert all(np.isfinite(v).all()and len(v)==len(questions)for v in data.values())
    assert a['scoring']['rows']==2*len(words)and np.all(data['full']<.01)and np.all(data['length']>1)
    assert np.all(data['skips']<data['length'].min(1))
    assert a['fresh']==sha(p/'fresh.json')and a['transfer']==y['transfer']==fp(imagined(s))
    extra=load(p/'fresh.json')
    assert len(extra['words'])==len(extra['ids'])==5120
    assert sum(a['eos']not in v for v in extra['ids'])==a['extra']['truncated']
    cost=dict(model=m,seed=s,h=h,arm=k,run=p.name,seconds=a['seconds'],train_s=a['train_s'],decode_s=a['decode_s'],
        score_s=a['probe_s'],peak=a['peak_mib'],truncated=int(cut.sum()),eligible=len(words),
        scored=a['train']['scored'],reload='',restore=a['exact_restore'],**a['counts'])
    return cost,dict(words=words,ids=ids,cut=cut,**data)
def collect(m,arms,seeds,label):
    dest=DEST/f'fieldlabel_{m}{label}'
    logs=defaultdict(list)
    for s in seeds:
        initial={};base_obs={};first={}
        for k in arms:
            trials=[]
            for h in (0,1):
                cost,z=audit(m,s,h,k)
                logs['cost'].append(cost)
                if k in VARIANTS:
                    source=locate(m,s,h,k)
                    f=load(source/'fresh.json');eos=load(source/'complete.json')['eos']
                    for question,word,token in zip(imagined(s),f['words'],f['ids']):
                        pick=output(question['options'],word,eos not in token)
                        for slot in ('traveler','coordinator'):
                            different=question['traveler']!=question['coordinator']
                            target=question[slot] if not question['view'].startswith('old_')else policy(s,h)[question['user'],question['domain']]
                            hit=pick==target
                            for group in ['all']+(['conflict']if different else []):
                                logs['imagined'].append(dict(seed=s,h=h,arm=k,slot=slot,group=group,
                                    view=question['view'],user=question['user'],domain=question['domain'],j=question['j'],
                                    flip=question['flip'],valid=int(pick>=0),correct=int(hit)))
                v,raw,evidence=assess(m,s,h,k,z)
                for r in raw:
                    if r['team']=='old'and r['view']=='flex':
                        logs['actions'].append(r)
                items=[u for u in calibrate(s,evidence)if u['n']==16 and u['reference']=='center']
                pred={}
                for a in items:
                    pair=a['user'],a['domain']
                    if a['method']=='name':pred[pair]=int(a['estimate'])
                    target=policy(s,h)[pair]
                    logs['keys'].append(dict(seed=s,h=h,arm=k,**a,target=target,correct=int(target==a['estimate'])))
                if k=='warm':first[h]=pred
                assert len(pred)==len(first[h])==16
                prog,_=execute(s,h,pred)
                logs['programs'].append(dict(seed=s,h=h,arm=k,**prog))
                for i,r in enumerate(v):
                    if k=='warm':initial[h,i]=r['both']
                    a=initial[h,i]
                    r.update(lost=int(a and not r['both']),gained=int(not a and r['both']),initial=int(a))
                    logs['cases'].append(r)
                picks=decision(s,z)[1]
                if k=='warm':base_obs[h]=picks
                trials.append(picks)
                for i,t in enumerate(tests(s)):
                    if t['view']!='flex':continue
                    u,d=t['user'],t['domain'];old=t['team']=='old'
                    answer=policy(s,h)[u,d];choice=int(picks[i])
                    if old:
                        prior=int(base_obs[h][i]);correct=int(answer==choice)
                        recovered=int(first[h][u,d]==answer)
                        logs['old'].append(dict(seed=s,h=h,arm=k,domain=d,client=u,price=1-answer,idx=i,
                            correct=correct,initial=int(prior==answer),prior_score=recovered,
                            lost=int(prior==answer and not correct),gained=int(prior!=answer and correct),
                            choice=choice,valid=int(choice>=0),change=correct-int(prior==answer)))
                    elif k=='rename':
                        truthful=policy(s,h)[shifted(s,u,-3),d]
                        logs['oracle'].append(dict(seed=s,h=h,user=u,domain=d,i=i,aligned=int(choice==truthful),
                            original=int(choice==answer)))
            for i,t in enumerate(tests(s)):
                if t['team']!='old'or t['view']!='flex':continue
                key=t['user'],t['domain']
                a,b=[policy(s,h)[key]for h in (0,1)]
                assert a+b==1
                x,y=int(trials[0][i]),int(trials[1][i])
                ok=(int(a==x)+int(b==y))/2
                twin_base=(int(a==base_obs[0][i])+int(b==base_obs[1][i]))/2
                valid=x>=0 and y>=0
                if valid:assert (x==y)==(ok==.5)
                logs['twins'].append(dict(seed=s,arm=k,i=i,user=key[0],domain=key[1],left=x,right=y,
                    score=ok,both_correct=int(ok==1),both_wrong=int(ok==0),same=int(x==y),both_valid=int(valid),
                    initial=twin_base,from_half=int(twin_base==.5),change=ok-twin_base))
            print('checked',s,k,flush=True)
    specifications=[
        ('imagined','transfer',['arm','slot','group','view'],['correct','valid']),
        ('old','full',['arm'],['correct','initial','lost','gained','change','valid']),
        ('old','priority',['arm','price'],['correct','initial','lost','gained','change']),
        ('old','task',['arm','domain'],['correct','initial','lost','gained','change']),
        ('old','prior',['arm','prior_score'],['correct','initial','lost','gained','change']),
        ('twins','response',['arm'],['score','both_correct','both_wrong','same','both_valid','initial','change']),
        ('twins','history',['arm','from_half'],['score','both_correct','both_wrong','same','initial','change']),
        ('keys','identification',['arm','method'],['correct']),
        ('cases','choices',['arm','team','view'],['success','both','initial','lost','gained','valid','name_chosen']),
        ('oracle','renamed',[],['aligned','original'])]
    for key,pattern,columns,fields in specifications:
        if not logs.get(key):continue
        per=list(grouped(logs[key],columns+['seed'],fields))
        logs[pattern+'_split']=per
        logs[pattern+'_mean']=list(grouped(per,columns,fields,True))
        if pattern in ('full','choices','response'):
            comparisons=[]
            index={tuple(r[j]for j in ['seed',*columns]):r for r in per}
            for r in per:
                for ref in arms:
                    q=index[tuple([r['seed'],ref,*[r[j]for j in columns[1:]]])]
                    comparisons.append(dict(seed=r['seed'],base=ref,**{k:r[k]for k in columns},**{k:r[k]-q[k]for k in fields}))
            logs[pattern+'_pairs']=comparisons
            logs[pattern+'_effects']=list(grouped(comparisons,['base',*columns],fields,True))
    for r in logs['full_mean']:
        print('old',r['arm'],*[round(100*r[k],2)for k in ('correct','correct_min','correct_max','change','lost','gained')])
        a,=[x for x in logs['response_mean']if x['arm']==r['arm']]
        assert abs(a['score']-r['correct'])<1e-8
    for p,rows in logs.items():
        if rows:save(dest/(p+'.csv'),rows)
    print('verified',len(logs['cost']),'generators',len(logs['twins']),'paired displays',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=('olmo1','olmo7'))
    args=p.parse_args()
    collect(args.model,['warm','batch',*VARIANTS],SEEDS,'')
