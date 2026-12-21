"""Commit to predicted actions from visible names and requests before argument generation."""
from api_data import ROOT,OUT,sha,read,write,fn
from api_bank import completed,verify
import numpy as np,re,sys
from collections import Counter
GUIDES=('olmo1','olmo7','olmo13','lex')
def planfile(split):return OUT/f'plan266_{split}.json'
def words(s):
    return re.findall(r'[a-z0-9]+',s.lower())
def overlap(q,k):
    a=set(words(q));b=set(words(k))
    return len(a&b)/max(1,len(b))**.5
def lexical(x):return [[overlap(x[p],k)for k in x['tools']]for p in ('first','q')]
def organize(order):
    a,b=order
    i,j=b[:2]
    h=next(k for k in a if k!=i and k!=j)
    return [h,i,j]+[k for k in a if k not in (h,i,j)]
def prepare(split):
    p=fn(split,'tasks');data=read(p);scores={};files={}
    for model in GUIDES[:-1]:
        d=completed(f'api265rank_{split}_{model}')
        verify(d,['api_rank.py','skill_prior.py','api_data.py','lmcore.py'])
        st=read(d/'done.json')
        assert st['tasks']==sha(p)and st['rows']==len(data)and st['score']==sha(d/'scores.npy')
        files[d.name]=st['score']
        scores[model]=np.load(d/'scores.npy')
    scores['lex']=np.array([lexical(x)for x in data.values()])
    rank={k:np.argsort(-v,axis=2,kind='stable').tolist()for k,v in scores.items()}
    plan={}
    for i,u in enumerate(data):
        orders={k:r[i]for k,r in rank.items()}
        picks=sorted({j for a,b in orders.values()for j in b[:3]})
        plan[u]=dict(orders=orders,picks=picks)
    write(planfile(split),dict(plan=plan,tasks=sha(p),scores=files))
    print('plans',len(plan),'probes',sum(len(z['picks'])for z in plan.values()),Counter(len(z['picks'])for z in plan.values()))
def statistics(split):
    data=read(fn(split,'tasks'));y=read(fn(split,'y'));plan=read(planfile(split))['plan']
    for guide in GUIDES:
        s=[]
        for u,x in data.items():
            order=plan[u]['orders'][guide]
            h,i,j=organize(order)[:3]
            a=x['tools'].index(y[u]['first'])
            truth=set(x['tools'].index(t['name'])for t in y[u]['answer'])
            w=[k for k in order[1]if k!=a][:2]
            s.append([a==order[0][0],a==h,truth=={i,j},truth==set(w),a==h and truth=={i,j},len(truth&{i,j})/2])
        print(guide,np.round(np.mean(s,0),4))
if __name__=='__main__':
    prepare(sys.argv[1])
    if sys.argv[1]=='dev':statistics('dev')
