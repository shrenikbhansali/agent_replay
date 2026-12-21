"""398. A common utility for an SQL program, independent of the procedure that proposed it.
Logistic ranking on pairs of observable positives and certified negatives. Constant preference is impossible."""
from lessons398 import ROOT,OUT,read,write,BOOK,ready,sha,verified_archive
from edits396 import SETS,make,qinfo,normalize
from treeops import parse,exp,render
from scipy.optimize import minimize
from scipy.special import expit
import numpy as np,math,sys,re,itertools,functools,collections,time
SET='edits'
VALUES={'equal':0.,'gate':math.log(5),'strong':3.}
COMBOS={'actual':['actual'],'synthetic':['synthetic'],'next':['next'],'prefix':['actual','synthetic'],
        'joint':['actual','synthetic','next']}
GROUPS=('base','fourth','edits','often')
OPS=('count','distinct','max','min','avg','sum','order by','group by','limit','having','where','like','between','join','not','and',' or ','except','union','intersect')
@functools.lru_cache(16000)
def traits(question):
    a,o,w=qinfo(question)
    q=normalize(question)
    add=np.array([bool(re.search(r'\b(?:'+s+r')\b',q))for s in [
        'and','as well as','or','who','what','which','all','list','id|ids|identifier|identifiers','name|names',
        'first','last','type|types','total','age','number','any','many','information|detail|details','both',
        'average|mean','max|maximum|min|minimum','all the|all of','number of|count|how many','different|unique|distinct',
        'names? and','each|per|every','most|least','along with|together with|alongside|corresponding|including',
        'show|give|find|return','ordered|order|alphabetical|increasing|decreasing|sort']])
    c=q.count(' and ');m=question.count(',')
    return q,np.r_[a,add,[c==0,c==1,c>1,m==0,m==1,m>1,len(w)<9,len(w)>=16]],w
def stem(t):
    if len(t)>4 and t.endswith('ies'):return t[:-3]+'y'
    return t[:-1]if t.endswith('s')and len(t)>3 else t
def tokens(t):return [stem(u)for u in re.findall(r'[a-z]+|\d+',re.sub('([a-z])([A-Z])',r'\1 \2',t).lower())]
@functools.lru_cache(27000)
def feature(question,sql,st):
    q,b,ww=traits(question)
    sq=normalize(sql.replace('*',' allcolumns '));words=set(sq.split())
    p=parse(sql)
    cols=p.expressions if p is not None else []
    want=tokens(question);w=set(want)
    hits=[];order=[];roles=[];coltokens=[];score=[]
    useful=[t for t in cols if t is not None]
    for i,x in enumerate(useful):
        names=[t for y in x.find_all(exp.Column)for t in tokens(y.name)]
        role=x.this if isinstance(x,exp.Alias)else x
        fields=tokens(role.key)if isinstance(role,exp.AggFunc)else []
        allw=set(names+fields)
        keys=allw&w
        hits.append(int(bool(keys)))
        coltokens.append(allw)
        roles.append(role.key)
        score.append(len(keys)/max(1,len(allw)))
        alias={'max':r'max|maximum|greatest|largest|highest|most','min':r'min|minimum|smallest|lowest|least',
               'count':r'number|count|how many|quantity','avg':r'average|mean|avg','sum':r'sum|total'}
        querypos=[want.index(t)for t in keys]
        if role.key in alias:
            mt=re.search(r'\b(?:'+alias[role.key]+r')\b',q)
            if mt:querypos.append(len(q[:mt.start()].split()))
        order.append(min(querypos)if querypos else None)
    n=len(cols);k=max(n,1)
    used=set.union(set(),*coltokens)
    inv=sum(x>y for x,y in itertools.combinations([v for v in order if v is not None],2))
    pats=[int(bool(re.search(r'\b'+op.strip()+r'\b',sq)))for op in OPS]
    nout,rows,c=map(int,st[1:])
    kind=np.asarray(pats+[len(words)/30.,sq.count('select')>1,sq.count('join')>1,n==0,n==1,n==2,n==3,n>=4,
        'star'in roles,'column'in roles,roles==['column'],roles==['count'],roles==['star'],
        'count'in roles,roles.count('column')>=2,roles[0]=='count'if n else 0,'order by'in sq and 'limit'in sq,
        'group by'in sq and 'count'in roles,'count distinct'in sq,'allcolumns'in words,
        bool(nout>1),rows==0,rows==1,rows>1,c==1,c==2,c>2],float)
    details=[math.log1p(rows),math.log1p(c),math.log1p(len(words)),len(w&words)/max(1,len(w)),len(w&words)/max(1,len(words)),
        len(w&used)/max(1,len(w)),len(w&used)/max(1,len(used)),len(w&used),len(used-w),sum(score)/k,
        sum(hits)/k,sum(hits),n-sum(hits),int(all(hits)),inv,min(inv,1),int(inv==0 and len([v for v in order if v is not None])>1),
        int('id'in used)-int('id'in w),int('name'in used)-int('name'in w),
        int('id'in used and 'id'in w),int('name'in used and 'name'in w),int(n==question.count(',')+1+q.count(' and ')),
        len(set(tokens(sql))&w)/max(1,len(w)),bool(order and order[0]is not None),bool(hits and hits[0]),bool(hits and hits[-1])]
    return np.r_[kind,.6*np.array(details),.24*np.outer(b,kind).ravel()].astype(np.float32)
def feat(q,record):
    s,m=record;assert s and m[0]=='ok'
    return feature(q,s,tuple(m))
def examples(v,book,key):
    pairs=[];weights=[]
    for u,r in book.items():
        if not r[key]:continue
        q=v['work'][u]['q']
        pos=feat(q,r['approved'])
        for neg in r[key]:
            pairs.append(pos-feat(q,neg));weights.append(1./len(r[key]))
    return np.stack(pairs),np.asarray(weights)
def fit_linear(X,weights):
    X=X.astype(np.float64)
    def fun(w):
        f=X@w
        score=weights@np.logaddexp(0.,-f)
        return score+.5*w@w,w-X.T@(weights*expit(-f))
    res=minimize(fun,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=400,maxls=45,gtol=1.e-6,ftol=1.e-12))
    grad=float(abs(res.jac).max());assert grad<.01,(grad,res.message)
    return dict(w=res.x.tolist(),grad=grad,n=len(weights),mass=float(weights.sum()),rank=float(((X@res.x)>0).mean()))
def folder(a):return a.d/'utility398'
def cache(s,v,k):
    a=make(s,v,k);f=a.d
    z=read(f/'complete.json');assert z['inputs']==a.inputs
    for i,p in [('acts','choices'),('docs','edits'),('obs','public')]:
        assert z[i]==sha(a.d/(p+'.json'))
    edits=read(f/'edits.json')
    a.body.update(edits)
    a.keys=list('DMGX')+sorted(a.dep)
    assert set(a.keys)==set(a.body)
    a.result=read(f/'choices.json');a.public=read(f/'public.json')
    a.n=len(a.public['probe'])
    a.skills=ready()['book']
    a.proof={p.name:sha(p)for p in [f/'complete.json',BOOK,ROOT/'src'/'quality398.py',ROOT/'notes'/'398_replay_pre.md']}
    return a
def calibration(a,which):
    w,x,o=verified_archive('7',4)
    pos=collections.Counter();book={}
    new=[a.keys.index(k)for k in SETS[which]]
    for i,u in enumerate(a.ids[:a.n]):
        o=a.public['obs'][u];g=o['eq'];win=a.public['y'][i]
        old=a.r['old'][i]
        if not win:continue
        assert old>=0 and g[1][-1]>=0
        correct=x[w['work'][u]['actions'][old]]['sql']
        wrong={a.body[a.keys[j]][u]['sql']:o['meta'][j]for j in new if g[1][j]>=0 and g[1][j]!=g[1][-1]}
        book[u]=dict(approved=[correct,o['meta'][-1]],next=list(wrong.items()))
        pos['approved']+=1
        orig=[g[0][j]for j in new[:3]];alt=[g[0][j]for j in new[3:]]
        pos['open']+=int(g[0][-1]not in orig and g[0][-1]in alt)
        pos['edited']+=int(g[0][-1]in alt)
    print('calibration',which,dict(pos),flush=True)
    return book
def select(a,h,fit):
    n=a.n;keys=SETS[h];J=[a.keys.index(k)for k in keys]
    q=a.w['work'];U=a.ids[n:];m=len(keys)
    ops=list(fit)
    W=np.array([fit[x]['w']for x in ops])
    raw=np.full((len(U),m,len(W)),-np.inf)
    new=np.zeros(raw.shape[:2],bool)
    for i,u in enumerate(U):
        obs=a.public['obs'][u];b=obs['eq'][1]
        for j,c in enumerate(J):
            if b[c]<0:continue
            x=feat(q[u]['q'],[a.body[keys[j]][u]['sql'],obs['meta'][c]])
            raw[i,j]=W@x
            if j>=3:new[i,j]=b[c]not in [b[k]for k in J[:3]]
    B=np.array(a.result['base']['action'][n:])
    policies={}
    for i,t in enumerate(ops):
        orig=raw[:,:3,i].max(axis=1)
        s=np.where(new,raw[:,:,i],-np.inf)
        y=s.argmax(1);score=s.max(1)
        for name,cut in VALUES.items():
            trigger=np.isfinite(score)&(score>orig+cut+1.e-8)
            pick=np.where(trigger,y,B)
            assert np.all(trigger==(pick>=3))
            policies[t+'_'+name]=pick.tolist()
            if name=='gate':print('changed',a.s,a.variant,h,t,int(trigger.sum()),flush=True)
    return policies
def compute(a,which=SET):
    data={k:examples(a.w,a.skills,k)for k in ['actual','synthetic']}
    data['next']=examples(a.w,calibration(a,which),'next')
    trained={}
    for k,L in COMBOS.items():
        X,V=[np.concatenate(z)for z in zip(*(data[t]for t in L))]
        trained[k]=fit_linear(X,V)
        print('fit',k,len(V),round(sum(V)),round(trained[k]['rank'],4),flush=True)
    pick=select(a,which,trained)
    return dict(inputs=a.proof,which=which,learned=trained,actions=pick)
def run(s,v,k):
    a=cache(s,v,k);d=folder(a);d.mkdir(exist_ok=True)
    assert not (d/'learned.json').exists()
    print('frozen',s,v,k,write(d/'learned.json',compute(a)),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
