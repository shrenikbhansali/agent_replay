"""Forecast lab extraction. First-stage information is a separate table from the offline potential outcomes."""
import agent_signals
from panel439 import parent
from check439 import verified,manifest
from repsummary import records,read,write,sha,SEEDS,ROOT
from refresh import normalize,get,public,TASKS,text
from board461 import traits
from grade461 import vcalc
from querystats import dump,csvfile
from pathlib import Path
import numpy as np,sys,hashlib,re,json,os
OUT=ROOT/'results/program/464'
TAGS=['M','MCE','Mil','Mkj','MJK']
NAMES=['stop','same','diff','rev','greedy']
PEN=[0.,.005,.01,.02,.05]
def dest(s):return OUT/s
def h(u):return hashlib.sha256(('464|'+u).encode()).hexdigest()
def cluster(db):
    names=sorted(set(db),key=h)
    assert len(names)==28
    return np.array([names.index(v)//4 for v in db])
def observations(q,meta,record,demonstrations,w):
    # First answer and public task only. Keep each input one-dimensional.
    status,nt,nr,nc=meta
    o=record
    def count(s,t):return len(re.findall(r'\b(?:'+s+r')\b',t,re.I))
    sql=o['sql'] or ''
    f=traits(q)
    example=[w[u]['q']for u in demonstrations]
    def jac(a,b):return len(a&b)/max(1,len(a|b))
    overlaps=[jac(text(q),text(x))for x in example]
    agreement=[jac(f,traits(x)) for x in example]
    terms=['count','min|max','sum|avg','group','distinct','join','where','order','limit','except|intersect|union','not|exists','having','select']
    return [status=='ok',int(nr==0),int(nr==1),*np.log1p(np.maximum([nt,nr,nc,o['inp'],o['out'],len(q),len(q.split())],0)),not o['eos'],
        *[i in f for i in range(7)],*[count(t,sql)for t in terms],np.mean(overlaps),max(overlaps),np.mean(agreement),max(agreement)]
def snap(s):
    z=read(dest(s)/'archive.json')
    assert all(sha(dest(s)/p)==v for p,v in z['data'].items())and z['code']==sha(Path(__file__))
    return z
def collect(s):
    os.umask(0o077)
    d=dest(s);d.mkdir(exist_ok=True,parents=True)
    assert not (d/'archive.json').exists()
    q=public();w=q['work'];ids=q['dev']
    db=np.array([w[u]['db']for u in ids]);block=cluster(db)
    mem=get(TASKS)['demos']['M']
    W=[];truth=[];features=[];refs=[];cost=[];cover=[];output=[];fp=[]
    for k in SEEDS:
        p=parent(s,k,'near')
        doc=read(p/'scores.json')['files']
        assert all(sha(p/n)==sig for n,sig in doc.items())
        refs.append(dict(panel=sha(p/'scores.json'),calls=sha(manifest(s,k))))
        r=read(p/'public.json');o=r['obs'];calls=verified(s,k)
        events=records(p/'cases.csv')
        assert [z['uid']for z in events]==ids==r['dev']
        for v in 'DM':
            def name(g):return v+'.'+g
            def pos(g):return r['keys'].index(name(g))
            def col(g):return np.array([int(z[name(g)])for z in events],int)
            j=pos('M')
            obs=np.array([observations(w[u]['q'],o[u]['meta'][j],calls[name('M')][u],mem[u],w) for u in ids],float)
            assert np.isfinite(obs).all()
            features.append(obs)
            W.append(v+str(k))
            y=[];c=[];b=[];tagfp=[]
            for tag in TAGS:
                Y=np.stack([col(g)for g in tag])
                eq=np.array([[o[u]['eq'][0][pos(g)]for u in ids]for g in tag])
                assert np.all(Y<=(eq>=0))
                a=vcalc(eq);z=np.where(a<0,0,Y[a,np.arange(len(ids))])
                chosen=np.where(a<0,-1,eq[a,np.arange(len(ids))])
                tagfp.append(chosen)
                if len(tag)==3:assert np.array_equal(z,[int(row[v+'_'+tag+'_vote'])for row in events])
                y.append(z);b.append(Y.max(0))
                c.append([[sum(calls[name(g)][u][f]for g in tag)for f in ('inp','out')]for u in ids])
            truth.append(np.stack(y,axis=1));cover.append(np.stack(b,axis=1));cost.append(np.stack(c,axis=1))
            fp.append(np.stack(tagfp,axis=1))
            print(s,k,v,obs.shape,np.mean(y,axis=1),flush=True)
    np.savez_compressed(d/'prefix.npz',arms=W,ids=ids,db=db,block=block,X=features)
    np.savez_compressed(d/'offline.npz',Y=truth,C=cover,cost=cost,F=fp)
    write(d/'archive.json',dict(code=sha(Path(__file__)),plan=sha(ROOT/'notes/464_pre.md'),source=refs,
         data={f:sha(d/f)for f in ('prefix.npz','offline.npz')}))
def extract(s):
    a=snap(s)
    d=dest(s)
    P=np.load(d/'prefix.npz');T=np.load(d/'offline.npz')
    X=P['X'];db=P['db'];block=P['block'];Y=T['Y'];C=T['C'];cost=T['cost'];F=T['F']
    assert np.all((F>=0)[:,:,0]==(X[:,:,0]==1))and np.all((Y<=C)&(C<2))
    for k in range(1,len(TAGS)):
        assert np.all((F[:,:,k]!=F[:,:,0])|(Y[:,:,k]==Y[:,:,0]))
    b=np.ones(len(db),bool)
    for code in 'DM':
        z=np.arange(6)%2=='DM'.index(code)
        y,c,f,t=Y[z],C[z],F[z],cost[z]
        fx={}
        def add(tag,v):fx[tag]=v.mean(0)
        for j,key in enumerate(NAMES):
            add(key,y[:,:,j]);add(key+'_C',c[:,:,j])
            add(key+'_win',y[:,:,j]>y[:,:,0]);add(key+'_loss',y[:,:,j]<y[:,:,0])
            add(key+'_switch',f[:,:,j]!=f[:,:,0])
            add(key+'_tokens',t[:,:,j,:].sum(2))
            if j:add(key+'_valid',np.where(f[:,:,0]<0,y[:,:,j],y[:,:,0]))
        for j,key in enumerate(NAMES[1:],1):
            add(key+'-stop',y[:,:,j]-y[:,:,0])
            add(key+'_valid-stop',(f[:,:,0]<0)*(y[:,:,j]-y[:,:,0]))
            add(key+'_valid-'+key,(f[:,:,0]>=0)*(y[:,:,0]-y[:,:,j]))
        add('diff-same',y[:,:,2]-y[:,:,1])
        add('diff-same_C',c[:,:,2]-c[:,:,1])
        add('diff-same_switch',f[:,:,1]!=f[:,:,2])
        add('diff-same_outcome',y[:,:,1]!=y[:,:,2])
        add('coverage_all',c[:,:,:3].max(2));add('submit_all',y[:,:,:3].max(2))
        add('offered',f[:,:,0]>=0)
        for price in PEN:
            u=y[:,:,:3]-np.array([0.,price,price])
            best=u.mean(1).argmax(1)
            fixed=u[np.arange(len(u)),:,best]
            def ceiling(label,groups):
                a=np.zeros_like(fixed)
                for g in np.unique(groups):
                    m=groups==g
                    q=u[:,m].mean(1).argmax(1)
                    a[:,m]=u[np.arange(len(u)),:,q][:,m]
                add(label+str(price),a-fixed)
            add('fixed_'+str(price),fixed)
            ceiling('db_',db);ceiling('block_',block)
            add('request_'+str(price),u.max(2)-fixed)
            for j,key in enumerate(('same','diff'),1):
                valid=np.where(f[:,:,0]<0,u[:,:,j],u[:,:,0])
                add('rule_'+key+'_'+str(price),valid-fixed)
                add('request-rule_'+key+'_'+str(price),u.max(2)-valid)
        res=dump(d,'headroom_'+code,db,b,fx)
        print(s,code,{k:round(res[k]['mean']*100,2)for k in ['stop','same','diff','greedy','diff_valid','diff-same','diff-same_outcome','coverage_all','submit_all','fixed_0.01','db_0.01','block_0.01','request_0.01','rule_diff_0.01','request-rule_diff_0.01']},flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:
        if not(dest(s)/'archive.json').exists():collect(s)
        extract(s)
