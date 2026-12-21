"""Compare execution on paired local rules that can only be distinguished through context."""
from seal469 import *
from seal466 import solve_world
from world465 import EVAL,WORLDS,REF,PUB,h,index,taxonomy
from check465 import sig
from querystats import dump,csvfile
from grade461 import clean,mean,diff
import numpy as np,collections,itertools
VAR=['U0','U1','L0','L1','E00','E01','E10','E11']
ARMS=['B3731']+[v+str(k)for v in 'DMX' for k in SEEDS]
def code(f,t):return h('469|'+f+'|'+t)
def runall(doc,gen):
    ref=read(REF)
    assert ref['public']==sha(PUB)and ref['files']==sig()
    target={(x['family'],x['side']):tuple(x['truth'])for x in ref['answers'].values()if x['pos']in (0,2)}
    assert len(target)==240
    for f,r in target:assert target[f,0]!=target[f,1]
    assert set(gen)==set(ARMS)
    F=[];op=[];domain=[];fp={};labels={};first={};count=0
    groups=collections.defaultdict(lambda:-1)
    for d in EVAL:
        families=[index(d,i)for i in range(30)]
        ids=[code(f,t)for f in families for t in VAR]
        assert len(ids)==len(set(ids)) and all(doc['rows'][u]['db']==d.entity for u in ids)
        queries=list(dict.fromkeys(gen[k][u]['sql']for u in ids for k in gen))
        S={q:[]for q in queries}
        for j in range(WORLDS):
            z=solve_world(d,j,queries)
            for q,(m,p) in z.items():S[q].append(p[1]if p else None)
            count+=sum(q is not None for q in queries)
        F+=families;op+=list(range(30));domain+=[d.entity]*30
        for f in families:
            for t in VAR:
                u=code(f,t)
                for k in gen:
                    q=gen[k][u]['sql'];vals=tuple(S[q])
                    if None in vals:ans=-1
                    elif vals==target[f,0]:ans=0
                    elif vals==target[f,1]:ans=1
                    else:ans=2
                    labels[u,k]=ans
                    fp[u,k]=groups.setdefault(vals,len(groups))if ans!=-1 else -1
                    first[u,k]=int(vals[0]==target[f,int(t[1])][0])
        print('evaluated',d.entity,len(queries),flush=True)
    assert {code(f,t)for f in F for t in VAR}==set(doc['ids'])
    def array(z):return np.array([[[z[code(f,t),k]for t in VAR]for f in F]for k in ARMS])
    val=array(labels)
    return dict(out=val,fp=array(fp),weak=array(first),op=np.array(op),domain=domain,arms=ARMS,variants=VAR,ids=F,count=count)
def describe(y,g,w):
    assert y.shape==g.shape==w.shape and y.shape[1]==8
    t=np.array([int(s[1])for s in VAR])
    success=y==t;opposite=y==1-t;valid=y>=0
    assert np.all(success<=w)
    fx={}
    for key,i,j in [('U',0,1),('L',2,3),('aligned',4,7),('conflict',5,6)]:
        cols=[i,j]
        def metric(x):return x[:,cols].mean(1)
        both=valid[:,i]&valid[:,j]
        fx.update({key+'_'+name:v for name,v in dict(accuracy=metric(success),valid=metric(valid),opposite=metric(opposite),
            weak=metric(w),ambiguous=metric(w-success),neither=metric(y==2),
            contrast=metric(success)-metric(opposite),both=(success[:,i]&success[:,j]).astype(float),
            reverse=(opposite[:,i]&opposite[:,j]).astype(float),bothvalid=both.astype(float),
            changes=(both&(g[:,i]!=g[:,j])).astype(float),constant=(both&(g[:,i]==g[:,j])).astype(float)).items()})
    for metric in ('accuracy','valid','both','changes','opposite','contrast'):
        fx['explain_'+metric]=fx['L_'+metric]-fx['U_'+metric]
        fx['harm_'+metric]=fx['aligned_'+metric]-fx['conflict_'+metric]
    fx['E_changes']=np.mean([(g[:,a]>=0)&(g[:,b]>=0)&(g[:,a]!=g[:,b])for a,b in [(4,5),(6,7)]],0)
    fx['harm_loss']=np.mean([success[:,i]&~success[:,j]for i,j in [(4,5),(7,6)]],0)
    fx['harm_gain']=np.mean([~success[:,i]&success[:,j]for i,j in [(4,5),(7,6)]],0)
    assert np.allclose(fx['harm_loss']-fx['harm_gain'],fx['harm_accuracy'])
    return fx
def summary(d,z):
    data=collections.defaultdict(list);per=[];axis=[];op=z['op'];views={}
    for k,y,g,w in zip(ARMS,z['out'],z['fp'],z['weak']):
        q=describe(y,g,w)
        data[k[0]].append(q)
        per.append(dict(arm=k,**{u:x.mean()for u,x in q.items()}))
    merged={}
    for v,entries in data.items():
        q=mean(entries);views[v]=q
        for group in range(6):
            sub=op//5==group
            axis.append(dict(arm=v,axis=taxonomy(5*group),**{k:x[sub].mean()for k,x in q.items()}))
        for key,x in q.items():merged[v+'_'+key]=x
    for a,b in ('MD','XD','MX','DB','MB','XB'):
        for key,x in diff(views[a],views[b]).items():merged[a+'-'+b+'_'+key]=x
    csvfile(d/'seeds.csv',per);csvfile(d/'axes.csv',axis)
    r=dump(d,'all',op,np.ones(len(op),bool),merged)
    for k in ('B','D','M','X','M-D','X-D','M-X'):
        print(k,' '.join(f'{v}={100*r[k+"_"+v]["mean"]:.2f}' for v in
           ('U_accuracy','U_both','U_valid','U_changes','L_accuracy','L_both','aligned_accuracy','conflict_accuracy','harm_accuracy','E_changes')),flush=True)
def run(s):
    os.umask(0o077)
    d=dest(s);doc=load();gen=verify(s)
    assert not (d/'graded.json').exists()
    z=runall(doc,gen)
    np.savez_compressed(d/'cases.npz',**z)
    summary(d,z)
    print('graded',write(d/'graded.json',dict(code=sha(Path(__file__)),checker=sha(ROOT/'src/seal466.py'),seal=sha(d/'seal.json'),
        reference=sha(REF),files={p.name:sha(p)for p in [d/'cases.npz',*d.glob('*.csv')]})))
def fixture():
    ref=read(REF)['answers'];doc=load()
    target={(x['family'],x['side']):x['sql']for x in ref.values()}
    gen={k:{}for k in ARMS}
    for f,v in target:
        if v:continue
        for t in VAR:
            side=int(t[1]);u=code(f,t)
            for k in ARMS:
                quote={'D':target[f,side],'M':target[f,1-side],'X':target[f,0],'B':None}[k[0]]
                gen[k][u]=dict(sql=quote)
    z=runall(doc,gen)
    assert np.all(z['out'][0]==-1)
    d=OUT/('fixture_'+os.environ['SLURM_JOB_ID'])
    d.mkdir()
    summary(d,z)
    out=read(REF)
    for j,k in enumerate(ARMS[1:],1):
        q=describe(z['out'][j],z['fp'][j],z['weak'][j])
        assert np.all(q['U_accuracy']==dict(D=1,M=0,X=.5)[k[0]])
        assert np.all(q['U_both']==int(k[0]=='D'))
    print('fixture passed')
if __name__=='__main__':
    if sys.argv[1]=='fixture':fixture()
    else:run(sys.argv[1])
