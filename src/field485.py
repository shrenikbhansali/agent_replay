"""Matched vs independent accuracy and reward-profile changes from locked two-field executions."""
import agent_signals
from grade482 import ROOT,sha,read,write,Path,os,sys,np,dump,csvfile
import itertools,csv
def decomposition(p,w,correct,changed):
    # p=(a+d)/2, w=(c+b)/2, correct=(a(1-b)+d(1-c))/2 in grade482.
    # For the two SQL answers, the number of environments with unequal
    # binary rewards is (a-c)^2+(d-b)^2 = 2(p+w-ac-bd).
    acbd=4*p*w-2*(p-correct)
    n=2*(p+w-acbd)
    assert np.isin(n,[0,1,2]).all()
    raw=changed/2
    prof=(n>0)*0.5
    V=(p-w)/2;B=(p+w)/2
    assert (abs(V)<=prof).all()and (prof<=raw).all()
    return dict(A=p,X=w,B=B,V=V,diversity=prof,changed=raw,dist=n/4)
def fixture():
    for a,b,c,d in itertools.product([0,1],repeat=4):
        z=decomposition(np.array([(a+d)/2]),np.array([(c+b)/2]),np.array([(a*(1-b)+d*(1-c))/2]),np.ones(1))
        assert z['diversity'][0]==((a,b)!=(c,d))/2
        assert z['dist'][0]==((a!=c)+(b!=d))/4
        assert z['B'][0]==(a+b+c+d)/4
def run(m,w):
    fixture();r=ROOT/'results/program';dst=r/'485/field'/m/w
    assert not (dst/'graded.json').exists()
    raw={};sources={};dig=None
    for k in ['482','484']:
        root=r/k/m/w;g=read(root/'graded.json')
        assert all(sha(root/f)==h for f,h in g['files'].items())
        codes=g['code'];codes={f'grade{k}.py':codes}if isinstance(codes,str)else codes
        assert all(sha(ROOT/'src'/s)==v for s,v in codes.items())
        sources[k]=sha(root/'graded.json')
        if dig:assert dig==g['files']['subgroups.csv']
        dig=g['files']['subgroups.csv']
        rows=list(csv.DictReader(open(root/'subgroups.csv')))
        with np.load(root/'raw.npz',allow_pickle=False)as data:
            for name,x in data.items():
                if name in raw:assert np.array_equal(raw[name],x)
                raw[name]=x
    actors=sorted(set(k.split('_')[0]for k in raw))
    policies=sorted(set(k.split('_')[1]for k in raw))
    t={};out=[]
    db=np.array([v['db']for v in rows]);primary=np.array([int(v['sides'])==2 for v in rows])
    flip=np.array([int(v['flip'])==1 for v in rows])&primary
    idx=dict(primary=primary,flip=flip,single=~primary,new_flip=flip&np.array([v['repeat']=='0'for v in rows]))
    for a in actors:
        for p in policies:
            def get(k):return raw[a+'_'+p+'_'+k]
            scores=decomposition(get('acc'),get('cross'),get('correct_only'),get('changed'))
            assert np.array_equal(scores['V'],get('alignment')/2)
            if p=='N':assert np.all(scores['changed']==0)
            for j,x in scores.items():t[a,p,j]=x
            for panel,ix in idx.items():
                if ix.any():out.append(dict(panel=panel,actor=a,policy=p,n=int(ix.sum()),**{j:x[ix].mean()for j,x in scores.items()}))
    effects={}
    for v in 'DM':
        q=[a for a in actors if a.startswith(v)]
        assert len(q)==(3 if w=='all'else 1)
        for j in scores:
            for p in policies:effects[f'{v}_{p}_{j}']=np.stack([t[a,p,j]for a in q]).mean(0)
            for p,b in ['HN','AN','GN','AH','AG','RG','RA','GH','KH','KL','LQ','LO','QO','HO','AO']:
                effects[f'{v}_{p}-{b}_{j}']=effects[f'{v}_{p}_{j}']-effects[f'{v}_{b}_{j}']
    for k in list(effects):
        if k.startswith('D_'):effects['M-'+k]=effects['M'+k[1:]]-effects[k]
    for k,x in effects.items():
        if k.endswith('_A'):assert np.allclose(x,effects[k[:-1]+'V']+effects[k[:-1]+'B'])
    dst.mkdir(parents=True,exist_ok=True)
    for panel,ix in idx.items():
        if ix.any():dump(dst,panel,db,ix,effects)
    csvfile(dst/'draw.csv',out)
    print(write(dst/'graded.json',dict(source=sha(Path(__file__)),parents=sources,
        files={p.name:sha(p)for p in sorted(dst.glob('*.csv'))})))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
