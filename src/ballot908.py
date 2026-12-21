"""Seal four-call aggregators using proposals, public names and logged assignments only."""
import sqlite3,collections,os,sys,itertools
import score835 as presence
import list843 as order
from score835 import ROOT,Path,hx,load,put,sha,syntax,VIEWS,ARMS,design,np,write
OUT=ROOT/'results/program/908'
DOC=ROOT/'notes/907_pre.md'
STUDIES=dict(present=presence,order=order)
SIZES=('olmo7','olmo1')
assert VIEWS==tuple('DFRL')and ARMS==('X1','Y1','X2','Y2','X3','Y3','B')
SIGN=np.array([1,-1,-1,1])
ORDERS=[''.join(k)for k in itertools.permutations(VIEWS)]
SCORES='plurality familiar contrary first_positive first_negative examples catalogue both'.split()
NAMES=SCORES+ORDERS
def choose(tokens,polarity):
    # An invalid attempt is 0. Keep uniform probability on distinct tied calls,
    # with mass split over their occurrences, so no presentation is favored.
    index=collections.defaultdict(list)
    for j,k in enumerate(tokens):
        if k:index[k].append(j)
    z=np.zeros((len(NAMES),4),float)
    if not index:return z,0,0
    groups=list(index.values())
    n=[len(g)for g in groups]
    a=[sum(polarity[j]for j in g)for g in groups]
    e=[sum(j in (2,3)for j in g)for g in groups]
    f=[sum(j in (1,3)for j in g)for g in groups]
    l=[int(3 in g)for g in groups]
    def weight(scores):
        best=max(scores);ids=[i for i,x in enumerate(scores)if x==best]
        arr=np.zeros(4)
        for i in ids:arr[groups[i]]=1/(len(ids)*n[i])
        return arr
    aa=[-x for x in a]
    def pair(x,y):return list(zip(x,y,strict=True))
    for i,p in enumerate([n,pair(n,a),pair(n,aa),pair(a,n),pair(aa,n),pair(n,e),pair(n,f),pair(n,l)]):
        z[i]=weight(p)
    tied=n.count(max(n));choices={j:i for i,g in enumerate(groups)if n[i]==max(n)for j in g}
    for i,s in enumerate(ORDERS,len(SCORES)):
        j=next(VIEWS.index(c)for c in s if VIEWS.index(c)in choices)
        g=groups[choices[j]];z[i,g]=1/len(g)
    # Uniformly random priority among the 24 reproduces plurality, including
    # repeated votes for a tied candidate with the same multiplicity.
    assert np.max(abs(z[len(SCORES):].mean(0)-z[0]))<1e-10
    assert np.max(abs(z.sum(1)-1))<1e-10 and (z>=0).all()
    assert all(k or float(z[:,j].sum())==0 for j,k in enumerate(tokens))
    if tied==1:assert np.array_equal(z[0],z[1])and np.array_equal(z[1],z[2])
    if not any(polarity):assert all(np.array_equal(z[0],z[i])for i in range(1,5))
    return z,len(index),tied
def parse(payload,names):
    op,x=syntax.parse(payload)
    k=syntax.call(dict(action=op,args=x))if x is not None and op in names else None
    return hx(k)if k else '',hx(op)if op in names else ''
def decisions(tree,names,arm):
    assigned=design.assignments(arm)if arm!='B'else{}
    arr=[];calls=[]
    # The readout includes 100 archive members probed for the earlier controls.
    m={r["key"]for r in presence.src.memory(3)}
    held={r["key"]for j in range(4)for r in presence.src.old.get("public",j)}
    assert (len(m),len(held))==(100,800)and m.isdisjoint(held)and set(tree['routes'])==m|held
    for key in sorted(held):
        routes=tree['routes'][key]
        p=[tree['proposals'][routes[v]]for v in VIEWS]
        group,method=map(list,zip(*(parse(x,names)for x in p),strict=True))
        support=[int(SIGN[j]*assigned.get(k,{}).get('sign',0))for j,k in enumerate(method)]
        w,count,tie=choose(group,support);arr.append(w)
        calls.append(dict(key=key,arm=arm,distinct=count,top=tie,**{
           tag+'_'+v:y for tag,ys in [('call',group),('api',method),('match',support),
           ('in',[a['inputs']for a in p]),('out',[a['outputs']for a in p])]for v,y in zip(VIEWS,ys,strict=True)}))
    return np.stack(arr),calls
def test():
    y=choose(['a','b','a','b'],[1,0,-1,0])
    assert y[1:]==(2,2)and np.max(abs(y[0][1]-.25))==0
    y=choose(['a','b','b','a'],[1,-1,-1,1])[0]
    assert np.array_equal(y[1],[.5,0,0,.5])and np.array_equal(y[2],[0,.5,.5,0])
    assert choose(['a','','',''],[-1,0,0,0])[0][:,0].sum()==len(NAMES)
    assert not choose(['']*4,[0]*4)[0].any()
    api='a'
    inputs=[dict(text=u,special=False,stopped=True)for u in ('a {"x":1,"y":2}','a  { "y":2, "x":1 }','b {}','a bad')]
    answers=[parse(x,{api})for x in inputs]
    assert answers[0]==answers[1]and answers[0][0]and not answers[2][0]and not answers[3][0]
    for mask in itertools.product(range(4),repeat=4):
        for sign in itertools.product((-1,0,1),repeat=3):
            choose(mask,[s*(0,*sign)[k]for s,k in zip(SIGN,mask,strict=True)])
    print('verified planted',sha(Path(__file__)))
def run():
    names=set(presence.src.old.state(3)[0]);assert len(names)==50
    refs={};files={}
    for m,s in itertools.product(SIZES,STUDIES):
        # seal() checks all 7 histories and never reads any scored table.
        data,proof,_=STUDIES[s].seal(m,ARMS)
        rows=[];a=[]
        for h in ARMS:
            x,r=decisions(data[h],names,h);a.append(x);rows.extend(r)
        assert np.shape(a)==(7,800,len(NAMES),4)
        assert all([z['key']for z in rows[:800]]==[z['key']for z in rows[800*i:800*i+800]]for i in range(7))
        key=m+'_'+s;refs[key]=proof
        folder=OUT/key;folder.mkdir(parents=True,exist_ok=False)
        files[key]=dict(calls=write(folder/'proposals.csv',rows))
        p=folder/'w.npz';np.savez_compressed(p,weights=np.stack(a),names=np.array(NAMES))
        assert np.array_equal(np.load(p,allow_pickle=False)['weights'],a)
        files[key]['w']=sha(p)
        print('sealed',key,len(rows),flush=True)
    print('verified',put(OUT/'checked.json',dict(files=files,refs=refs,job=os.environ['SLURM_JOB_ID'],
         code=sha(Path(__file__)),plan=sha(DOC))))
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1:]==['test']:test()
    else:run()
