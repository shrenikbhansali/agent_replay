"""Program alignment at matched request, archive and sampling column."""
from chance467 import loadstage
from board461 import load,read,write,sha,public,ROOT,OUT,SEEDS,BANK,get
from querystats import dump,csvfile
from pathlib import Path
from collections import defaultdict
import itertools,sys,re,numpy as np
D=ROOT/'results/program/468'
TOK=re.compile(r"[A-Za-z_][a-zA-Z_\d]*")
EXCLUDE=set(('and not or order group select limit offset into join right inner outer left all from where by for true false case else then end when distinct having like asc desc between union intersect except exists null is on cast as from with avg length count max min total mean average sum round date year value default some every using order row over rank col table values').split())
def raw(q):
    return TOK.findall(re.sub(r"""'(?:[^']|'')*'|"(?:[^"]|"")*"|--[^\n]*|/\*.*?\*/""",' ',(q or '').lower()))
def fields(schema):
    f={t.lower()for t,cols in schema['tables']}
    f.update(str(col).lower()for t,cols in schema['tables']for col,ty in cols)
    return {t for t in f if len(t)>=3 and t not in EXCLUDE}
OPS=['join','count','min','max','sum','avg','distinct','order','desc','group','having','limit','union','intersect','except','not','like','between','in','exists','nested']
def code(q):
    x=raw(q)
    return set(x),np.array([t in x for t in OPS[:-1]]+[x.count('select')>1],bool)
def cached():
    a=public()
    field={k:fields(z)for k,z in a['fields'].items()}
    archive={}
    for t,p,q in get(BANK)['examples']:
        words,op=code(q)
        archive[t]=words&field[a['work'][t]['db']],op
    return field,archive
def features(row,g,field,archive):
    avoid=field[row['db']]|set(TOK.findall(row['q'].lower()))
    a=[];b=[]
    for group in row['groups'][g]:
        z,y=zip(*(archive[t]for t in group))
        a.append(set.union(*z)-avoid)
        b.append(np.any(y,0))
    return a,np.array(b)
def audit(stage):
    z=loadstage(stage)
    doc=load();ids=doc['ids']
    assert ids==list(z['ids'])
    gen=read(OUT/stage/'generated.json')
    assert sha(OUT/stage/'generated.json')==read(OUT/stage/'seal.json')['generated']
    field,archive=cached()
    idx={k:i for i,k in enumerate(z['keys'])}
    D.mkdir(exist_ok=True,parents=True)
    rows={};details=[]
    for g in 'NL':
        X=[];Z=[]
        for u in ids:
            a,b=features(doc['selected'][u],g,field,archive)
            X.append(a);Z.append(b)
        B=np.stack(Z) # n, row, operation
        variable=(B.any(1)&~B.all(1))
        present=B/np.maximum(1,B.sum(1,keepdims=True))
        absent=(~B)/np.maximum(1,(~B).sum(1,keepdims=True))
        weights=(present-absent)*variable[:,None,:]
        assert np.allclose(weights.sum(1),0)
        for m in 'OC':
            split={}
            for v in 'DM':
                by=defaultdict(list);op=[]
                for k,c in itertools.product(SEEDS,range(3)):
                    keys=[v+str(k)+'_'+m+g+str(j)+str(c)for j in range(3)]
                    I=[idx[x]for x in keys]
                    fp=z['fp'][I].T
                    sql=z['sql'][I].T
                    good=fp>=0
                    names=np.zeros((len(ids),3,3),bool)
                    im=np.zeros_like(B)
                    for i,u in enumerate(ids):
                        for r,q in enumerate(keys):
                            words,im[i,r]=code(gen[q][u]['sql'])
                            names[i,r]=[not words.isdisjoint(avoid)for avoid in X[i]]
                    same=np.trace(names,axis1=1,axis2=2)/3
                    other=(names.sum((1,2))-3*same)/6
                    Q=(im*weights).sum(1)
                    op.append(Q)
                    cov=variable.sum(1)
                    for metric,val in dict(source=same,foil=other,copied=same-other,
                            op=Q.sum(1)/np.maximum(1,cov),varying=cov,
                            nonvalid=(~good).mean(1),term_copy_fail=((~good)&np.diagonal(names,axis1=1,axis2=2)).mean(1)).items():
                        by[metric].append(val)
                    for j,l in itertools.combinations(range(3),2):
                        both=good[:,j]&good[:,l]
                        a=z['Y'][I[j]];b=z['Y'][I[l]]
                        err=both&((a+b)==0)
                        for metric,val in dict(sql_equal=(sql[:,j]==sql[:,l])&(sql[:,j]>=0),both=both,
                              fp_equal=both&(fp[:,j]==fp[:,l]),fp_different=both&(fp[:,j]!=fp[:,l]),
                              wrong=err,same_error=err&(fp[:,j]==fp[:,l]),credit_change=(a!=b),
                              repair=((~good[:,j])&(b==1))|((~good[:,l])&(a==1))).items():by[metric].append(val)
                f={p:np.mean(a,axis=0)for p,a in by.items()}
                split[v]=f
                print(stage,m+g,v, {n:round(100*f[n].mean(),2)for n in ('source','foil','copied','op','fp_different','wrong','same_error','credit_change','repair')},flush=True)
                for name,rate,support in zip(OPS,np.mean(op,0).sum(0),variable.sum(0)):
                    details.append(dict(setting=m+g,version=v,op=name,n=support,delta=rate/max(1,support)))
                for j,x in f.items():rows[m+g+'_'+v+'_'+j]=x
            for j,x in split['M'].items():rows[m+g+'_M-D_'+j]=x-split['D'][j]
    csvfile(D/(stage+'_operations.csv'),details)
    dump(D,stage,z['db'],np.ones(len(ids),bool),rows)
    print('ready',write(D/(stage+'.json'),dict(grade=sha(OUT/stage/'graded.json'),rows=sha(D/(stage+'.csv')),
          details=sha(D/(stage+'_operations.csv')),code=sha(Path(__file__)),plan=sha(ROOT/'notes/468_pre.md'))))
if __name__=='__main__':audit(sys.argv[1])
