"""Proof by reconstruction of personal histories, without querying the model."""
from cl_profiles import *
from cl_horizon import norm,dialog
from cl_delta_report import DEST,save
def independent(r,d,variant):
    t,y,i,role,tag=r
    x=pool()[0][i];h=x[variant]
    orientations=[j for j in range(2)if dialog(x,h,j)in t]
    f,=orientations
    assert t.endswith('\nRequest: '+role+'. Answer:')
    f0=t.rsplit('\nProfile updates:\n',1)[1].split('\nRequest: ',1)[0]
    names=f0.split('\n')
    assert names==['(none)'] or len(names)==3
    assert sum(row.startswith(x['client']+' | ')for row in names)<=1
    live=[j for j,key in enumerate(('before','after'))if entry(x,key)in names]
    if tag=='explicit':assert len(live)==1
    b=live[0]if role=='current'and live else d
    return b^f,live,f
def check():
    u,_=pool()
    hold=set()
    for x in u:
        if x['extra']:hold.add(norm(x['extra']['message']))
    msgs={norm(x['first']['message'])for x in u}
    first={norm(x['first'][k])for x in u for k in ('old','new')}
    extra={norm(x['extra'][k])for x in u if x['extra']for k in ('old','new')}
    print('exact normalized overlap unique messages/replies',len(hold&msgs),len(first&extra))
    assert len(u)==756
    info=[];support=[]
    for s in SEEDS:
        part=partition(s)
        groups={x['id']:c for c in COHORTS for x in part[c]}
        assert len(groups)==756
        logs={};past={}
        for k,w in BRANCHES:
            rows,b=stream(s,k,w)
            assert len(rows)==b*N
            consumed=set();nconf=0;nmatch=0;nblank=0
            R=Counter()
            for j,r in enumerate(rows):
                t,y,i,role,tag=r
                consumed.add(i)
                c=groups[i];d=register(s,c,w)[i]
                code,relevant,f=independent(r,d,'first')
                assert y==code
                if c==NEW and tag!='explicit':
                    nconf+=int(bool(relevant)and relevant[0]!=d and role=='current')
                    nmatch+=int(bool(relevant))
                    nblank+=int(tag=='plain')
                    assert j%b<8
                elif c==NEW:assert tag=='explicit'and relevant and role=='current'
                R[role]+=1
            assert len(consumed)==len(groups)
            assert nconf==int(k=='mixed')*N
            assert nmatch==int(k in ('confirm','mixed'))*N*4
            assert nblank==int(k!='warm')*N*4
            logs[k,w]=rows
            info.append(dict(seed=s,method=k,world=w,batch=b,train=fp(rows),count=len(rows),archive=R['archive'],
                             relevant=nmatch,fresh=nconf))
            print(s,k,w,b,nconf,fp(rows)[:10],flush=True)
        warm=logs['warm',0]
        a=[r for j,r in enumerate(warm)if j%16<8];b0=[r for j,r in enumerate(warm)if j%16>=8]
        for w in (0,1):
            e,o,c,m,h=[logs[k,w]for k in METHODS]
            assert Counter(a)==Counter(v for j,v in enumerate(e)if j%16>=8)
            assert Counter(b0)==Counter(v for j,v in enumerate(h)if j%24>=16)
            for j,v in enumerate(e):
                t,p=divmod(j,16)
                assert h[t*24+p]==o[j]
                if p>=8 or p<4:assert v==o[j]==c[j]==m[j]
                else:
                    assert v[1:]==o[j][1:]==c[j][1:]and v[2:]==m[j][2:]
                    assert all(v[0].rsplit('\nProfile updates:',1)[0]==r[j][0].rsplit('\nProfile updates:',1)[0]for r in (o,c,m))
        for k in METHODS:
            b=24 if k=='full'else 16
            for j,(left,right)in enumerate(zip(logs[k,0],logs[k,1])):
                if j%b>=8:assert left==right
                else:
                    assert left[1]!=right[1]and left[2:]==right[2:]
                    if k not in ('mixed','confirm'):assert left[0]==right[0]
        for c,h in product(COHORTS,VARIANTS):
            data=tests(s,c,h);ix,flags=basis(s,c,h)
            assert len(data)==len(set(ix))*12 and len(set(ix))==len(ix)
            assert len(ix)==sum(x[h]is not None for x in part[c])
            labels=[truth(s,c,h,w)for w in (0,1)]
            x,y=labels
            assert (x[:,4:]==y[:,4:]).all() and ((x[:,:4]!=y[:,:4])==(c==NEW)).all()
            for w in (0,1):
                f=[]
                for j,row in enumerate(data):
                    t,flip,i,role,tag=row
                    assert i==ix[j//12]and tag==VIEWS[j%6]
                    actual,mask,order=independent(row,register(s,c,w)[i],h)
                    assert flip==order==flags[j//12]^int(j%12>=6)
                    assert actual==labels[w][j//12,j%6]^flip
                    f.append(actual)
                z=np.eye(2)[np.array(f)].reshape(len(ix),2,6,2)
                pred=decisions(z,flags)
                assert all(score(v,labels[w])['J'].all()for v in pred.values())
                assert all(score(v,labels[1-w])['J'].all()==(c==OLD)for v in pred.values())
            support.append(dict(seed=s,cohort=c,variant=h,n=len(ix),fp=fp(data),uids=fp(ix.tolist())))
        save(DEST/'profiles_check.csv',info)
        save(DEST/'profiles_probes.csv',support)
    print('verified',len(info),len(support))
if __name__=='__main__':check()
