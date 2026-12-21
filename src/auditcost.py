"""367. Count the judgments required to monitor a changed agent after its behavior is frozen."""
from refreshscore import ROOT,D,read,sha,write,observed,fingerprints,dst,result,partition,lookup,KEYS,csvfile,dump
from labelprice import inspect
import math,sys,numpy as np,json,collections
DIR=D/'retests367'
def methods(s,tag='DGMX'):
    r=observed(s);d=dst(s);saved=read(d/'scores.json')
    assert saved['policy']==sha(result(s))and saved['grader']==sha(ROOT/'src'/'refreshscore.py')
    assert all(sha(d/f)==h for f,h in saved['data'].items())
    body=read(result(s))['panels'][tag]['choices'];which={}
    for v in ('base','adapt'):
        name='B'if v=='base'else'A'
        off=4 if v=='adapt'else 0
        for z,f in [('set','base'),('set','adapt'),('vote','base')]:
            h='b'if f=='base'else'a'
            k=name+'v'if z=='vote'else name+h
            which[k]=off+np.array(body[v][f][z],int)
    fp=read(fingerprints(s))
    assert fp['files']==r['files']
    return r,fp['signatures'],which
def mat(idx,m):
    eye=np.eye(m,dtype=int)
    a=eye[list(idx)]
    return a
def tensors(ids,k=8):
    d,g,m,x,D,G,M,X=ids
    return dict(all=ids,MD=mat([2,0,6,4],len(ids))@ids,
           prompts=np.array([m-d,x-d,M-D,X-D]),learn=np.array([D-d,M-m]),
           deltaD=(D-d)[None],deltaM=(M-m)[None],before=(m-d)[None],after=(M-D)[None],
           joint=(M-D-m+d)[None],content=(M-X-m+x)[None],harness=np.stack([(M-D)-(m-d),(G-D)-(g-d),(X-D)-(x-d)]))
def check(eq,y,C,past):
    full=np.array(y[:-1],int);correct=C@full
    def run(old):
        seen=[]
        def test(i):
            assert i not in seen and i<len(full)and eq[0][i]>=0
            seen.append(i);return int(full[i])
        estimate,info=inspect(eq,C,old,test)
        assert np.array_equal(estimate,correct)
        assert len(seen)<=info['bound']<=info['nonzero']<=info['ordered']<=info['valid']<=info['raw']
        return info,len(seen)
    before,count=run(None)
    after,real=run(int(y[-1]))if past else(before,count)
    assert after['bound']<=before['bound']
    return dict(**{k:before[k]for k in ('raw','valid','ordered','nonzero')},initial=before['bound'],
        additional=after['bound'],prior_checks=count,checks=real,free=int(after['bound']==0),
        free_without=int(before['bound']==0),from_history=int(before['bound']>0 and after['bound']==0),
        max_saved=before['bound']-after['bound'],payable=int(past and eq[0][-1]>=0))
def summary(book,part,key):
    fields=list(book[0]);n=len(book)
    return dict(split=part,target=key,n=n,**{k:sum(int(r[k])for r in book)for k in fields})
def audit():
    s1,f1,w1=methods('1');s7,f7,w7=methods('7')
    assert all(s1[k]==s7[k]for k in ('probe','dev','old','y','keys'))
    assert len(s1['keys'])==8
    d=DIR;d.mkdir(exist_ok=True)
    t,f=lookup('7',4)
    tasks=s1['probe']+s1['dev'];n=len(s1['probe'])
    jobs=[];rows=collections.defaultdict(list)
    I=np.eye(16,dtype=int)
    for i,u in enumerate(tasks):
        cal=i<n
        assert f1[u][-1]==f7[u][-1]
        fp=f1[u][:-1]+f7[u]
        eq=partition(fp)
        y=[int(t[u]is not None and z is not None and z[t[u][0]]==t[u][1])for z in fp]
        if cal:assert y[-1]==s1['y'][i]
        else:assert fp[-1]is None
        a=tensors(I[:8]);b=tensors(I[8:])
        table={'16_all':I,'16_MD':np.vstack([a['MD'],b['MD']]),'16_joint':np.vstack([a['joint'],b['joint']]),
               '16_harness':np.vstack([a['harness'],b['harness']]),'16_three':b['joint']-a['joint']}
        for z,v,h,offset in [('1',a,w1,0),('7',b,w7,8)]:
            q={name:I[plan[i]+offset]for name,plan in h.items()}
            v.update(change=(q['Aa']-q['Ab'])[None],switch=(q['Aa']-q['Ab']-q['Ba']+q['Bb'])[None],
                     vote=(q['Aa']-q['Av'])[None],programs=np.stack([q[k]for k in ('Bb','Ba','Ab','Aa')]))
            table.update({z+'_'+k:r for k,r in v.items()})
        for k,L in table.items():
            ans=check(eq,y,L,cal)
            rows[k].append(ans)
            jobs.append(dict(uid=u,split='probe'if cal else'dev',target=k,**ans))
        if i%500==0:print('checked',i,flush=True)
    sums=[]
    for split,sel in [('probe',slice(0,n)),('dev',slice(n,None))]:
        for key,z in rows.items():
            a=summary(z[sel],split,key)
            sums.append(a)
            if key in ('16_all','16_two','16_joint','16_three','1_joint','7_joint','1_change','7_change'):
                print('cost',split,key,*[a[k]for k in ('n','raw','valid','ordered','initial','additional','checks','free','free_without')])
    csvfile(d/'counts.csv',sums)
    csvfile(d/'cases.csv',jobs)
    print('frozen',write(d/'audit.json',dict(results={k:sha(d/k)for k in ('counts.csv','cases.csv')},
         sources={q.name:sha(q)for q in [ROOT/'src'/'labelprice.py',ROOT/'src'/'auditcost.py',ROOT/'notes'/'367_retests_pre.md']},
         studies={s:sha(dst(s)/'scores.json')for s in ['1','7']})))
if __name__=='__main__':audit()
