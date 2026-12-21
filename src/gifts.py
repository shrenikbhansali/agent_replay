"""338. Make a clean, auditable approval file for each collection. No rejected plan is saved."""
import sys,numpy as np,hashlib
from shop_world import ROOT,sha,read,write
def location(c,a):
    return ROOT/'results'/'skills'/'graphs'/f'gifts338_{c}_{a}.json'
def archive(c,a):
    d,=[p for p in (ROOT/'runs').glob(f'struct336_{c}_{a}_first_*') if (p/'verified.json').exists()]
    v=read(d/'verified.json');s=d/'complete.json'
    assert v['source']==sha(s) and v['code']==sha(ROOT/'src'/'structcheck.py')
    data=read(s);assert data['m']==c and data['a']==a
    cols={};lookup={}
    for code,key in zip(('P','B'),('hit','full')):
        cols[code]={};seen=[]
        for j,t in enumerate(data['cases'][key]['stages']):
            f=d/(key+'_plan'+str(j)+'.json')
            assert t['idx']==j and t['plan']==sha(f) and t['start']==len(seen)
            rows=read(f);assert len(rows)==len(t['log'])
            for (u,row),keep in zip(rows.items(),t['log']):
                seen.append(u)
                if keep:
                    assert keep==1
                    if u in lookup:assert lookup[u]==j
                    lookup[u]=j
                    cols[code][u]=row
            assert len(seen)==t['end']
        if code=='P':order=seen
        assert order==seen and len(order)==len(set(order))
    assert all(cols['P'][u]==cols['B'][u]for u in set(cols['P'])&set(cols['B']))
    return dict(m=c,a=a,source=sha(d/'verified.json'),generator=sha(ROOT/'src'/'gifts.py'),order=order,stage=lookup,examples=cols)
def get(c,a):
    p=location(c,a);data=read(p)
    assert data['generator']==sha(ROOT/'src'/'gifts.py') and (c,a)==(data['m'],data['a'])
    return data
def sample(data,rule,seed):
    pos,bit=data['examples'].values();labels={**pos,**bit}
    if rule=='all':return pos,bit
    if rule=='both':
        common={k:v for k,v in pos.items()if k in bit}
        return common,common
    assert rule in ('exclusive','length','random')
    groups={}
    for u in data['order']:
        if u not in labels:continue
        key=(data['stage'][u],len(labels[u][0])if rule=='length'else 0)
        groups.setdefault(key,[]).append(u)
    keep=[set(),set()]
    for (j,l),keys in sorted(groups.items()):
        yes=[set(d)&set(keys)for d in (pos,bit)]
        both=yes[0]&yes[1] if rule!='random'else set()
        n=min(map(len,yes))
        for t in range(2):
            pool=sorted(yes[t]-both)
            rng=np.random.default_rng(np.random.SeedSequence([338,seed,j,l,t]))
            part=both|{pool[i]for i in rng.permutation(len(pool))[:n-len(both)]}
            assert len(part)==n
            keep[t]|=part
    assert len(keep[0])==len(keep[1])
    return tuple({u:p for u,p in v.items()if u in k}for k,v in zip(keep,(pos,bit)))
def schedules(data,count=24):
    for rule in ('all','both','exclusive','length','random'):
        for j in range(1 if rule in ('all','both')else count):
            for col,lessons in zip(('P','B'),sample(data,rule,j)):
                yield rule,j,col,lessons
def digest(d):
    return hashlib.sha256(('\n'.join(d)+'\n').encode()).hexdigest()
if __name__=='__main__':
    for m in ('1','7'):
        for a in ('h','m'):
            d=archive(m,a);p=location(m,a);assert not p.exists()
            print(m,a,write(p,d))
            tests=list(schedules(d))
            print(len(set(digest(y)for r,j,k,y in tests)),[(r,k,len(y))for r,j,k,y in tests if j==0])
