"""Cross the sender and recipient of a list, preserving every training answer and replay row."""
from cl_delta import *
from cl_address import inspect_prompt,substitute
from collections import defaultdict
from itertools import product

def assign(ds,seed):
    g=[p['group']for p in policy(ds,seed)if p['cohort']=='new']
    roll(ds,seed,'service_pairing').shuffle(g)
    assert len(g)in(4,5)
    return [g[:2],g[2:4]],g[4:]
def index(ds,seed,split):
    return {x[0]:(x[2]['group'],wording(x[2]['labels'][x[3]]))for x in data(ds,seed,'new',split)}
def mate(ds,seed):
    return {k:p[1-i]for p in assign(ds,seed)[0]for i,k in enumerate(p)}
def side(ds,seed):
    return {k:i for p in assign(ds,seed)[0]for i,k in enumerate(p)}
def swapped(ds,seed):
    mp=mate(ds,seed);keys=index(ds,seed,'test')
    out=[]
    for text,y,uid,role,view in probes(ds,seed,'new'):
        g=keys[uid][0]
        if g in mp:
            a='\nService: '+uid.split('-')[0]+' '
            b='\nTemporary assignments:\n'
            tag=a+str(g)+b
            assert text.count(tag)==1
            text=text.replace(tag,a+str(mp[g])+b)
        out.append((text,y,uid,role,view))
    return out
def base(ds,seed):
    pairs,extra=assign(ds,seed)
    idx=index(ds,seed,'train')
    ref=stream(ds,seed,'other',16);blank=stream(ds,seed,'empty',16)
    pool=defaultdict(list);positions=[]
    for i,(r,b)in enumerate(zip(ref,blank)):
        if i%(2*B)>=B:assert r==b;continue
        assert r[1:4]==b[1:4]
        if r[4]=='other':
            g=idx[r[2]][0]
            pool[g,r[3],r[1]].append(i)
        else:assert r==b
    for p in pairs:
        for role,y in product(['live','review'],range(3)):
            pair=[]
            for g in p:
                row=pool[g,role,y]
                roll(ds,seed,'match',g,y,role).shuffle(row)
                pair.append(row)
            assert min(map(len,pair))>0
            positions+=list(zip(*pair))
    assert len(positions)>1000 and 2*len(positions)==len(set(j for pair in positions for j in pair))
    return idx,ref,blank,positions
def histories(ds,seed,arm,prepared=None):
    x,k=divmod(arm,2)
    idx,ref,blank,pairs=prepared or base(ds,seed)
    out=blank.copy();boards=[];receipt=Counter()
    for pair in pairs:
        u,v=pair[x],pair[k]
        src=ref[v];dst=blank[u]
        assert src[1]==dst[1]and src[3]==dst[3]
        pre,_,_,suf=inspect_prompt(dst[0])
        _,names,letters,_=inspect_prompt(src[0])
        target=substitute((pre,names,[],suf),letters)
        assert idx[dst[2]][1]not in names
        assert (x==k)==(target==src[0])
        out[u]=(target,*dst[1:4],'other')
        boards.append((names,letters,dst[3],dst[1]))
        receipt[idx[dst[2]][0]]+=1
    assert all(r[1:4]==s[1:4]for r,s in zip(ref,out))
    return out,dict(arm=arm,x=x,k=k,memos=len(pairs),boardhash=fp(boards),groups=assign(ds,seed),receipt=dict(receipt))
def check(ds,seed):
    val=base(ds,seed)
    maps=index(ds,seed,'train');mp=mate(ds,seed);t=side(ds,seed)
    lookup={wording(l):p['group']for p in policy(ds,seed)for l in p['labels']}
    hashes={};counts=[]
    for a in range(4):
        rows,info=histories(ds,seed,a,val)
        for i,entry in enumerate(rows):
            if i%(2*B)>=B:assert entry==val[1][i];continue
            g,name=maps[entry[2]]
            u,keys,v,w=inspect_prompt(entry[0])
            assert u+'(none)'+w==val[2][i][0]
            if not keys:continue
            assert name not in keys and t[g]==info['x']
            source={lookup[x]for x in keys}
            assert source=={g if a in (0,3) else mp[g]}
        hashes[a]=info['boardhash'];counts.append(info['memos'])
    assert len(set(counts))==1 and hashes[0]==hashes[2]!=hashes[1]==hashes[3]
    pro=probes(ds,seed,'new');swap=swapped(ds,seed);look=index(ds,seed,'test')
    for a,b in zip(pro,swap):
        assert a[1:]==b[1:] and (a[0]==b[0])==(look[a[2]][0]not in t)
        assert sum(u!=v for u,v in zip(a[0],b[0]))==int(a[0]!=b[0])
    print(ds,seed,assign(ds,seed),counts[0],fp(swap))
if __name__=='__main__':
    for ds in DSETS:
        for s in SEEDS:check(ds,s)
    print('passed 24 service assignments')
