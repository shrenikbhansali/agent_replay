"""Create length bands and pair-disjoint matched training/test sets."""
from euro import *
from euro_source import words,pairs
from collections import Counter
from transformers import AutoTokenizer
from time import time

CODE=('sent.py','euro.py','euro_source.py','euro_prep.py')

def group():
    by=[[]for b in BANDS]
    seen=0
    groups=np.full(31,-1,'i')
    for band,(a,b) in enumerate(BANDS):groups[a:b+1]=band
    start=time()
    for i,a,b in pairs():
        seen+=1
        if a.startswith('<')or b.startswith('<'):continue
        n=words(a)
        if not 0<n<=30:continue
        k=int(groups[n])
        m=words(b)
        if not BANDS[k][0]<=m<=BANDS[k][1]:continue
        by[k].append((i,a,b))
        if i%500_000==0:print('source',i,round(time()-start))
    totals=list(map(len,by))
    assert seen==2007723 and totals==[33948,128005,451038,422679],(seen,totals)
    test=[];train=[];pools=[];info=[]
    for k,group in enumerate(by):
        seq=np.random.default_rng([SEED,0,k]).permutation(len(group))
        start=len(test)
        for v in seq[:N//2]:
            i,a,b=group[v]
            test.extend([(i,a,0,k),(i,b,1,k)])
        d=test[start:]
        one={z[1]for z in d[::2]};two={z[1]for z in d[1::2]}
        stat=dict(band=k,eligible=len(group),repeats=N-len(one|two),ambiguous=len(one&two),
                  same=sum(z[1]==o[1]for z,o in zip(d[::2],d[1::2])))
        print('test',stat)
        info.append(stat);pools.append(seq[N//2:])
    assert len(test)==TEST
    used=set(x[1]for x in test)
    for k,(group,order) in enumerate(zip(by,pools)):
        # Final train/test exclusion is done in iteration order, jointly
        # for the normalized strings and every tokenizer.
        for v in order:
            i,a,b=group[v]
            if a==b or a in used or b in used:continue
            train.extend([(i,a,0,k),(i,b,1,k)])
            if len(train)>=2*len(group):break
            # Rough pool bound (strictly per band, after raw test exclusion).
            if len(train)-sum(t['pool']*2 for t in info[:k])>=16384:break
        info[k]['pool']=len(train)//2-sum(t['pool']for t in info[:k])
        print('candidates',k,info[k]['pool'])
    print('all test raw repeats',TEST-len(used),'pools',len(train))
    return test+train,info


def encode(items,model):
    tok=AutoTokenizer.from_pretrained(ROOT/'models'/model,local_files_only=True,trust_remote_code=False)
    enc=lambda x:tok.encode(x,add_special_tokens=False)
    intro=enc(PREFIX.rstrip());tail=enc('Text:'+SUFFIX)[len(enc('Text:')):]
    ids=[enc(v)for v in options(model)]
    assert all(len(v)==1 for v in ids)
    letters=np.array([a[0]for a in ids],'i')
    assert letters[0]!=letters[1] and len(tail)>=2
    for i in list(range(3))+list(range(100,len(items),4096)):
        t=PREFIX+items[i][1]+SUFFIX
        assert all(enc(t+' '+char)==enc(t)+v for v,char in zip(ids,'AB'))
    pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    x=np.full((len(items),WIDTH),pad,dtype='i')
    ll=np.zeros(len(items),'i');full=ll.copy()
    for k in range(0,len(items),2048):
        prompts=[PREFIX+a[1]+SUFFIX for a in items[k:k+2048]]
        q=tok(prompts,add_special_tokens=False,padding=False,return_attention_mask=False).input_ids
        for i,t in enumerate(q,k):
            full[i]=len(t)
            assert t[-len(tail):]==tail
            if len(t)>WIDTH:
                assert t[:len(intro)]==intro
                t=t[:WIDTH-len(tail)]+tail
            x[i,:len(t)]=t
            ll[i]=len(t)
    print('encoded',model,len(items),'max',int(full.max()),'over',int((full>WIDTH).sum()))
    return dict(x=x,length=ll,raw_length=full,pad=np.int32(pad),letters=letters)


def prepare():
    design()
    source,info=group()
    pack={key:encode(source,key) for key in MODELS}
    def key(model,i):
        d=pack[model]
        return d['x'][i,:d['length'][i]].tobytes()
    seen={m:{key(m,i)for i in range(TEST)}for m in MODELS}
    raw=set(x[1]for x in source[:TEST])
    duplicates={m:TEST-len(v)for m,v in seen.items()}
    train=[];counts=np.zeros(4,int);skip=np.zeros(4,int)
    for i in range(TEST,len(source),2):
        a,b=source[i],source[i+1]
        k=a[3]
        assert a[0]==b[0] and a[2]==0 and b[2]==1 and b[3]==k
        if counts[k]>=1024:continue
        if a[1] in raw or b[1] in raw or any((key(m,i) in seen[m] or key(m,i+1) in seen[m] or key(m,i)==key(m,i+1))for m in MODELS):
            skip[k]+=1
            continue
        counts[k]+=1
        for j in (i,i+1):
            train.append(j);raw.add(source[j][1])
            for m in MODELS:seen[m].add(key(m,j))
    print('kept training pairs',counts,'skipped',skip)
    assert all(counts==1024)and len(train)==TRAIN
    sel=np.r_[np.arange(TEST),train]
    row=np.array([source[i][0]for i in sel],np.int32)
    y=np.array([source[i][2]for i in sel],np.int32)
    k=np.array([source[i][3]for i in sel],np.int32)
    assert len(np.unique(row))==len(row)//2 and np.all(row[::2]==row[1::2])
    assert np.all(y==np.arange(len(y))%2)
    assert np.all(k[:TEST]==np.arange(TEST)//N)
    sig=save(BASE/'labels.npz',source=row,y=y,band=k)
    prepared={};lengths=[]
    for m,d in pack.items():
        prepared[m]={}
        for part in [0,1,2,3,'train']:
            ix=slice(TEST,None)if part=='train'else slice(N*part,N*(part+1))
            loc=sel[ix]
            ll=d['length'][loc];before=d['raw_length'][loc]
            stats=dict(model=m,part=part,max=int(before.max()),tokens=int(ll.sum()),
                truncated=int((before>WIDTH).sum()),extra=len(loc)-len({key(m,j)for j in loc}))
            if part!='train':
                groups=[{key(m,j)for j in loc[side::2]} for side in range(2)]
                stats['ambiguous']=len(groups[0]&groups[1])
            print('profile',stats)
            lengths.append(stats)
            prepared[m][str(part)]=save(path(m,part),x=d['x'][loc],length=ll,raw_length=before,
                              pad=d['pad'],letters=d['letters'],key=y[ix],id=row[ix])
    cfg=dict(plan=digest(PLAN),source=SIG,inputs=info,labels=sig,models={k:digest(ROOT/f'env/{k}.json')for k in MODELS},
             code=codes(CODE),prepared=prepared,profiles=lengths,skipped=skip.tolist(),duplicates=duplicates)
    print('prepared',stamp(PREP,cfg))

if __name__=='__main__':prepare()

