"""Rater sensitivity for the two NLLB systems. Keep same systems, never impute a rating."""
from stats_io import *
from wmt_inputs import OUT
import wmt_data as wd
import tarfile
from collections import Counter


def read(lang,triples):
    path=f'generalMT2023/{lang}/mqm_generalMT2023_{lang}.'+('3ratingsPerSegment.tsv.tar.gz' if triples else 'tsv')
    meta=load(ROOT/('env/wmt3.json' if triples else 'env/wmt.json'))['files'][path]
    assert digest(OUT/path)==meta['sha256']
    data=defaultdict(lambda:defaultdict(lambda:[0,0,set(),set()]))
    if triples:
        arc=tarfile.open(OUT/path)
        entry,=arc.getmembers()
        assert entry.isfile() and entry.size<300000000
        fp=arc.extractfile(entry)
    else:fp=(OUT/path).open('rb')
    sev=Counter()
    with fp:
        next(fp)
        for line in fp:
            if not line.startswith(b'NLLB_'):continue
            sys,doc,i,j,r,s,t,c,se,more=line.decode().rstrip('\n').split('\t',9)
            if sys not in wd.PAIRS['23'][0]:continue
            se=se.lower();sev[se]+=1
            if se=='hotw-test':continue
            assert se in ('no-error','neutral','major','critical','minor') and r
            w=data[(doc,i,sys)][r]
            if not c.lower().startswith('source'):
                w[0]|=int(se in ('major','critical'))
                w[1]|=int(se in ('major','critical','minor'))
            w[2].add(wd.cleaned(s));w[3].add(wd.cleaned(t))
    if triples:arc.close()
    print('read',lang,triples,sev,'nraters',Counter(map(len,data.values())))
    return data


def counts(y,mode,**meta):
    x,z=y.T
    freq=np.bincount(2*x+z,minlength=4)
    return dict(**meta,mode=mode,n=len(y),n00=freq[0],n01=freq[1],n10=freq[2],n11=freq[3],
                regression=freq[1]/max(1,len(y)),improvement=freq[2]/max(1,len(y)),net=(freq[1]-freq[2])/max(1,len(y)))


def report(lang):
    base=read(lang,False)
    other=read(lang,True)
    u,v=wd.PAIRS['23'][0]
    arr=[];checks=Counter();ids=[]
    diags=[]
    for doc,i in sorted(set((x,y) for x,y,z in base)):
        a,b=base[doc,i,u],base[doc,i,v]
        c,d=other[doc,i,u],other[doc,i,v]
        if not a or not b:checks['without_first']+=1;continue
        assert len(a)==len(b)==1 and set(a)==set(b)
        r=next(iter(a))
        sa,sb,ta,tb=a[r][2],b[r][2],a[r][3],b[r][3]
        checks['first_multitext']+=int(max(len(x) for x in [sa,sb,ta,tb])>1)
        checks['first_disjoint_source']+=int(not sa.intersection(sb))
        paired=len(c)==3 and len(d)==3 and set(c)==set(d)
        if not paired:checks['not_three_paired']+=1;continue
        unequal=any(not sa.intersection(c[k][2]) or not sb.intersection(d[k][2])
                    or not ta.intersection(c[k][3]) or not tb.intersection(d[k][3]) for k in c)
        checks['no_common_text']+=int(unequal)
        if r in c:
            checks['first_rater_in_3']+=1
            checks['first_rater_matches']+=int(c[r][:2]==a[r][:2] and d[r][:2]==b[r][:2])
        ident=bool(ta==tb and len(ta)==len(tb)==1)
        data=np.array([[a[r][:2],b[r][:2]]]+[[c[t][:2],d[t][:2]] for t in sorted(c)])
        exact=not unequal and bool(sa.intersection(sb)) and all(len(z)==1 for z in (sa,sb,ta,tb))
        diags.append((ident,exact))
        ids.append(hashlib.sha256(json.dumps([doc,i]).encode()).hexdigest())
        arr.append(data)
    print('pairs',lang,len(arr),checks)
    if not arr:return []
    arr=np.array(arr)
    same,clean=np.array(diags).T
    np.savez_compressed(RES/f'wmt3_{lang}.npz',ids=np.array(ids),grades=arr,same=same,clean=clean)
    rows=[]
    for key,ok in [('all',np.ones_like(same)),('same',same),('different',~same),('clean',clean),
                   ('clean_different',clean&~same)]:
        if not ok.any():continue
        for j,col in enumerate(('major','any')):
            first=arr[ok,0,:,j]
            y=arr[ok,1:,:,j]
            a=y.sum(1)
            args=dict(language=lang,subset=key,target=col)
            for typ,z in [('initial',first),('majority',(a>=2).astype(int)),('all_raters',y.reshape(-1,2))]:
                rows.append(counts(z,typ,**args))
            # Strict event requires unanimous grades on both sides. Denominator is all matched segments.
            strict=np.stack([a[:,0]!=0,a[:,1]==3],1).astype(int)
            w=counts(strict,'unanimous_regression',**args)
            for col2 in ['n00','n11','n10','net','improvement']:w[col2]=''
            w['n10']=int(np.sum((a[:,0]==3)&(a[:,1]==0)))
            w['improvement']=w['n10']/w['n']
            rows.append(w)
            for m in range(2):
                p=y[:,:,m]
                disagreements=(p!=np.roll(p,1,axis=1))
                rows.append(counts(np.stack([p,np.roll(p,1,axis=1)],2).reshape(-1,2),f'within_system_{m}',**args))
            if j==0 and key in ('clean','same','all','clean_different'):
                for w in rows[-6:]:print(key,w['mode'],w['n'],w['n01'],w['n10'],round(100*w['regression'],2))
    return rows


if __name__=='__main__':
    z=report('ende')+report('zhen')
    if z:write('wmt3.csv',z)
