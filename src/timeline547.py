"""Membership and order for a prospective, paired, six-stage development stream. No rollout data."""
import sqlite3, collections,sys,os
from trace499 import ROOT,Path,hx,sha,put,json
import rooms518 as home
import reserve502 as protect
import bridge521 as web
from shop_world import norm
DOC=ROOT/'notes/547_pre.md'
FILE=ROOT/'results/program/547/enrollment.json'
SHAPE={'home':(96,120),'grid':(112,168),'shop':(192,240)}
def pins():
    return {str(p.relative_to(ROOT)):sha(p)for p in [Path(__file__),DOC,home.FILE,home.PROOF,protect.RES,web.SPLIT,web.PROOF,
        *[ROOT/f'src/{s}.py'for s in ('rooms518','rooms509','reserve502','bridge521','shop_world','trace499')]]}
def rank(tag,a):return hx([10547,tag,a])
def gather(d):
    if d=='home':
        dev=home.panels()['development'];assert len(dev)==1509
        family=collections.defaultdict(list)
        for k in sorted(dev,key=lambda a:rank('home',a)):family[home.parts(k)[0]].append(k)
        assert len(family)==6
        train=[];tests=[]
        for f in sorted(family,key=lambda a:rank('family',a)):
            seq=family[f];assert len(seq)>=116
            train.append(seq[:96]);tests.extend(seq[96:116])
        packs={'I':[[k for s in train for k in s[16*j:16*j+16]]for j in range(6)],'B':train}
        return packs,tests
    if d=='grid':
        guard=protect.pilot()
        ts=sorted(guard['seeds'],key=lambda a:rank('grid',a))
        start=12400
        seq=[(t,s)for t in ts for s in range(start,start+24)]
        tests=[(t,s)for t in ts for s in range(12500,12506)]
        for t,s in seq+tests:protect.check(guard,'baby',t,s)
        packs={'I':[[k for k in seq if(k[1]-start)//4==j]for j in range(6)],
               'B':[seq[j:j+112]for j in range(0,len(seq),112)]}
        return packs,tests
    assert d=='shop'
    dev=web.panels()['development'];assert len(dev)==3641
    z=web.load(web.SPLIT);name='.bench/shop/corpus_full/train_goals.json'
    assert z['sources'][name]==sha(ROOT/name)
    src=web.load(ROOT/name)
    ids=[*dev,*z['groups']['bank'],*z['groups']['probe']]
    assert len(ids)==len({src[k]['asin']for k in ids})
    names=sorted(dev,key=lambda k:rank('shop',k))
    i=names[:1152];b=sorted(i,key=lambda k:rank('query',norm(src[k]['query'])))
    return {'I':[i[t:t+192]for t in range(0,len(i),192)],'B':[b[t:t+192]for t in range(0,len(b),192)]},names[1152:1392]
def metadata(d,keys):
    if d=='home':
        return {k:dict(room=home.parts(k)[1],noun=k.split('/')[2].split('-')[1].lower(),family=home.parts(k)[0])for k in keys}
    if d=='grid':return {k:dict(level=k[0],seed=k[1])for k in keys}
    src=web.load(ROOT/'.bench/shop/corpus_full/train_goals.json')
    return {k:dict(category=hx(norm(src[k]['query'])),product=hx(src[k]['asin']))for k in keys}
def build():
    out={};stats={}
    for d,(width,test_n)in SHAPE.items():
        packs,tests=gather(d)
        before=sum(packs['I'],[])
        assert len(set(before))==width*6==len(before) and len(tests)==len(set(tests))==test_n
        assert not set(tests)&set(before)
        assert set(before)==set(sum(packs['B'],[]))
        meta=metadata(d,before+tests)
        for order,table in packs.items():
            for j,b in enumerate(table):b.sort(key=lambda a:rank(['block',order],a))
        packs['R']=packs['B'][::-1]
        stat={}
        for f in meta[before[0]]:
            def values(z):return {meta[k][f]for k in z}
            old=values(before);new=values(tests)
            stat[f]=dict(training=len(old),probe=len(new),shared=len(old&new),
                         new_n=sum(meta[k][f]not in old for k in tests),
                         by={s:[len(values(b))for b in blocks]for s,blocks in packs.items()})
        tests.sort(key=lambda a:rank('probe',a))
        for order,table in packs.items():
            assert len(table)==6 and all(len(b)==width for b in table)and set(sum(table,[]))==set(before)
            print(d,order,[stat[f]['by'][order]for f in stat],flush=True)
        out[d]=dict(**packs,probe=tests)
        stats[d]=stat
    return dict(groups=out,stats=stats,pins=pins(),signature=hx(out))
def inventory():
    a=web.load(FILE)
    assert a['pins']==pins()and hx(a['groups'])==a['signature']
    return a
def requests(d,order='I',block=None):
    doc=inventory()['groups'][d]
    if order=='probe':keys=doc[order];assert block is None
    else:
        assert order in ('I','B','R')
        if block is None:keys=sum(doc[order],[])
        else:
            assert type(block)==int and 1<=block<=6
            keys=doc[order][block-1]
    return [tuple(k)for k in keys]if d=='grid'else keys
if __name__=='__main__':
    os.umask(0o077);meta=build()
    print('committed',put(FILE,dict(**meta,job=os.environ['SLURM_JOB_ID'])))
    a=inventory()
    for d,(w,t)in SHAPE.items():
        assert len(requests(d))==w*6 and len(requests(d,'probe'))==t
        print(d,[(k,[s[v]for v in ('training','probe','shared','new_n')])for k,s in a['stats'][d].items()])
    print('done',a['signature'])
