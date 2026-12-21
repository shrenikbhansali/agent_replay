"""339. Exact forked LoRA recipients on the approved plans from one-check collectors."""
import resample_branch as branch
from gifts import ROOT,sha,location,get,sample,digest
import sys
def name(a):return f'deep339_{a.source}_{a.area}_{a.collection}_{a.size}_{a.seed}_{a.tag}'
old=branch.sources
def files():return old()+[ROOT/'src'/'gifts.py',ROOT/'src'/'giftdeep.py',ROOT/'notes'/'338_transfer_pre.md',ROOT/'notes'/'339_deep_pre.md']
def collect(a,bs):
    d=get(a.source,a.area)
    assert list(bs)==d['order']and a.collection==336 and a.tag in ('all','exclusive')
    left,right=sample(d,a.tag,a.seed-731)
    sig=dict(gift=sha(location(a.source,a.area)),P=digest(left),B=digest(right),rule=a.tag,seed=a.seed)
    hist={}
    for k,plans in zip(branch.ARMS,(left,right)):
        past={};hist[k]=[]
        for j,block in enumerate(branch.blocks(bs)):
            for u in block:
                if u in plans:
                    names,pairs=plans[u]
                    assert d['stage'][u]==j
                    past[u]=dict(nodes=tuple((i,i)for i in names),links=tuple(map(tuple,pairs)))
            hist[k].append(dict(past))
        assert list(past)==list(plans)
    assert hist['UP'][0]==hist['UL'][0]
    return hist,sig
def main():
    branch.sources=files;branch.name=name;branch.collect=collect
    p=branch.arguments()
    if sys.argv[1]in ('dry','check'):
        for query in sys.argv[2:]:
            a=p.parse_args(query.split(','))
            if sys.argv[1]=='check':branch.grade(a)
            else:
                q=branch.make(a)
                print('public schedule',name(a),[(r['same'],r['UP'],r['UL'])for r in q['coupling']],flush=True)
    else:branch.learn(p.parse_args())
if __name__=='__main__':main()
