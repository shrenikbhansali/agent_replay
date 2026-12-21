"""Integrity checks, true-history isolation and token bounds before any training."""
from cl_directory_score import *

def check():
    data=population()
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models/olmo1'),local_files_only=True,trust_remote_code=False)
    encode=lambda v:tok(v,add_special_tokens=False,return_attention_mask=False).input_ids
    print('records',len(data),'digest',fp(data),'fields',Counter(x['pred']for x in data.values()))
    assert all(len({norm(k)for k in v['value']})==5 for v in data.values())
    assert len({norm(x)for v in data.values()for x in v['value']})==410
    assert len({norm(x['key'])for x in data.values()})==82
    assert all(y in e and str(a)in e for v in data.values()for y,a,e in zip(v['value'],v['years'],v['sent']))
    for s in SEEDS:
        pairs=set()
        warm=stream(s,1,'warm')[0]
        assert len(warm)==B*WARM
        def tuples(data):return [(x['text'],x['y'])for x in data]
        seen=set(tuples(warm))
        pairs.update(seen)
        alltexts={}
        for t in (2,3):
            units={}
            for method in ARMS:
                log,b=stream(s,t,method)
                assert len(log)==b*STEPS
                units[method]=log
                pairs.update(tuples(log))
                if method!='future':seen.update(tuples(log))
                if method!='future':
                    for x in log:
                        name,year,mode,cards=extract(x['text'])
                        vals=set(cards.values())|{x['y']}
                        assert vals.isdisjoint(alltexts.setdefault(t,{v for z in data.values()for v in z['value'][t+1:]}))
            base,other=units['blank'],units['other']
            assert all(x['y']==y['y'] and x['fact']==y['fact'] and x['mode']==y['mode'] for x,y in zip(base,other))
            assert [x['text']for x in units['permute']]==[x['text']for x in units['fixed']]
            assert Counter(tuples(units['permute']))==Counter(tuples(units['shuffle']))
            for arm in ADDED:
                assert all(units[arm][20*i:20*i+16]==other[16*i:16*(i+1)]for i in range(STEPS))
            for arm in ('permute','rollback','future'):
                for i in range(STEPS):
                    for j in [16,18]:
                        l,a=units[arm][20*i+j:20*i+j+2]
                        assert l['text'].replace('\nMode: live','\nMode: archive')==a['text']and l['y']!=a['y']
            for method in ARMS:
                assert len(learned_lookup(s,t,method)[1])==82*t
            # Check exact normalized spans in addition to field equality, including the initial history.
            import re
            excluded={norm(v)for z in data.values()for v in z['value'][t+1:]}
            regex=re.compile(r'(?:^| )('+'|'.join(map(re.escape,sorted(excluded)))+r')(?= |$)')
            hits=Counter()
            for u,a in seen:
                for v in regex.findall(norm(u+' '+a)):hits[v]+=1
            print('exposure',s,t,'future spans',len(hits),sum(hits.values()),'distinct pairs',len(seen),flush=True)
            assert not hits
        for t,j in TESTS:
            examples=test(s,t,j)
            assert len(examples)==82*10
            words=[x['y']for x in examples]
            keys=[z['key']for z in data.values()]
            for i in range(0,len(examples),5):
                d,l,h,o,a=examples[i:i+5]
                assert l['text'].replace(l['y']+'\n',h['y']+'\n')==h['text']
                assert a['text']==h['text'].replace('\nMode: live','\nMode: archive')
                assert (h['text'],h['y'])not in seen
            found=list(items(examples,words,keys,learned_lookup(s,3,'other')))
            assert all(r['J']==1 for r in found)
            assert report(examples,['#']*len(words),keys)['heldout_direct']['F']==0
            pairs.update(tuples(examples))
        lengths=[]
        data0=list(pairs)
        for i in range(0,len(data0),3000):
            sample=data0[i:i+3000]
            ps=encode([x for x,y in sample])
            ys=encode([' '+y for x,y in sample])
            pa=encode([x+' '+y for x,y in sample])
            assert all(x+y==z and tok.eos_token_id not in z for x,y,z in zip(ps,ys,pa))
            lengths.extend(len(y)+1 for y in ys)
        print('tokenized',s,len(pairs),max(lengths),flush=True)
        assert max(lengths)<=48
    print('pass')
if __name__=='__main__':check()

