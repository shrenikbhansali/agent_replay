"""Preflight, then use training annotations in a separate pass. Never feed them to unsupervised variants."""
from cl_pair import *
from cl_delta_report import save,grouped,DEST
from cl_delta import data as corpus,wording,default
from itertools import product
import sys
def preread(ds,m,s,token=None):
    prev,d,h,subset,group,choice,comp,lists=selection(ds,m,s,True)
    q=prompts(subset,group,'panel')
    n=int(len(q)/3)
    assert n in (9*N,12*N)
    small,smallcomp,smalllists,picks=context(ds,m,s)
    assert picks==choice[:N]and small==h and smallcomp==comp[:N]and smalllists==lists
    with np.load(prev/'decisions.npz')as f:
        exclude=f['exclude']
        for x,y in zip(comp,choice):
            assert subset['catalog'][x['service']][exclude[x['unit']]]==y['pair']
    cost={}
    if token:
        widths=[len(v)for v in token(q,add_special_tokens=False,return_attention_mask=False).input_ids]
        cost=dict(chosen=n,chosen_tokens=sum(widths[:n]),triple=len(q),triple_tokens=sum(widths))
    sets={}
    for arm in DISTINCT:
        ctx=(h,comp,lists,choice) if arm=='triple'else(h,smallcomp,smalllists,picks)
        rows=rows_for(ctx,ds,s,arm)
        assert len(rows)==N*M
        for i,r in enumerate(rows):
            _,service,keys,values,question,role,_=parse(r['text'])
            first=h[r['index']]
            assert r['y']==first[1] and parse(first[0])[4]==question
            assert role==r['role']
            if not keys:
                assert arm in ('repeat','live')and first[0]==r['text']and r['goal']==r['y']
                continue
            assert len(keys)==4 and keys[r['slot']]==r['key'] and values[r['slot']] in (0,1,2)
            assert r['goal']==(r['y']if role=='review'else values[r['slot']])
            if role=='live'and arm not in ('uniform','confirm'):assert r['goal']!=r['y']
            if role=='review'and arm!='confirm':
                assert r['text']==rows[i-3]['text'][:-len('live. Route:')]+'review. Route:'
        sets[arm]=rows
    assert sets['live'][0::4]==sets['pair'][0::4]
    assert all(a==b for i,(a,b)in enumerate(zip(sets['live'],sets['pair']))if i%4!=3)
    assert sets['confirm'][3::4]==sets['pair'][3::4]
    assert sets['triple'][0::4]==sets['pair'][0::4]
    assert sets['triple'][3::4]==sets['pair'][3::4]
    for i in range(3):
        assert all(r['goal']==v['goal'] for r,v in zip(sets['noise'][i::4],sets['pair'][i::4]))
    labels=np.eye(3)[[x['goal']for x in sets['pair']]]
    full,y=trained(ds,s,h,sets['pair'],labels)
    assert [r for r in full if r[4]!='added']==stream(ds,s,'other',B)
    assert max(abs(y.reshape(N,36,3)[:,-M:,:].reshape(-1,3)-labels[permutation(ds,s)]).ravel())==0
    print(ds,s,'synthesis',fp(sets['pair'])[:12],len(set(x['unit']for x in sets['pair'])),cost,flush=True)
    return (h,smallcomp,smalllists,picks),sets,cost

def audit(ds,m,s,ctx,sets,create=True):
    h,comp,lists,choice=ctx
    uid={x[0]:x for x in corpus(ds,s,'new','train')}
    def gold(n):
        item=uid[h[n][2]]
        assert default(item)==h[n][1]
        return wording(item[2]['labels'][item[3]])
    def assess_arm(rows):
        keys=[];present=[];y=[]
        for r in rows:
            name=gold(r['index'])
            _,choices,a,_=inspect_prompt(r['text'])
            keys.append(name==r['key'])
            present.append(name in choices)
            y.append(a[choices.index(name)] if name in choices and r['role']=='live'else r['y'])
        return np.array(y),np.array(keys),np.array(present)
    key=[gold(c['i'])for c in comp]
    y,_,_=assess_arm(sets['pair'])
    location=DEST/('pair_'+m)
    location.mkdir(parents=True,exist_ok=True)
    path=location/f'oracle_{ds}_{s}.npz'
    if create and not path.exists():np.savez(path,y=y,keys=key,pair=fp(sets['pair']))
    with np.load(path)as z:
        assert np.array_equal(z['y'],y)and z['keys'].tolist()==key and str(z['pair'])==fp(sets['pair'])
    table=[]
    full=dict(**sets,truekey=rows_for(ctx,ds,s,'truekey',key),oracle=sets['pair'],default=sets['pair'])
    for a,rows in full.items():
        truth,correct,found=assess_arm(rows)
        live=np.array([x['role']=='live'for x in rows])
        norm=np.array([x['y']for x in rows])
        raw=np.array([x['goal']for x in rows])
        if a=='default':raw=norm
        if a=='oracle':raw=truth
        if a=='truekey':assert np.array_equal(raw,truth)and correct.all()
        if a not in ('own','repeat','uniform','live'):assert (raw[~live]==truth[~live]).all()
        eq=raw==truth;changed=truth!=norm;calls=raw!=norm
        table.append(dict(ds=ds,model=m,seed=s,method=a,fp=fp(rows),key=correct[live].mean(),present=found[live].mean(),
                    accuracy=eq.mean(),live=eq[live].mean(),switch=changed[live].mean(),synth=calls[live].mean(),
                    correct_changes=(eq&changed).sum()/max(1,changed.sum()),false=(~eq&calls&~changed).sum()/max(1,calls.sum())))
    print('main',s,ds,*[round(v,4)for v in [table[0]['key'],table[0]['accuracy'],table[0]['switch']]],flush=True)
    return table

def check(m='olmo1',do_token=False):
    token=None
    if do_token:
        from transformers import AutoTokenizer
        token=AutoTokenizer.from_pretrained(str(ROOT/'models'/m),local_files_only=True,trust_remote_code=False)
    summary=[];effort=[]
    for ds,s in product(DSETS,SEEDS):
        ctx,sets,cost=preread(ds,m,s,token)
        effort.append(dict(ds=ds,model=m,seed=s,**cost))
        summary.extend(audit(ds,m,s,ctx,sets))
    location=DEST/('pair_'+m)
    save(location/'labels.csv',summary)
    save(location/'labels_means.csv',list(grouped(summary,['ds','model','method'],['key','present','accuracy','live','switch','synth','correct_changes','false'],True)))
    if do_token:save(location/'queries.csv',effort)
    print('checked',len(summary))
if __name__=='__main__':check(do_token='tok'in sys.argv)

