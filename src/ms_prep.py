"""Freeze the train/test panels before seeing model predictions."""
from ms import *
from massive_data import data
from collections import Counter
from transformers import AutoTokenizer

def fresh(name,values):
    with name.open('xb') as f:np.savez(f,**values)
    return digest(name)


def frames():
    rows={}
    uid={}
    sig=set()
    for lang,z in data(LANGS):
        table=[]
        test={}
        for v in sorted(z,key=lambda v:int(v['id'])):
            part=v['partition'];txt=' '.join(v['utt'].split())
            assert v['locale']==lang and v['scenario'] in LABELS[1]
            item=(txt,LANGS.index(lang),LABELS[1].index(v['scenario']),int(v['id']))
            if part=='train':table.append(item)
            if part=='test':
                sig.add(txt)
                test[item[-1]]=item
        assert len(table)==11514 and len(test)==2974
        rows[lang]=table
        uid[lang]=test
    ids=sorted(uid[OLD[0]])
    assert all(ids==sorted(t) for t in uid.values())
    panel=np.random.default_rng([SEED,0]).permutation(ids)[:2500]
    full=[uid[g][j] for g in OLD for j in panel]+[uid[g][j] for g in NEW for j in ids]
    assert len(full)==N+NEWN
    # Include every remaining test string for the encoded-collision check.
    pset=set(panel)
    full+=[uid[g][j] for g in OLD for j in ids if j not in pset]
    start=len(full)
    assert start==24*2974
    blocked={};raw=set()
    counts=[]
    for i,g in enumerate(LANGS):
        table=rows[g]
        before=len(full)
        bound=3*(384 if g in OLD else 1024)+512
        cross=repeat=0
        # Sorting by random permutation within locale makes disjoint seed
        # samples possible without symbol- or length-dependent selection.
        for j in np.random.default_rng([SEED,2,i]).permutation(len(table)):
            row=table[j]
            if row[0] in sig:cross+=1;continue
            if row[0] in raw:repeat+=1;continue
            if not row[0]:continue
            full.append(row);raw.add(row[0])
            if len(full)-before==bound:break
        assert len(full)-before==bound
        counts.append(dict(lang=g,considered=bound+cross+repeat,cross=cross,repeat=repeat))
    assert not set(z[3] for z in full[:start])&set(z[3] for z in full[start:])
    print('selected candidate pool',len(full),'cross-split exclusions',sum(c['cross'] for c in counts),
          'training repeat exclusions',sum(c['repeat'] for c in counts),'old text duplicates',N-len(set(z[0] for z in full[:N])))
    return full,start,counts


def encode(full,start,model,task):
    tok=AutoTokenizer.from_pretrained(ROOT/'models'/model,local_files_only=True,trust_remote_code=False)
    enc=lambda v:tok.encode(v,add_special_tokens=False)
    suffix=options(model,task)
    answers=[enc(v) for v in suffix]
    assert all(len(v)==1 for v in answers)
    letters=np.array([v[0] for v in answers],np.int32)
    assert len(set(letters))==len(suffix)
    front=prefix(task)
    for txt in [front+v+SUFFIX for v in ('alarm','おはよう','N',full[268][0])]:
        for i,k in enumerate(letters):
            assert enc(txt+' '+string.ascii_uppercase[i])==enc(txt)+[int(k)]
    # Tokenize the full context, shortening only the request on overflow.
    # Suffix must be a stable right boundary for every shortened sequence.
    intro=enc(front.rstrip());trail=enc('Request:'+SUFFIX)[len(enc('Request:')):]
    assert len(trail)>=2 and len(intro)+len(trail)+48<=WIDTH
    x=np.full((len(full),WIDTH),tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,np.int32)
    ll=np.zeros(len(x),np.int32);truncated=np.zeros(len(x),bool)
    seen=set();unique=np.ones(len(x),bool)
    for i in range(0,len(full),1024):
        prompts=[front+row[0]+SUFFIX for row in full[i:i+1024]]
        ids=tok(prompts,add_special_tokens=False,padding=False,return_attention_mask=False).input_ids
        for j,txt in enumerate(ids,i):
            if len(txt)>WIDTH:
                assert txt[:len(intro)]==intro and txt[-len(trail):]==trail,(model,task,j,txt[-5:],trail)
                txt=txt[:WIDTH-len(trail)]+trail
                truncated[j]=True
            x[j,:len(txt)]=txt
            ll[j]=len(txt)
            h=hashlib.sha256(x[j,:ll[j]].tobytes()).digest()
            unique[j]=h not in seen
            seen.add(h)
    assert np.all(ll>0) and np.all(ll<=WIDTH)
    rec=dict(model=model,task=task,prefix=len(intro),suffix=len(trail),old_mean=float(ll[:N].mean()),
             old_max=int(ll[:N].max()),old_trunc=int(truncated[:N].sum()),old_repeat=int((~unique[:N]).sum()),
             new_trunc=int(truncated[N:N+NEWN].sum()),train_collisions=int((~unique[start:]).sum()))
    print('input',rec)
    return dict(x=x,length=ll,pad=x.dtype.type(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id),
                letters=letters,truncated=truncated),unique,rec


def run():
    decisions()
    assert not PREP.exists()
    full,start,counts=frames()
    common=np.array([v[1:] for v in full],np.int32)
    meta=dict(protocol=digest(NOTE),raw=SHA,train=counts,old_repeat=N-len(set(z[0] for z in full[:N])),
              code={p:digest(ROOT/'src'/p) for p in ['ms.py','ms_prep.py','massive_data.py']},
              models={m:digest(ROOT/f'env/{m}.json') for m in MODELS},files={},encoding=[])
    values={};allowed=np.ones(len(full),bool);allowed[:start]=False
    for model in MODELS:
        for task in range(2):
            data,unique,rec=encode(full,start,model,task)
            values[model,task]=data
            allowed&=unique
            meta['encoding'].append(rec)
    groups={}
    for i,g in enumerate(LANGS):
        train=np.flatnonzero((common[:,0]==i)&allowed)
        amount=384 if g in OLD else 1024
        assert len(train)>=amount*len(SEEDS),(g,len(train))
        groups[g]=train[:amount*len(SEEDS)].reshape(len(SEEDS),amount)
    train=np.sort(np.concatenate(list(groups.values()),axis=1).ravel())
    assert train.min()>=start and len(train)==3*(7680+4096) and len(np.unique(train))==len(train)
    orders={}
    for j,seed in enumerate(SEEDS):
        for t,langs in enumerate((OLD,NEW)):
            part=np.concatenate([groups[g][j] for g in langs])
            sel=np.random.default_rng([SEED,3,seed,t]).permutation(part)
            orders[f'index_{t}_{seed}']=np.searchsorted(train,sel)
        orders[f'replay_{seed}']=np.random.default_rng([SEED,4,seed]).permutation(orders[f'index_0_{seed}'])[:1024]
    for (model,task),z in values.items():
        for part,ix in [('train',train),('old',np.arange(N)),('new',np.arange(N,N+NEWN))]:
            f=source(model,task,part)
            values_out={k:v[ix] if k in ('x','length','truncated') else v for k,v in z.items()}
            values_out.update(key=common[ix,task],lang=common[ix,0],id=common[ix,2])
            if part=='train':values_out.update(orders)
            meta['files'][f.name]=fresh(f,values_out)
    print('prepared',stamp(PREP,meta))

if __name__=='__main__':run()
