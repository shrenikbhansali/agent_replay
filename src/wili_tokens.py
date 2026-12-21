"""Tokenize one common, fully padded width. Do not open the answer keys."""
from wili import *
from transformers import AutoTokenizer
import stats_io as io


def main():
    protocol()
    info=load(BASE/'inputs.json')
    assert info['plan']==digest(NOTE) and info['settings']==digest(ROOT/'src/wili.py')
    raw=BASE/'inputs.jsonl.gz'
    assert info['inputs']==digest(raw)
    hashes={}
    for file in ASSETS:
        h=[digest(ROOT/'models'/m/file) for m in MODELS]
        assert len(set(h))==1
        hashes[file]=h[0]
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models'/MODELS[0]),trust_remote_code=False,local_files_only=True)
    def encode(x):return tok.encode(x,add_special_tokens=False)
    marker='===passage-820591==='
    chat=tok.apply_chat_template([dict(role='user',content=marker)],tokenize=False,add_generation_prompt=True)
    a,b=chat.split(marker)
    if not b.endswith('\n'):b+='\n'
    assert b.endswith('<|assistant|>\n')
    header=encode(a+QUESTION)
    after=b+AFFIX
    letter=[encode(' '+c) for c in LETTERS]
    assert all(len(k)==1 for k in letter)
    letter=np.array(letter).ravel()
    assert len(set(letter))==len(LETTERS)
    size=TOTAL+CAL
    x=np.zeros((size,WIDTH),dtype=np.int32)
    length=np.zeros(size,dtype=np.int32)
    plen=np.zeros(size,dtype=np.int32)
    choices=np.zeros(size,dtype=np.int32)
    digest_list=[];collisions=[]
    # Fixed token boundaries between the prompt, line and options avoid
    # data-dependent clipping of the alternatives. The passage is a prefix.
    with gzip.open(raw,'rt',encoding='utf8') as f:
        for start in range(0,size,2048):
            rows=[json.loads(next(f)) for _ in range(start,min(size,start+2048))]
            assert [r[0] for r in rows]==list(range(start,start+len(rows)))
            text=[r[1] for r in rows]
            tails=['\n\nOptions:\n'+'\n'.join(c+'. '+v for c,v in zip(LETTERS,options))+after
                   for i,t,options in rows]
            body=tok(text,add_special_tokens=False,return_attention_mask=False,verbose=False)['input_ids']
            suffix=tok(tails,add_special_tokens=False,return_attention_mask=False,verbose=False)['input_ids']
            # The assistant control token isolates the suffix from the variable
            # answer choices. Verify that each ending exactly matches the same ids.
            ending=encode(after[after.index('<|assistant|>'):])
            assert all(ending+[i]==encode(after[after.index('<|assistant|>'):]+' '+c)
                       for i,c in zip(letter,LETTERS))
            for j,((i,t,opts),q,z) in enumerate(zip(rows,body,suffix)):
                assert z[-len(ending):]==ending
                if i%193==0:
                    for c,btn in zip(LETTERS[:len(opts)],letter):
                        assert encode(tails[j]+' '+c)==z+[btn]
                ids=header+q[:EXCERPT]+z
                assert 0<len(ids)<=WIDTH,(i,len(ids),len(z))
                length[i]=len(ids)
                x[i,:len(ids)]=ids
                plen[i]=len(q)
                choices[i]=len(opts)
                digest_list.append(np_key(ids))
            if start%20480==0:print('tokenized',start,len(rows))
        assert not f.read()
    assert min(length)>0 and np.isin(choices,[2,8]).all()
    table_rows=[];seen=set()
    for t,name in enumerate((*TASKS,'calibration')):
        sl=table(t) if t<4 else slice(TOTAL,None)
        span=length[sl]
        dig=digest_list[sl]
        collision=len(dig)-len(set(dig));cross=sum(x0 in seen for x0 in dig)
        seen.update(dig)
        row=dict(task=t,name=name,n=len(span),min=span.min(),max=span.max(),duplicate=collision,
            earlier=cross,truncated=(plen[sl]>EXCERPT).sum(),raw_tokens=plen[sl].sum(),
            prompt_tokens=span.sum(),padded=len(span)*WIDTH,missing=(plen[sl]==0).sum())
        row={k:int(v) if k!='name' else v for k,v in row.items()}
        print(row)
        table_rows.append(row)
    out=BASE/'tokens.npz'
    with out.open('xb') as f:np.savez(f,x=x,length=length,passage=plen,choices=choices,letters=letter)
    print(stamp(BASE/'tokens.json',dict(code=digest(__file__),input=digest(BASE/'inputs.json'),
                settings=digest(ROOT/'src/wili.py'),file=digest(out),letters=letter.tolist(),
                files=hashes,prefix=header,affix=after,stats=table_rows)))
    io.write('wili/tokens.csv',table_rows)


if __name__=='__main__':main()
