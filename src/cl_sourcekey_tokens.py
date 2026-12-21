"""Check training token counts, sorted per-batch content and all answer boundaries."""
from cl_sourcekey import *
from transformers import AutoTokenizer
def inspect(m):
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models'/m),local_files_only=True,trust_remote_code=False)
    def encode(z):return tok(z,add_special_tokens=False,return_attention_mask=False).input_ids
    def describe(rows):
        t=a=pad=longest=target=0;checks=[]
        assert len(rows)==12800
        for i in range(0,len(rows),1000):
            part=rows[i:i+1000];x,y=zip(*part)
            p=encode(list(x));g=encode([' '+v for v in y])
            ids=encode([u+' '+v for u,v in part])
            assert all(b+c==d and tok.eos_token_id not in d for b,c,d in zip(p,g,ids))
            longest=max(longest,max(map(len,ids)))
            target=max(target,max(map(len,g))+1)
            assert tok.batch_decode(g,clean_up_tokenization_spaces=False,skip_special_tokens=False)==[' '+v for v in y]
            t+=sum(map(len,ids));a+=sum(map(len,g))+len(part)
            for j in range(0,len(part),B):
                checks.append(fp([sorted(p[j:j+B]),g[j:j+B]]))
                pad+=((max(map(len,ids[j:j+B]))+7)//8)*8*B
        assert len(checks)==STEPS and target<=55 and longest<255
        return dict(tokens=t,scored=a,padded=pad,fp=fp(checks),max_length=longest,max_target=target)
    for s in SEEDS:
        old=loads(FOLDER/str(s)/('tokens_'+m+'.json'))
        assert old['proof']==sha(PROOF)
        audit={}
        for branch,first in product(BEFORE,KEYS):
            tags=[sample(branch,first,k)for k in KEYS]
            specs=[describe(records(s,key))for key in tags]
            assert all(specs[0][k]==specs[1][k]for k in ('tokens','scored','fp'))
            assert specs[0]['scored']==old['training'][SCHEDULE[branch]][1]
            check=encode(records(s,testfile(branch,first)))
            assert len(check)==320 and max(map(len,check))<255
            assert all(tok.eos_token_id not in r for r in check)
            for k,v in zip(tags,specs):
                audit[k]=v
            print('paired',m,s,branch,first,specs[0]['tokens'],specs[0]['padded'],specs[1]['padded'],flush=True)
        path=SOURCE/str(s)/('tokens_'+m+'.json')
        info=dict(proof=sha(STAMP),old=sha(PROOF),audit=audit)
        if path.is_file():assert loads(path)==info
        else:path.write_text(compact(info))
        print('verified',m,s,sha(path),flush=True)
if __name__=='__main__':
    assert sha(ROOT/'models/olmo1/tokenizer.json')==sha(ROOT/'models/olmo7/tokenizer.json')
    inspect('olmo1');inspect('olmo7')

