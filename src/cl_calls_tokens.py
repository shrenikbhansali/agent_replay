"""Check every suffix boundary and input/output token multiset in the matched arms."""
from cl_calls import *
from collections import Counter
from transformers import AutoTokenizer
from pathlib import Path
import sys,os
def inspect(m):
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models'/m),local_files_only=True,trust_remote_code=False)
    def encode(rows):
        return tok(rows,add_special_tokens=False,return_attention_mask=False).input_ids
    longest=0;target=0
    assert len(tok)>0
    for s in SEEDS:
        audit={}
        def examine(rows):
            nonlocal longest,target
            t=0;a=0;profile=[];w=[]
            for i in range(0,len(rows),1000):
                part=rows[i:i+1000];x,y=zip(*part)
                p=encode(list(x));g=encode([' '+v for v in y])
                ids=encode([u+' '+v for u,v in part])
                assert all(b+c==d and tok.eos_token_id not in d for b,c,d in zip(p,g,ids))
                longest=max(longest,max(map(len,ids)))
                target=max(target,max(map(len,g))+1)
                decoded=tok.batch_decode(g,clean_up_tokenization_spaces=False,skip_special_tokens=False)
                assert decoded==[' '+v for v in y]
                t+=sum(map(len,ids));a+=sum(map(len,g))+len(part)
                for j in range(0,len(part),B):
                    profile.append(fp([sorted(p[j:j+B]),sorted(g[j:j+B])]))
                    w.append(max(map(len,ids[j:j+B])))
            return t,a,fp(profile),sum(((z+7)//8)*8*B for z in w)
        for k in ['initial0','initial1',*STAGES[1:]]:
            audit[k]=examine(fetch(s,k))
        for v,u in [('initial0','initial1'),('steady','shuffle'),('familiar','permuted'),('fresh','randomized')]:
            assert audit[v][:3]==audit[u][:3]
        questions=fetch(s,'test')
        prompts=encode([q['prompt']for q in questions])
        assert all(tok.eos_token_id not in y for y in prompts)
        schema=fetch(s,'schema')
        p=[(q['prompt'],v)for q in fetch(s,'probes')for v in candidates(q,schema)]
        examine(p)
        assert target<=55 and longest<=255
        print('verified',m,s,longest,target,[(k,v[0],v[-1])for k,v in audit.items()],flush=True)
        out=FOLDER/str(s)/('tokens_'+m+'.json')
        d=compact(dict(proof=sha(PROOF),training=audit))
        if out.exists():assert out.read_text()==d
        else:out.write_text(d)
if __name__=='__main__':inspect(sys.argv[1])
