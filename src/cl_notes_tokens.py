"""Check every token boundary, target multiset, and minibatch cost before fitting."""
from cl_notes import *
from transformers import AutoTokenizer

def inspect(m):
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models'/m),local_files_only=True,trust_remote_code=False)
    def encode(rows):return tok(rows,add_special_tokens=False,return_attention_mask=False).input_ids
    longest=0;target=0;panel={}
    for s in SEEDS:
        def examine(rows):
            nonlocal longest,target
            assert len(rows)%B==0
            x,y=zip(*rows)
            p=encode(list(x));g=encode([' '+v for v in y])
            ids=encode([u+' '+v for u,v in rows])
            assert all(b+c==d and tok.eos_token_id not in d for b,c,d in zip(p,g,ids))
            longest=max(longest,max(map(len,ids)))
            target=max(target,max(map(len,g))+1)
            decoded=tok.batch_decode(g,clean_up_tokenization_spaces=False,skip_special_tokens=False)
            assert decoded==[' '+v for v in y]
            profile=[];w=[]
            for j in range(0,len(rows),B):
                profile.append(fp([sorted(p[j:j+B]),g[j:j+B]]))
                w.append(max(map(len,ids[j:j+B])))
            return (sum(map(len,ids)),sum(map(len,g))+len(g),fp(profile),
                  sum(((z+7)//8)*8*B for z in w),fp([p,g]))
        audit={k:examine(fetch(s,k))for k in ['initial0','initial1',*STAGES[1:]]}
        for u,v in PAIRS:assert audit[u][:3]==audit[v][:3]
        test=encode(fetch(s,'test'))
        assert all(tok.eos_token_id not in p for p in test)
        probe=examine(pairs(s))
        assert target<=48 and longest<=255
        print('verified',m,s,longest,target,[(k,v[0],v[3])for k,v in audit.items()],flush=True)
        d=dict(proof=sha(PROOF),training=audit,probe=probe,test=fp(test),lengths=[longest,target])
        panel[s]=record(path(s,'tokens_'+m),d)
    return panel
if __name__=='__main__':
    for m in ('olmo1','olmo7'):print('panel',m,fp(inspect(m)),flush=True)
