"""Verify all chat-template prefix and letter suffix boundaries for a fixed OLMo reader."""
from cl_notes_reader import *
from transformers import AutoTokenizer
import sys

def check(m,s):
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models/olmo7'),local_files_only=True,trust_remote_code=False)
    def enc(v):return tok(v,add_special_tokens=False,return_attention_mask=False).input_ids
    labels=enc(list(LABELS))
    assert all(len(v)==1 for v in labels)and len({v[0]for v in labels})==4
    x=read(m,s)
    toks=[]
    for j in range(0,len(x),512):
        rows=x[j:j+512]
        prompts0=[formatted(tok,a)for a in rows]
        for q,p in zip(rows,prompts0):
            assert p.endswith('\nThe best reply is')and q in p and q.count('Possible replies:\n')==1
        ids=enc(prompts0)
        for u,lab in zip(LABELS,labels):
            assert enc([a+u for a in prompts0])==[a+lab for a in ids]
        toks.extend(ids)
    lengths=list(map(len,toks))
    assert max(lengths)<4096
    rules=dict(model='olmo7',input=sha(qpath(m,s,'input')),fp=fp(toks),lengths=lengths,labels=labels,
               tokens=sum(lengths),n=len(x),longest=max(lengths))
    print('checked',m,s,len(x),sum(lengths),max(lengths),record(qpath(m,s,'tokens'),rules),flush=True)
if __name__=='__main__':check(sys.argv[1],int(sys.argv[2]))
