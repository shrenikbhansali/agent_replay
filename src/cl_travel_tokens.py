"""Check all observed suffix boundaries on CPU, before free generation."""
from cl_travel import *
from transformers import AutoTokenizer
def verify(model):
    t=AutoTokenizer.from_pretrained(str(ROOT/'models'/model),trust_remote_code=False,local_files_only=True)
    def encode(text):
        return t(text,add_special_tokens=False,return_attention_mask=False).input_ids
    names=set();checks=set();sources={}
    for s in SEEDS:
        for x in tests(s):
            for y in x['options']:checks.add((x['request'],y[0]))
        for k in ('learn','enroll','agreement','restricted','alternating'):
            for _,_,_,q,b in cases(s,k):
                for y in b:checks.add((q,y[0]))
    pre=sorted(set(t for t,_ in checks));suffix=sorted(set(u for _,u in checks))
    pmap=dict(zip(pre,encode(pre)));zmap=dict(zip(suffix,encode([' '+v for v in suffix])))
    assert all(t.eos_token_id not in a for a in list(pmap.values())+list(zmap.values()))
    assert all(u==v.strip()for u,v in zip(suffix,t.batch_decode(list(zmap.values()),clean_up_tokenization_spaces=False)))
    records=sorted(checks)
    for i in range(0,len(checks),8192):
        block=records[i:i+8192]
        raw=encode([a+' '+b for a,b in block])
        assert all(ids==pmap[a]+zmap[b]for ids,(a,b)in zip(raw,block))
    m1=max(map(len,pmap.values()));m2=max(map(len,zmap.values()))
    assert m1+41<=2048 and m2<40
    print(model,len(checks),len(pre),len(suffix),m1,m2,fp(zmap),flush=True)
if __name__=='__main__':
    for m in ('olmo1','olmo7','smol17'):verify(m)
