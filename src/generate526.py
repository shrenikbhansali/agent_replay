"""Greedy free-text responses for native agent interactions, preserving tokens and prompt digests."""
import sqlite3
from home519 import actor,ROOT,Path,KEYS,sha,hx,put,os,sys,NS,json,time
def basefiles():
    return [Path(__file__),KEYS,*[ROOT/'src'/f'{f}.py'for f in ('home519','grid507','alphabet517','lmcore')]]
def chat(tr,msg):
    return tr.apply_chat_template([dict(role='user',content=msg)],tokenize=False,add_generation_prompt=True)
def prepare(tr,q):
    return tr.encode(chat(tr,q),add_special_tokens=False)
def groups(seqs,cap,budget):
    pack=[]
    for k in sorted(seqs,key=lambda x:len(seqs[x])):
        n=len(seqs[k])
        assert n and n+cap<=3950
        if pack and (len(pack)+1)*(n+cap)>budget:yield pack;pack=[]
        pack.append(k)
    if pack:yield pack
def greedy(r,texts,cap=24,budget=24576):
    import torch
    tr=r.tok;pad=tr.pad_token_id;eos=tr.eos_token_id
    r.net.eval();net=r.net.get_base_model()
    encoded={k:prepare(tr,q)for k,q in texts.items()};out={}
    with torch.inference_mode():
        for pack in groups(encoded,cap,budget):
            width=len(encoded[pack[-1]])
            assert width+cap<=net.config.max_position_embeddings
            x=[[pad]*(width-len(encoded[k]))+encoded[k]for k in pack]
            att=[[0]*(width-len(encoded[k]))+[1]*len(encoded[k])for k in pack]
            y=net.generate(input_ids=torch.tensor(x,device='cuda'),attention_mask=torch.tensor(att,device='cuda'),
               use_cache=True,do_sample=False,num_beams=1,max_new_tokens=cap,eos_token_id=eos,pad_token_id=pad,return_dict_in_generate=False)
            for k,g in zip(pack,y[:,width:].cpu().tolist()):
                seq=g[:g.index(eos)+1]if eos in g else g
                assert 0<len(seq)<=cap and (seq[-1]==eos or len(seq)==cap)
                out[k]=dict(seq=seq,tokens=len(encoded[k]),padded=width,decwidth=len(g),digest=hx(encoded[k]))
    assert set(out)==set(texts)
    return out
def decoded(tr,x):return tr.decode(x['seq'],skip_special_tokens=True,clean_up_tokenization_spaces=False)
def check(tr,msg,x,limit=24):
    p=prepare(tr,msg);seq=x['seq']
    assert len(p)==x['tokens']<=x['padded'] and hx(p)==x['digest']
    assert 0<len(seq)<=x['decwidth']<=limit and all(type(i)==int and 0<=i<len(tr)for i in seq)
    assert tr.eos_token_id not in seq[:-1]and (len(seq)==limit or seq[-1]==tr.eos_token_id)
    return decoded(tr,x)

