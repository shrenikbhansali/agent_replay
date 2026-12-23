"""One-process extension for Phi-4 and Mistral Small. No changes to prior run paths."""
from pathlib import Path
import sys,os,importlib
import cxlearn938 as l
from cxlearn938 import ROOT,c
EXTRA=("ms24","phi14")
DOC=ROOT/"notes/956_models.md"
WORKERS={"943":"parent943","944":"replay944","945":"revise945","951":"binding951",
         "953":"migrate953","955":"judge955","940":"transfer940","938":"parent938",
         "939":"replay939","947":"surprise947","948":"select948"}
def register():
    import lmcore
    if set(EXTRA)<=set(l.MODELS):return
    basefiles=c.basefiles
    init=l.init
    generate=l.generate
    def files(m):
        extra=[Path(__file__),DOC,ROOT/"src/cx_more_models.py"] if m in EXTRA else []
        return [*basefiles(m),*extra]
    def build(m,seed,d,rank=8):
        if m not in EXTRA:return init(m,seed,d,rank)
        default=lmcore.ADAPTERS["full"]
        try:
            if m=="phi14":lmcore.ADAPTERS["full"]=["qkv_proj","o_proj","gate_up_proj","down_proj"]
            out=init(m,seed,d,rank)
            assert all(any(k in name for name,p in out.net.named_parameters() if p.requires_grad) for k in lmcore.ADAPTERS["full"])
            out.budget=2304 if m=="ms24" else 4096
        finally:lmcore.ADAPTERS["full"]=default
        return out
    def gen(engine,seqs,cap=96):
        if engine.name not in EXTRA:return generate(engine,seqs,cap)
        return c.greedy(engine,seqs,bs=32,cap=cap,budget=18000 if engine.name=="ms24" else 24000)
    c.basefiles=files
    l.MODELS+=EXTRA
    l.init=build
    l.generate=gen

def pre(m):
    assert m in EXTRA
    register()
    import parent943,revise945,migrate953,judge955
    tk=c.get_tokenizer(m)
    assert tk.eos_token_id is not None
    print(m,"eos",tk.eos_token,"pad",tk.pad_token,flush=True)
    for req in ["New API", "Method {\"key\": \"value\"}"]:
        chat=l.chat(tk,req)
        print("prompt",repr(chat[-170:]),flush=True)
    l.tokenize(tk,[[("x","Test. Write one function call.",'average {"numbers":[1,2]}',1.)]])
    parent943.pre("94301",m)
    revise945.pre(m)
    judge955.pre(m)
    migrate953.pre(m)
    print("all passed",m,flush=True)
def main(mode,*args):
    if mode=="pre":return pre(*args)
    if mode=="verify":job,study,m,*rest=args
    else:study,m,*rest=args
    assert study in WORKERS and m in EXTRA and mode in ("run","verify")
    register()
    worker=importlib.import_module(WORKERS[study])
    if mode=="verify":worker.verify(job,m,*rest)
    else:worker.run(m,*rest)
if __name__=="__main__":main(*sys.argv[1:])
