"""Supply the original 1128 answer digest required by its tokenizer during the bridge experiment."""
from pathlib import Path
import arrays1137 as a
HERE=Path(__file__).resolve()
prior=a.context

def context(n,m,s,arm):
    task,ref,tables,sig=prior(n,m,s,arm)
    if n==1137:
        base=a.read(a.u.LOCK)["plan"]
        assert sig["plan"]["source"]==a.hx(base) and sig["plan"]["groups"]==base["groups"]
        sig["plan"]=dict(sig["plan"],labels=base["labels"])
        sig["files"].update(a.c.pins([HERE]))
    return task,ref,tables,sig

def enable():
    a.context=context

if __name__=="__main__":
    enable()
    a.cli(1137)
