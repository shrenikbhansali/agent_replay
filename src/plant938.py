"""CPU-only tokenizer and grading canaries for 938."""
import sqlite3
import parent938 as a
from cxlearn938 import c
import sys
for m in sys.argv[1:]:
    print("test",m,flush=True)
    b=a.benchmark("93801");tk=c.get_tokenizer(m)
    t=a.l
    print(t.chat(tk,"Hi.")[:440],tk.eos_token_id,flush=True)
    for j in range(4):
        z=t.tokenize(tk,a.stage(b,"93801",j))
        print(j,t.summarize(z),flush=True)
    gens=[]
    for x in b["dev_eval"]:
        y=c.encode(tk,x["call"])+[tk.eos_token_id]
        gens.append(y)
    g=t.grade(tk,gens,b["dev_eval"],"D",cap=256)
    assert g["strict"].min()==g["joint"].min()==g["keyset"].min()==1
    assert all(c.assessed(dict(text=x["call"]+"\nextra",stopped=True,special=False),x)[0]["strict"]==0 for x in b["dev_eval"])
    print("passed",m,flush=True)

