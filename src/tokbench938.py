import sqlite3,time
import cx937 as c
tk=c.get_tokenizer('olmo7')
x=c.encode(tk,'test')+[tk.eos_token_id]
for name,fn in [('size',lambda:len(tk)),('decode',lambda:c.decoded(tk,x)),('unpack',lambda:c.unpack(tk,"",x))]:
    t=time.monotonic()
    for _ in range(60):fn()
    print(name,(time.monotonic()-t)/60,flush=True)

