"""Locate a failure of 950 replay without certifying the scores."""
import sys,os
import live950 as t
def main(m,seed,arm,job):
    tasks,weights,sig=t.context(m,seed,arm)
    d=t.c.folder(950,m,seed,arm,job)
    z=t.read(d/"sealed.json")
    assert sig==z["sig"]
    records=t.read(d/"rollouts.json")
    tk=t.br.replay.CachedSize(t.c.get_tokenizer(m))
    print("hashseed",os.environ.get("PYTHONHASHSEED"))
    for mode in t.MODES:
        actions=[]
        def gen(ids,keys,i):
            row=records[mode]["rounds"][i]
            if t.hx([keys,ids])!=row['config']:
                print(mode,"first divergence",i,len(keys),len(row["generations"]))
                from collections import Counter
                calls=[]
                for seq in actions[-1] if actions else []:
                    c=t.l.answer(tk,seq,cap=t.CAP)
                    call=t.env.parse(c["text"]) if c["stopped"] and not c["special"] else None
                    if call:
                        calls.append(call[0])
                        if 'ticket' in call[0] or 'stock' in call[0]:print(call[0],list(call[1]),[list(x) for x in call[1].values() if isinstance(x,dict)])
                print(Counter(calls))
                raise StopIteration
            actions.append(row["generations"])
            return row["generations"]
        try:
            got,traces=t.play(tk,tasks,mode,gen)
            print(mode,got==records[mode])
        except StopIteration:pass
if __name__=="__main__":main(*sys.argv[1:])
