"""Find the original printed order of a set by config hash.
Use only original code to verify, with that interpreter hash seed.
"""
import sys,os,subprocess
import itertools

def printed_seeds():
    out={}
    for i in range(128):
        v=subprocess.check_output([sys.executable,"-B","-c","print({'economy','business','first'})"],
                        env=dict(os.environ,PYTHONHASHSEED=str(i)),text=True).strip()
        out.setdefault(v,str(i))
        if len(out)==6:return out
    raise ValueError(out)

def main(m,seed,arm,job):
    import live950 as t
    modes=printed_seeds()
    print("printed_order",modes,flush=True)
    tasks,weights,sig=t.context(m,seed,arm)
    folder=t.c.folder(950,m,seed,arm,job)
    sealed=t.read(folder/"sealed.json")
    assert sig==sealed["sig"] and sealed["hashes"]==t.c.pins([folder/"environment.json",folder/"rollouts.json"])
    records=t.read(folder/"rollouts.json")
    tk=t.br.replay.CachedSize(t.c.get_tokenizer(m))
    # Probe only prompt hashes using a temporary diagnostic replacement.
    # The actual verification below is from a fresh interpreter.
    original=t.env.World.act
    prefix="Invalid travel class. Must be one of "
    for order,n in modes.items():
        found=[]
        def decode(self,call):
            ok,result=original(self,call)
            if isinstance(result,dict) and str(result.get("error","")).startswith(prefix):
                result["error"]=prefix+order
                found.append(1)
            return ok,result
        t.env.World.act=decode
        def gen(ids,keys,i):
            row=records["feedback"]["rounds"][i]
            if t.hx([keys,ids])!=row["config"]:
                print(n,i,"different",len(found),flush=True)
                raise StopIteration
            return row["generations"]
        try:got,_=t.play(tk,tasks,"feedback",gen)
        except StopIteration:continue
        if got==records["feedback"]:
            print(n,"all hashes match",len(found),"now verify unmodified worker",flush=True)
            env=dict(os.environ,PYTHONHASHSEED=n)
            os.execve(sys.executable,[sys.executable,"-B",str(t.ROOT/"src/live950.py"),"verify",job,m,seed,arm],env)
    raise RuntimeError("no matching set representation")

if __name__=="__main__":main(*sys.argv[1:])
