"""Audit AgentCL public wording against both the simulator mission and the text wrapper."""
import env502 as g
from env502 import (os,sys,ROOT,Path,OUT,tempfile,baby,source,sha,hx,put,collections,
    random,warnings,json,contextlib,io)
def unpack(f):
    g.install(f)
    [jar]=Path(f).glob('py4j-*.data/data/share/py4j/*.jar')
    dest=Path(f)/'share/py4j';dest.mkdir(parents=True)
    (dest/jar.name).symlink_to(jar.resolve())
def grid():
    game,levels=baby();tables={};ids={};split={}
    with warnings.catch_warnings(),contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        for kind in ('conventional','dependent'):
            rows=source('agentboard_babyai',kind)
            counts=collections.Counter();traces=[]
            for r in rows:
                a=r['additional_info'];t=a['subtask'];k=int(r['id'])
                seed=1234+int(r['occurrence_index'])
                assert seed==1234+k%4 and levels[1+k//4]==t
                env=game(game_name=t,seed=seed,need_render=False)
                assert env.init_obs==a['init_obs']
                wrapper=env.goal==r['goal'];raw=env.env.unwrapped.mission==r['goal']
                counts['both']+=int(raw and wrapper)
                counts['wrapper_only']+=int(wrapper and not raw)
                counts['native_only']+=int(raw and not wrapper)
                counts['neither']+=int(not raw and not wrapper)
                counts['init_exact']+=1
                if not wrapper:
                    counts['mismatch_'+t]+=1
                    counts['rewrite_order']+=int(env.goal==r['goal'].replace('then','and').replace('after you','and'))
                sig=hx([t,seed,r['goal'],a['init_obs']])
                if k in ids:assert ids[k]==sig
                ids[k]=sig
                traces.append(k)
                env.env.close()
            tables[kind]=dict(counts)
            split[kind]=traces
    one,two=split['conventional'],split['dependent']
    summary=dict(files=g.pins(),counts=tables,overlap=len(set(one)&set(two)),union=len(ids),
        previous=len(set(one)&set(two[:28])),subsequent=len(set(one)&set(two[28:])),shared_signatures=hx(ids))
    print(tables,'union',len(ids),summary['previous'],summary['subsequent'])
    return summary
def run(mode):
    with tempfile.TemporaryDirectory()as f:
        unpack(f);random.seed(120)
        if mode=='baby':
            out=grid()
        else:
            assert mode=='science'
            out=g.audit_world()
        out['check']=sha(Path(__file__))
        print(put(OUT/(mode+'.json'),out))
if __name__=='__main__':
    os.umask(0o077);run(sys.argv[1])
