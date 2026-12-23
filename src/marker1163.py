"""Preserve the slot selection while removing all task information from the displayed message."""
import os,sqlite3,sys
import mix1160 as mix
from mix1160 import s,sha,ROOT,Path
def configure(seed,tag):
    assert tag in ('showblank','hideblank','mixblank')
    arm=tag.removesuffix('blank')
    mask=mix.choose(seed,arm)
    mix.configure()
    def frozen(selection_seed,policy):
        assert selection_seed==seed and policy==arm
        return mask
    mix.choose=frozen
    s.cue=lambda intro,hist:'No suggestion.'
    config,dataset,pins=s.config,s.dataset,s.pins
    def cfg(args):
        assert args[2]==tag and args[3]=='none'
        m,seed,_,support,n=config(args[:2]+[arm]+args[3:])
        return m,seed,tag,support,n
    def data(tk,seed,mode):
        assert mode==tag
        rows,ds=dataset(tk,seed,arm)
        return rows,ds
    def sources(*args):
        return {**pins(*args),'src/marker1163.py':sha(Path(__file__)),'notes/1163_pre.md':sha(ROOT/'notes/1163_pre.md')}
    s.config=cfg;s.dataset=data;s.pins=sources
if __name__=='__main__':
    verify=sys.argv[1]=='check'
    args=sys.argv[3:]if verify else sys.argv[2:]
    configure(int(args[1]),args[2])
    s.run(args,sys.argv[2]if verify else os.environ['SLURM_JOB_ID'],verify)
