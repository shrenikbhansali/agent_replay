"""Optional offline Qwen3-8B learner on a host providing the research checkpoint and study assets.

No downloads, no external model service. Exercise only the ALFWorld fit and deployment protocols.
"""
import sqlite3,sys,json,re,os
from pathlib import Path
import student1154 as s
import guard1157 as g
from trace499 import ROOT,sha
def configure(schedule):
    import cxlearn938 as l
    record=ROOT/'env/qwen3.json'
    meta=json.loads(record.read_text())
    assert meta['repo']=='Qwen/Qwen3-8B'and re.fullmatch('[0-9a-f]{40}',meta['revision'])
    base=ROOT/'models/qwen3'
    assert meta['files']and all((base/f).is_file()and (base/f).stat().st_size==v['bytes']for f,v in meta['files'].items())
    assert all(sha(base/f)==v['sha256']for f,v in meta['files'].items())
    if schedule=='mixed':
        import mix1160
        mix1160.configure()
    oldpins=s.pins;oldinit=l.init
    def pins(m,arm):
        return dict(oldpins(m,arm),qwen_panel=sha(Path(__file__)),thinking=False)
    def chat(tk,p):
        return tk.apply_chat_template(l.messages(p),tokenize=False,add_generation_prompt=True,enable_thinking=False)
    def init(m,*args,**kwargs):
        assert m=='qwen3'
        r=oldinit(m,*args,**kwargs)
        assert r.tok.eos_token_id==r.tok.convert_tokens_to_ids('<|im_end|>')
        r.budget=3072
        return r
    s.pins=pins;l.chat=chat;l.init=init
if __name__=='__main__':
    schedule,op=sys.argv[1:3]
    assert schedule in ('fit','mixed','exchange')and op in ('run','check')
    check=op=='check';args=sys.argv[4:] if check else sys.argv[3:]
    assert args[0]=='qwen3'
    configure(schedule)
    (g.run if schedule=='exchange'else s.run)(args,sys.argv[3]if check else os.environ['SLURM_JOB_ID'],check)
