"""Replay the recorded strict Qwen baseline that hit a missing zero-count key at final accounting."""
import sqlite3,os,sys,collections
from pathlib import Path
from bxproof import ROOT,sha,tasks,load,freeze
import buyer1171 as b
import echo1183 as e
FROZEN={'cue.jsonl.gz':'c94527ef9dac6389e8fff48858f31509edaa0704c2c368c8d34cdc07a19a5ded',
        'environment.json':'1701b3417a760590fdfc3381fa1da67aec417f0f25691eef77d9683e11971483',
        'none.jsonl.gz':'1f68ac8978991007de6352ca923e4b87a8882ce282dba8438b542a4084eda2f4'}
def run():
    import qwen_panel
    qwen_panel.configure('fit')
    t,=list(tasks(['bx040'],'buyer1171'))
    assert t['args']==['qwen3','base','117101','probe','384']and t['job']=='7926608'
    node=b.OUT/t['job']
    assert not (node/'complete.json').exists()
    assert all(sha(node/k)==v for k,v in FROZEN.items())
    settings=load(node/'environment.json')
    assert settings['model']=='qwen3'and settings['seed']==117101 and 'H100'in settings['device']
    assert settings['base']==load(ROOT/'env/qwen3.json')
    tk=b.l.c.get_tokenizer('qwen3')
    goals=b.sh.split('probe');assert len(goals)==384
    score={};echo={}
    with b.w.shop()as env:
        for view in ('none','cue'):
            d=score[view]=b.evaluate(node,env,goals,view,None,tk)
            assert d['checkout']==d['success']==d['reward']==0
            assert d['invalid']==d['actions']==384*15
            test=b.readrows(node/(view+'.jsonl.gz'))
            changes=initial=0
            for z in test:
                for j,x in enumerate(z['steps']):
                    cmd,ok=e.parse(tk,x['ids'],dict(clickables=[]))
                    changes+=int(ok);initial+=int(ok and not j)
            echo[view]=dict(accepted_initial=initial,accepted_all=changes)
    counts=collections.Counter(env.summary)
    assert (counts['n'],counts['actions'],counts['settled'])==(768,11520,0)
    assert all(sha(node/k)==v for k,v in FROZEN.items())
    report=dict(task=t,original='failed after generation at missing zero settled counter',scores=score,
        correction=echo,totals=dict(counts,settled=counts['settled']),sources=e.pins('qwen3'),
        verifier=os.environ['SLURM_JOB_ID'],digests=FROZEN,code=sha(Path(__file__)))
    freeze(e.OUT/'strict_qwen_replay.json',report)
if __name__=='__main__':run()
