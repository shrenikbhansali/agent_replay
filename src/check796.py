"""Test both spellings and every view against simulator resets, with a synthetic chooser."""
import sqlite3,os,sys,itertools
import play796 as game
from play796 import gen,hx,env,src,t,grid,panel
from unittest.mock import patch
def run():
    src.test()
    _,doc,_=env.read()
    tr=panel.FixedSize(t.tokenizer('olmo7'))
    def choose(dummy,texts,cap,budget):
        out={}
        for k,msg in texts.items():
            rows=msg.split('\nAvailable actions:\n')[-1].split('\nMission: ')[0].splitlines()
            idx=int(hx(msg)[:10],16)%len(rows)
            n,cmd=rows[idx].split('. ',1)
            answer=n if int(hx(k)[:6],16)%2 else cmd
            encoded=gen.prepare(tr,msg)
            seq=tr.encode(answer,add_special_tokens=False)+[tr.eos_token_id]
            assert len(seq)<=cap
            out[k]=dict(seq=seq,tokens=len(encoded),padded=len(encoded),decwidth=len(seq),digest=hx(encoded))
        return out
    keys=[(l,env.SERVE[0])for l in sorted({k for k,j in env.entries(doc['groups'])})]
    assert len(keys)==28
    with grid.world()as(guard,cls):
        q=(keys,'olmo7','I','N','NRPC',doc,guard,cls,None,tr)
        with patch.object(gen,'greedy',choose):path,_=game.play(*q)
        check,rows=game.play(*q,paths=path)
    assert check==path and len(rows)==112
    for row in rows:assert row['legal']==row['cmds']
    tr.check()
    print('matched',len(rows),sum(x['numbers']for x in rows),sum(x['texts']for x in rows))
if __name__=='__main__':run()
