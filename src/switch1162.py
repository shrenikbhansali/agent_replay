"""Compare executed listing purchases in 1162, including the exact copy-only buyer."""
import sqlite3,json,sys
from pathlib import Path
import evidence1162 as a, checkout1159 as ck, purchase1159 as p
from trace499 import sha,put,hx

def main():
    a.configure()
    ck.OUT=a.OUT
    vote=[a.advice(x['goal'],x['items'])for x in p.records('probe')]
    buyer=a.OUT/'7903330'
    ref=p.read(buyer/'checked.json')
    assert ref['code']==sha(Path(__file__).with_name('copy1162.py')) and ref['procedure']==sha(Path(ck.__file__))
    assert ref['rule']==sha(Path(a.__file__)) and ref['votes']==hx(vote)
    assert ref['orders']==sha(buyer/'orders.jsonl') and ref['probe']==sha(p.path('probe')/'checked.json')
    copied={}
    for line in (buyer/'orders.jsonl').read_text().splitlines():
        (i,assisted,j),trace=json.loads(line)
        assert (i,assisted) not in copied and vote[i]==j and trace[-1][3] and trace[-1][0]=='click[buy now]'
        assert trace[-1][2]==ref['rewards'][i]
        copied[i,assisted]=trace[-1][2]
    assert len(copied)==768 and sum(v==1 for v in ref['rewards'])==ref['wins']
    def diff(l,r):
        return dict(changes=sum(j!=k for (j,_),(k,_)in zip(l,r,strict=True)),
           gains=sum(x<1 and y==1 for (_,x),(_,y)in zip(l,r,strict=True)),
           losses=sum(x==1 and y<1 for (_,x),(_,y)in zip(l,r,strict=True)),
           reward_up=sum(x<y for (_,x),(_,y)in zip(l,r,strict=True)),
           reward_down=sum(x>y for (_,x),(_,y)in zip(l,r,strict=True)))
    out=dict(code=sha(Path(__file__)),copy=sha(buyer/'checked.json'),models={})
    for m,job in [('o37',7903188),('gr8',7903313),('phi14',7903320)]:
        label=m+'_'+str(job)+'.json'
        src=a.OUT/('report_'+label)
        paired=a.OUT/('paired_report_'+label)
        report=p.read(src)
        assert sha(src)==p.read(paired)['source']
        assert p.read(a.OUT/('votes_'+label))['votes']==ref['votes']
        model,designs,files,picks=ck.selections(list(report['source']))
        assert model[0]==m and files==report['source']
        orders={}
        for shard,digest in report['shards'].items():
            directory=a.OUT/'purchases'/shard
            assert sha(directory/'complete.json')==digest
            assert p.read(directory/'complete.json')['orders']==sha(directory/'orders.jsonl')
            for line in (directory/'orders.jsonl').read_text().splitlines():
                (i,assisted,j),trace=json.loads(line)
                assert (i,assisted,j) not in orders
                orders[i,assisted,j]=trace[-1][2]
                if j==vote[i]:assert trace[-1][2]==copied[i,assisted]
        def choose(arm,view):
            k=p.VIEWS.index(view)
            rows=[(int(j),orders[i,k>0,int(j)]) for i,j in enumerate(picks[arm][:,k])]
            assert sum(t==1 for j,t in rows)==report['estimates'][arm+'_'+view]['wins']
            return rows
        contrasts={}
        for arm in ('inspect','advice'):
            no=choose(arm,'inspect');yes=choose(arm,'advice')
            contrasts[arm+'_restore']=diff(no,yes)
            contrasts[arm+'_over_copy']=diff(list(zip(vote,ref['rewards'],strict=True)),yes)
        for v in p.VIEWS:
            contrasts['advised_minus_inspected_on_'+v]=diff(choose('inspect',v),choose('advice',v))
        out['models'][m]=dict(contrasts=contrasts,source=sha(paired))
        for k,x in contrasts.items():
            print(m,k,*x.values())
    if len(sys.argv)>1:
        assert sys.argv[1].isalnum()
        put(a.OUT/('switches_'+sys.argv[1]+'.json'),out)
if __name__=='__main__':main()
