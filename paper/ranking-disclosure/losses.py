"""Check the loss when a reader retains the printed F2 winner."""
from pathlib import Path
from statistics import median
from fractions import Fraction as Q
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from rank2.check_gaps import curve,records

def run():
    counts={}
    all_rows=[]
    for tag,_,panel in records():
        u=[curve(panel,i) for i in range(panel['j'])]
        printed=[round(10000*r[2]) for r in u]
        assert printed.count(max(printed))==1
        j=printed.index(max(printed))
        assert u[j][2]==max(row[2] for row in u)
        rows=[]
        for k in range(2,panel['t']+1):
            if not k&(k-1): continue
            loss=100*(max(row[k] for row in u)-u[j][k])
            assert Q(0)<=loss<=Q(100)
            all_rows.append(loss)
            if loss: rows.append(loss)
        if rows:
            counts[tag]=len(rows)
            print(tag,len(rows),'misses. Min, median, max in pp',
                  *(f'{float(x):.4f}' for x in (min(rows),median(rows),max(rows))),
                  '>1 pp',sum(x>1 for x in rows))
    assert len(all_rows)==515 and counts=={'gaokao2023en':53,'ppe_ifeval':26}
    print('Omission-weighted mean loss across 515 in pp',f'{float(sum(all_rows)/len(all_rows)):.4f}')

if __name__=='__main__':run()
