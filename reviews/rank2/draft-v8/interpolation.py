"""Answer the question about interpolation with the archived 16-panel census only."""
from fractions import Fraction as Q
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from rank2.check_gaps import records, curve
from rank2.reader import interpolate

counts = Counter()
worst = {}
for tag, stats, panel in records():
    t = panel['t']
    names = panel['models']
    u = [curve(panel,j) for j in range(len(names))]
    band = Q(str(panel['bands']['fband'][0]))
    powers = [2**i for i in range(1,t.bit_length())]
    assert powers[-1]==t and all(row[1]==u[0][1] for row in u)
    table = dict(f1=str(u[0][1]), indices=powers,t=t,
                 display=[[round(10000*row[k]) for k in powers] for row in u])
    boxes = [rec['shapes']['box'] for rec in stats['records']['powers']['rows']]
    for method in ['linear','log']:
        values = interpolate(table,method=='log')
        for k in sorted(set(range(2,t+1))-set(powers)):
            choices = [row[k-2] for row in values]
            # Reproduce the exact alphabetical protocol and check all ties as well.
            ties = [j for j,score in enumerate(choices) if score==max(choices)]
            j = min(ties, key=lambda h:names[h])
            best = max(range(len(names)), key=lambda h:u[h][k])
            loss = u[best][k]-u[j][k]
            maxloss = u[best][k]-min(u[h][k] for h in ties)
            lower = boxes[best]['lo'][k-2]-max(boxes[h]['hi'][k-2] for h in range(len(names)) if h!=best)
            assert abs(lower)>1e-10
            counts[method,'omitted'] += 1
            counts[method,'loss'] += loss>0
            counts[method,'loss_above_band'] += loss>band
            counts[method,'any_tie_above_band'] += maxloss>band
            counts[method,'corrected'] += loss>0 and lower>0
            if loss:
                print(tag,method,k,names[j],'vs',names[best],'loss, band (pp)',float(loss*100),float(band*100),'certified',lower>0)
            worst[method] = max(worst.get(method,(-1,)),(float(loss*100),tag,k,float(band*100)))
print(counts)
print(worst)
assert all(counts[method,'omitted']==515 and counts[method,'loss']==0 for method in ('linear','log'))
