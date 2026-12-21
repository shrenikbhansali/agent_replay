"""Hold the stream of new bookings fixed while changing who made them."""
import cl_travel as original
from cl_travel import *
VARIANTS=('batch','rename','pass','rapid')
PROOF=POOLDIR/'clients_hashes.csv'
def shift_at(k,j):
    if k=='alone':return 0
    if k=='rename':return 3
    epoch=j//(N//REPETITIONS)
    assert k in ('rapid','pass')
    return (epoch+(j if k=='rapid'else 0))%4
def shifted(s,u,offset):
    bank=register(s)['new']
    return bank[(bank.index(u)+offset)%len(bank)]
def training(s,h,k):
    if k not in VARIANTS:return original.training(s,h,k)
    old=original.episodes(s,h,'enroll')
    assert len(old)==N*TOTAL
    result=[]
    for j in range(N):
        block=old[j*TOTAL:j*TOTAL+TOTAL]
        clients=[t[2]for t in block]
        if k=='batch':seeded('exchange',s,j).shuffle(clients)
        else:clients=[shifted(s,u,shift_at(k,j)) for u in clients]
        for (x,y,u,d,t),v in zip(block,clients):
            assert x.count('\nTraveler: '+u+'\n')==1
            result.append((x.replace('\nTraveler: '+u+'\n','\nTraveler: '+v+'\n'),y,v,d,t))
    return result
def runlabel(m,s,h,k):
    if k not in VARIANTS:return original.runlabel(m,s,h,k)
    return f'newclients_{m}_{s}_{h}_{k}'
def locate(m,s,h,k):
    f,=ROOT.glob(f'runs/{runlabel(m,s,h,k)}_*/complete.json')
    return f.parent
def proof(s,h,k):
    if k not in VARIANTS:return original.proof(s,h,k)
    a,=[t for t in csv.DictReader(open(PROOF))if int(t['seed'])==s and t['arm']==k]
    return a
