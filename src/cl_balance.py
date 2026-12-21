"""Six identical active prompts, two groupings of the same admissible choices."""
import cl_contract as source
from cl_contract import *
from cl_alias import assignment
TYPES=('balanced','crossed','centered','marginal')
PROOF=PLAN/'balance_manifest.csv'
BATCH=34
def name(m,s,h,k):return f'balance_{m}_{s}_{h}_{k}'
def locate(m,s,h,k):
    x,=ROOT.glob(f'runs/{name(m,s,h,k)}_*/complete.json')
    return x.parent
def spec(s,k):
    assert k in TYPES
    row,=[z for z in csv.DictReader(open(PROOF))if int(z['seed'])==s]
    assert row['logB']==sha(logpath(s))and row['logA']==sha(logA(s))
    return row
@lru_cache(None)
def training(s):
    log=load(logpath(s))
    req={request(t,[],'live'):t for t in log}
    selected={j:req[x]for x,y,j,r,t in plain.rows(s,'nondefault')[:1024]if t=='blank'}
    assert sorted(selected)==list(range(256))
    support,_=source.exercises(s,'anchor')
    assert fp(support)==source.spec(s,'anchor')['train']
    rng=roll('balanced practice',fp(log));rows=[];matrices=[];counter=0
    for episode in range(2):
        for j in rng.sample(range(256),256):
            t=selected[j];g=t['g'];y=t['y']
            keys=rng.sample(names(g),4)
            values=np.array(rng.sample(list(permutations(range(3))),4),dtype=np.int64).T
            mat=np.concatenate([values,(values+1)%3])
            matrices.append(mat)
            for row in mat.tolist():
                rows.append((request(t,list(zip(keys,row)),'live'),-1,j,'live','group'))
            for sheet,mode,tag in [([], 'live','blank'),(assignment(g^1,rng),'live','other'),(assignment(g,rng),'review','review')]:
                rows.append((request(t,sheet,mode),y,j,mode,tag))
            if len(matrices)%2==0:
                rows.extend(support[32*counter+16:32*counter+32])
                counter+=1
    return rows,np.stack(matrices).reshape(256,2,6,4)
def exercises(s,k):
    assert k in TYPES
    return training(s)
