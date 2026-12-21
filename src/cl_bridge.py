"""Insert a model's post lookup as ordinary text, holding the required change constant."""
from cl_edition import *
CUES=('raw','post','late','repeat','gold','foil')
SYSTEMS=(*CUES,'live','resolver')
FORKS=('warm','other','blank','permute','none')
DATES=(1,3)

@lru_cache(None)
def distractors(s):
    rows=timeline(s)[3]
    rng=roll('address hint',s)
    out=[]
    for r in rows[2::5]:
        k=population()[r['fact']]['key']
        board=extract(r['text'])[3]
        assert k in board
        entries=[(a,v)for a,v in board.items()if k!=a]
        assert len(entries)==3
        out.append(rng.choice(entries))
    return out

def prompted(s,t,kind,keys):
    rows=timeline(s)[t]
    decoy=distractors(s)
    out=[]
    for i,r in enumerate(rows):
        q=r['text']
        name,year,mode,board=extract(q)
        assert year==title(t) and population()[r['fact']]['value'][0]==name
        if kind!='raw':
            pos='\nMode: 'if kind=='late'else'\nUpdate sheet:\n'
            if kind=='foil':h=decoy[i//5][0]
            elif kind=='gold':h=population()[r['fact']]['key']
            elif kind=='repeat':h=name
            elif kind in ('post','late'):h=keys[i//10]
            else:raise ValueError(kind)
            cue=('\nInitial holder: 'if kind=='repeat'else'\nPost: ')+h
            assert q.count(pos)==1
            new=q.replace(pos,cue+pos)
            assert new.replace(cue+pos,pos,1)==q
            q=new
        out.append(q)
    return out

def response(s,t,kind,raw,keys):
    if kind in CUES:return raw[kind]
    rows=timeline(s)[t]
    out=[]
    for i,r in enumerate(rows):
        x=r['text']
        board=extract(x)[3]
        if kind=='live':
            yes=bool(board)and extract(x)[2]=='live'
            v=(raw['post']if yes else raw['raw'])[i]
        elif kind=='resolver':
            v=decisions([x],raw['raw'][i-i%5],keys[i//10])[0]
        else:raise ValueError(kind)
        out.append(v)
    return out

def score_case(s,t,answers,keys):
    rows=timeline(s)[t]
    for i in range(0,len(rows),5):
        part=rows[i:i+5];r=part[0];key=population()[r['fact']]['key']
        targets=[z['y']for z in part]
        found=scores(answers[i:i+5],targets)
        false_k,false_y=distractors(s)[i//5]
        assert extract(part[2]['text'])[3][false_k]==false_y
        assert norm(false_y)!=norm(targets[2])
        yield dict(fact=r['fact'],style=r['style'],key_match=int(norm(keys[i//10])==norm(key)),
                   decoy=int(norm(answers[i+2])==norm(false_y)),**found)

def check():
    base=[x['key']for x in population().values()]
    assert len(set(base))==82
    wrong=base[1:]+base[:1]
    for s in SEEDS:
        rows=timeline(s)
        block={}
        for t in DATES:
            p={q:prompted(s,t,q,base)for q in CUES}
            assert p['raw']==queries(s)[str(t)] and p['post']==p['gold']
            withwrong={q:prompted(s,t,q,wrong)for q in CUES}
            assert all((p[q]==withwrong[q])==(q not in ('post','late'))for q in CUES)
            assert all(len(set(v[o]for q,v in p.items()))==5 for o in range(len(rows[t])))
            ans=[r['y'] for r in rows[t]]
            raw={q:ans for q in CUES}
            for kind in SYSTEMS:
                assert response(s,t,kind,raw,base)==ans
                assert all(r['J']and not r['decoy']for r in score_case(s,t,ans,base))
            fake=raw.copy();fake['post']=['injected']*len(ans)
            assert all((a=='injected')==(i%5 in (1,2,3))for i,a in enumerate(response(s,t,'live',fake,base)))
            block[t]=p
        for q in CUES:
            for i,(old,new)in enumerate(zip(block[1][q],block[3][q],strict=True)):
                same=old.replace('\nEdition: '+title(1)+'\n','\nEdition: '+title(3)+'\n')==new
                assert same==(i%5!=1)
                assert (rows[1][i]['y']==rows[3][i]['y'])==(i%5==2)
        print('validated',s,len(rows[1])*len(CUES)*2,'prompts',fp(block),flush=True)
if __name__=='__main__':check()
