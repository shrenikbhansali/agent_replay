"""Fixed exposures for a prefix editing experiment with no public note list at inference."""
from cl_notes import *
from prefix_receipts import identify
DIR=OUT/'note_edits'
READY=DIR/'checks.json'
ALT=(0,1,9,17)
MODES=('own','half','unit','other')
MEASURES=('bad','miss5','reject5','rank','nll')
CONTRACT=ROOT/'notes/221_corrections_pre.md'
def trialname(m,s):return f'editor_{m}_{s}'
def outputs(m,s):
    f,=ROOT.glob(f'runs/{trialname(m,s)}_*/complete.json')
    return f.parent
def situations(s):
    """Rows ordered by true orientation, prompt, alias. Four prompt interventions per row."""
    prompts=fetch(s,'test')
    truth=fetch(s,'truth')
    a,b=truth['maps']
    assert all(i!=j for i,j in zip(a,b))and sorted(a)==sorted(b)==list(range(B))
    lines=truth['rows']['A']
    assert len(set(lines))==B
    assert all(q[0]=='A'and q[1]==j//B and q[2]==j%B for j,q in enumerate(test_index()[:B*4]))
    data=[]
    for h,j,i in product((0,1),range(4),range(B)):
        q=[prompts[j*B+(i+v)%B]for v in ALT]
        k=truth['maps'][h][i]
        data.append((h,j,i,k,q,lines[k]))
    return data
def presentation(rows):
    return [(p,y)for *_,qs,y in rows for p in qs]
def token_plan(s,tok):
    def encode(v):return tok(v,add_special_tokens=False,return_attention_mask=False).input_ids
    raw=situations(s)
    pairs=presentation(raw)
    x,y=zip(*pairs)
    a=encode(list(x));b=encode([' '+v for v in y])
    full=encode([p+' '+v for p,v in pairs])
    assert all(u+v==w and tok.eos_token_id not in w for u,v,w in zip(a,b,full))
    assert tok.batch_decode(b,skip_special_tokens=False,clean_up_tokenization_spaces=False)==[' '+v for v in y]
    mapping={k:v+[tok.eos_token_id]for (*_,k,qs,r),v in zip(raw,b[::4])}
    notes=[mapping[k]for k in range(B)]
    for j,(_,_,i,k,q,v) in enumerate(raw):
        assert len(set(q))==4
        assert all(b[l]+[tok.eos_token_id]==mapping[k]for l in range(4*j,4*j+4))
    assert 1<min(map(len,notes)) and max(map(len,notes))<=48
    idx=[[h,j,i,k]for h,j,i,k,*_ in raw]
    return dict(seed=s,eos=tok.eos_token_id,n=len(raw),inputs=fp([a,b]),rows=fp(pairs),
                order=idx,notes=notes,identify=identify(notes),prompts=sha(path(s,'test')),
                truth=sha(path(s,'truth')),proof=sha(PROOF),contract=sha(CONTRACT))

