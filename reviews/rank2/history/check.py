"""Audit the ten manuscripts, original blind scores and two later comparisons."""
from hashlib import sha256
from pathlib import Path
from math import comb
import re, json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def load(path):
    return json.loads(path.read_bytes())

def check(folder, provider, call, prompt, req, imgs):
    manifest = load(folder / f'{provider}-{call}.json')
    assert manifest['state'] == 'received' and not manifest['exit']
    assert manifest['effort']=='high'
    assert manifest['model']=={'codex':'gpt-6.3-astra','claude':'claude-opus-5-5'}[provider]
    assert manifest['review_sha256']==digest(folder/f'{provider}.md')
    assert manifest['role_sha256']==sha256(prompt.read_text().strip().encode()).hexdigest()
    assert manifest['request_sha256']==req
    assert manifest['images_sha256']==imgs

def scores(path):
    text = path.read_text()
    def find(key):
        rx = r'(?im)^[-| #*\t]*'+key+r'[: *|\t]*([1-5](?:\.[05])?)(?=[ /.*|(\n]|$)'
        values = re.findall(rx, text)
        assert len(values)==1,(path,key,values)
        return float(values[0])
    return [find(k) for k in ('soundness','excitement','overall')]

def blind(k,provider):
    old = {'A':'matching','B':'matching','X':'shuffle','C':'extensions/ranking'}
    if k in old:
        suffix = 'revision' if k=='B' else 'initial'
        return ROOT/'reviews/v4'/old[k]/f'{provider}-{suffix}.md'
    return HERE.parent/f'draft-v{"DEFGHI".index(k)+1}'/f'{provider}.md'

def main():
    inputs=load(HERE/'inputs.json')
    sources=inputs['sources']
    assert list(sources)==list('ABXCDEFGHI')
    memo=(HERE/'README.md').read_text()
    for href in re.findall(r'\]\(([^)]+)\)',memo):
        assert (HERE/href.split('#')[0]).exists(), href
    def historical(provider):
        text=(HERE/f'{provider}.md').read_text()
        pairs=re.findall(r'^\| (?:\*\*)?([A-IX])(?:\*\*)?(?: "[^|]+)? \| (?:\*\*)?([1-5]\.[05])',text,re.M)
        assert [p[0] for p in pairs]==list(sources),pairs
        return {k:float(v) for k,v in pairs}
    providers=['codex','claude']
    retrospective=[historical(p) for p in providers]
    print('Blind scores in order of soundness, excitement and overall')
    for k,rec in sources.items():
        assert digest(ROOT/rec['path'])==rec['pdf']
        ratings=[scores(blind(k,p)) for p in providers]
        print(k,rec['pages'],*ratings)
        row,=[line for line in memo.splitlines() if line.startswith('| ['+k+' · ')]
        values=[float(re.match(r'^[\[*]*([1-5](?:\.[05])?)',col.strip())[1]) for col in row.split('|')[2:6]]
        assert values==[r[2] for r in ratings]+[hist[k] for hist in retrospective],(k,values)
        paths=[(HERE/ref).resolve() for ref in re.findall(r'\]\(([^)]+)\)',row)]
        assert paths==[ROOT/rec['path']]+[blind(k,p) for p in providers]
    last=HERE.parent/'draft-v6'
    assert sources['I']['pdf'] in (last/'VERSION.md').read_text()
    assert (last/'ROLE.md').read_bytes()==(HERE.parent/'draft-v5/ROLE.md').read_bytes()
    assert len(list(last.glob('p-*.jpg')))==8
    for p,packet in inputs['packets'].items():
        check(last,p,1,last/'ROLE.md',digest(last/'REQUEST.md'),
              [digest(img) for img in sorted(last.glob('p-*.jpg'))])
        assert packet['pages']==sum(x['pages'] for x in sources.values())==217
        assert list(sources)[::1 if p=='codex' else -1]==packet['order']
        check(HERE,p,1,HERE/'ROLE.md',packet['request'],
              [sources[k]['image'] for k in packet['order']])
    for task,expected in [('gaokao2023en',(5,6)),('minerva_math',(5,6)),
                          ('olympiadbench',(6,6)),('math_extra',(13,15))]:
        curve=load(ROOT/'rank2/evidence/transfer'/f'{task}_transfer.json')['curve']
        assert (curve['counts']['twice'],comb(len(curve['models']),2))==expected
    print('Verified sources, all 40 ratings, links, chronology, blind score inputs, comparative packets, attributed outputs and 29/33.')

if __name__=='__main__':
    main()
