"""Rebuild the two editorial packets, including every manuscript page."""
from hashlib import sha256
import json, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCES = {
    'A': 'paper/every-ranking/matching.pdf',
    'B': 'paper/matching/matching.pdf',
    'X': 'paper/shuffle/shuffle.pdf',
    'C': 'reviews/v4/extensions/ranking/anonymous.pdf',
    'D': 'paper/ranking-decision/paper.pdf',
    'E': 'paper/ranking-reports/paper.pdf',
    'F': 'paper/ranking-systems/paper.pdf',
    'G': 'paper/ranking-certification/paper.pdf',
    'H': 'paper/ranking-certification-final/paper.pdf',
    'I': 'paper/ranking-submission/paper.pdf',
}
DIGEST = lambda b: sha256(b).hexdigest()

def build(dest):
    os.umask(0o077)
    dest.mkdir(parents=True)
    texts, sources = {}, {}
    for key, path in SOURCES.items():
        pdf = ROOT/path
        contents = subprocess.check_output(['pdftotext','-raw','-enc','UTF-8',str(pdf),'-'])
        pages = contents.decode('utf-8').split('\f')
        assert not pages.pop().strip() and all(s.strip() for s in pages)
        assert 'Anonymous' in pages[0][:280]
        texts[key] = '\n'.join(f'[{key} PDF page {i}]\n{p.strip()}' for i,p in enumerate(pages,1))
        subprocess.run(['pdftoppm','-jpeg','-jpegopt','quality=85','-singlefile','-scale-to',
                        '1320','-f','1','-l','1',str(pdf),str(dest/key)],check=True)
        sources[key] = dict(path=path,pages=len(pages),pdf=DIGEST(pdf.read_bytes()),
            raw_text=DIGEST(contents),title=pages[0].splitlines()[0],image=DIGEST((dest/(key+'.jpg')).read_bytes()))
    assert [v['pages'] for v in sources.values()]==[21,42,20,23,14,17,15,21,22,22]
    for j,key in enumerate('DEFGHI',1):
        assert sources[key]['pdf'] in (HERE.parent/f'draft-v{j}'/'VERSION.md').read_text()
    result = dict(sources=sources, packets={})
    for model, order in [('codex',list(SOURCES)),('claude',list(reversed(SOURCES)))]:
        d = dest/('history-'+model)
        d.mkdir()
        (d/'ROLE.md').write_bytes((HERE/'ROLE.md').read_bytes())
        question = (HERE/'QUESTION.md').read_text()
        request = question + '\nThe ten first-page images, and then the complete manuscripts, are in order ' + ', '.join(order) + '.\n'
        for i,key in enumerate(order,1):
            os.link(dest/(key+'.jpg'),d/f'p-{i:02d}.jpg')
            request += f'\n\n### Manuscript {key}\n\n'+texts[key]+f'\n### End manuscript {key}\n'
        request += '\nAll ten manuscripts are complete. Here is the editorial task again.\n\n'+question
        for token in ['sbhansali','shrenik','/storage/ice1','research-acl-ranking','agent_replay']:
            assert token.lower() not in request.lower(), token
        (d/'REQUEST.md').write_text(request)
        result['packets'][model]=dict(order=order,request=DIGEST(request.encode()),bytes=len(request.encode()),
            pages=sum(s['pages'] for s in sources.values()))
    (dest/'inputs.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['packets'])

if __name__=='__main__':build(Path(sys.argv[1]))
