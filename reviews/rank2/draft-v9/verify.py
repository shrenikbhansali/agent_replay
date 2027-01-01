"""Check V9 paper and scores against original review inputs. Run from the repository root."""
from pathlib import Path
from subprocess import check_output
from zipfile import ZipFile
import re
import json
import sys

here = Path(__file__).resolve().parent
old = here.parent/'draft-v8'
sys.path.insert(0,str(here.parent/'history'))
from check import check,digest,scores

def raw(paper):
    return check_output(['pdftotext','-raw',str(paper/'paper.pdf'),'-'])

p = Path('paper/ranking-proof')
text = raw(p)
assert text.count(b'\x0c')==25
assert (here/'ROLE.md').read_bytes()==(old/'ROLE.md').read_bytes()
base = (old/'REQUEST.md').read_bytes().replace(raw(Path('paper/ranking-v6-theory')),text)
request = (here/'REQUEST.md').read_bytes()
assert request.startswith(base)
for script in [p/'sharp.py',p/'spacing.py',Path('rank2/ten_exact.py'),Path('rank2/grid_check.py')]:
    assert script.read_bytes().strip() in request[len(base):]
with ZipFile(here.parent/'artifacts/draft-v9.zip') as package:
    for file in p.iterdir():
        if file.is_file() and file.suffix in {'.py','.tex','.bib','.pdf','.sh'}:
            assert package.read(str(file))==file.read_bytes()
version = (here/'VERSION.md').read_text()
assert digest(p/'paper.pdf') in version
images = [digest(img) for img in sorted(here.glob('p-*.jpg'))]
assert len(images)==8 and all(h in version for h in images)
attempts = [json.loads((here/f'claude-{i}.json').read_text()) for i in (1,2,3)]
assert all(attempt['state']=='sent' for attempt in attempts)
assert attempts[0]['images_sha256']==images and attempts[0]['request_sha256']==digest(here/'REQUEST.md')
assert attempts[0]['model']=='claude-opus-5-5' and attempts[0]['effort']=='high'
assert attempts[0]['role_sha256']==json.loads((here/'codex-1.json').read_text())['role_sha256']
for field in ('request_sha256','stdin_sha256','role_sha256','model','effort','images_sha256'):
    assert all(attempt[field]==attempts[0][field] for attempt in attempts)
later=json.loads((here/'claude-4.json').read_text())
for field in ('request_sha256','stdin_sha256','role_sha256','model','effort','images_sha256'):
    assert later[field]==attempts[0][field]
for provider in ('codex','claude'):
    check(here,provider,4 if provider=='claude' else 1,here/'ROLE.md',digest(here/'REQUEST.md'),images)
    print(provider,'soundness, excitement, overall',scores(here/f'{provider}.md'))
for link in re.findall(r'\]\(([^)]+)\)',(here/'README.md').read_text()):
    assert (here/link.split('#')[0]).exists(), link
print('Verified V9 text, review requests, archive, links and both final reviews.')
