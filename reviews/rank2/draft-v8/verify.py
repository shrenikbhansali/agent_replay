"""Check the two frozen manuscripts, strategy exchange and standalone reviews from the repo root."""
from pathlib import Path
from subprocess import check_output
from zipfile import ZipFile
import json
import re
import sys

here = Path(__file__).resolve().parent
reviews = here.parent
sys.path.insert(0, str(reviews/'history'))
from check import check, digest, scores


def pdf(name):
    return Path(f'paper/ranking-{name}/paper.pdf')


def raw(name):
    return check_output(['pdftotext', '-raw', str(pdf(name)), '-'])


def images(folder):
    hashes = [digest(img) for img in sorted(folder.glob('p-*.jpg'))]
    assert len(hashes) == 8
    return hashes


old, advice = reviews/'draft-v6', reviews/'v6-advice'
assert (old/'ROLE.md').read_bytes() == (here/'ROLE.md').read_bytes()
assert raw('submission') in (old/'REQUEST.md').read_bytes()
base = (old/'REQUEST.md').read_bytes().replace(raw('submission'), raw('v6-theory'))
request = (here/'REQUEST.md').read_bytes()
assert request.startswith(base) and raw('v6-theory').count(b'\x0c') == 24
for name in ('patterns.py', 'gaps.py'):
    assert (pdf('v6-theory').parent/name).read_bytes().strip() in request[len(base):]
with ZipFile(reviews/'artifacts/draft-v8.zip') as archive:
    assert archive.read(str(pdf('v6-theory'))) == pdf('v6-theory').read_bytes()
assert images(old) == images(advice)
check(advice,'claude',1,advice/'ROLE.md',digest(advice/'REQUEST.md'),images(old))
assert raw('submission') in (advice/'REQUEST.md').read_bytes()
first, second = [json.loads((here/f'claude-{n}.json').read_text()) for n in (1,2)]
assert first['state'] == 'sent'
for field in ('request_sha256','role_sha256','stdin_sha256','images_sha256','model','effort'):
    assert first[field] == second[field]
for folder, label in [(old,'submission'),(here,'v6-theory')]:
    assert digest(pdf(label)) in (folder/'VERSION.md').read_text()
    for p in ('codex','claude'):
        call = 2 if folder==here and p=='claude' else 1
        check(folder, p, call, folder/'ROLE.md', digest(folder/'REQUEST.md'), images(folder))
        print(folder.name, p, 'soundness, excitement, overall', scores(folder/f'{p}.md'))
for link in re.findall(r'\]\(([^)]+)\)',(here/'README.md').read_text()):
    assert (here/link.split('#')[0]).exists(), link
print('Verified review inputs, models, output hashes, source PDFs, archive and links.')
