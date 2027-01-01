"""Check the matched strategy requests separately from the V9 blind review."""
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
import json
import re
import sys

folder = Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parent/'history'))
from check import check, digest

root = folder.parents[2]
frozen = folder.parent/'draft-v9'
pdf = root/'paper/ranking-proof/paper.pdf'
assert digest(pdf) in (frozen/'VERSION.md').read_text()
raw = check_output(['pdftotext','-raw',str(pdf),'-'])
assert raw.count(b'\x0c')==25 and raw in (frozen/'REQUEST.md').read_bytes()
question = (folder/'QUESTION.md').read_bytes()
expected = question+b'\n## Manuscript\n\n'+raw+b'\n## Advice request\n\n'+question
assert (folder/'REQUEST.md').read_bytes()==expected
assert not list(folder.glob('p-*.jpg'))
assert (folder/'ROLE.md').read_bytes()!=(frozen/'ROLE.md').read_bytes()
for reviewer in ('codex','claude'):
    check(folder,reviewer,1,folder/'ROLE.md',sha256(expected).hexdigest(),[])
    m = json.loads((folder/f'{reviewer}-1.json').read_bytes())
    assert m['words']==len((folder/f'{reviewer}.md').read_text().split())
    assert m['request_sha256']!=digest(frozen/'REQUEST.md')
    print(reviewer,m['model'],m['effort'],m['words'],'words of strategic advice')
for link in re.findall(r'\]\(([^)]+)\)',(folder/'README.md').read_text()):
    assert (folder/link.split('#')[0]).exists(),link
print('Verified frozen V9 text, identical requests and hashes of both strategic memos.')
