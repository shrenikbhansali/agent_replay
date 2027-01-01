"""Keep every numbered draft complete within Codex's 1,048,576 character limit."""
from pathlib import Path
from hashlib import sha256
import json, sys, re
def prepare(dest):
    d=dest/'history-codex'
    old=d/'REQUEST.md'
    inputs=json.loads((dest/'inputs.json').read_text())
    expected=inputs['requests']['codex']['request']
    text=old.read_text()
    assert sha256(text.encode()).hexdigest()==expected
    text=text.replace("You have full extracted text with page markers, ordered as specified in the packet, plus", "You have the first eight pages of each of A, B, X and C, all pages including appendices of V1–V9, the complete note and evidence sheet, plus")
    pages=0
    for key in 'ABXC':
        start=text.index(f'[{key} page 9]')
        end=text.index(f'### End {key}',start)
        pages+=inputs['sources'][key]['pages']-8
        text=text[:start]+f'[End of the eight main pages of {key}. Back matter not included.]\n'+text[end:]
    assert len(text)<1048576 and text.strip()+'\n'==text
    old.write_text(text)
    inputs['abridged_codex']=dict(request=sha256(text.encode()).hexdigest(),bytes=len(text.encode()),chars=len(text),pages=sum(entry['pages'] for entry in inputs['sources'].values())-pages)
    (dest/'inputs.json').write_text(json.dumps(inputs,indent=2)+'\n')
    print(inputs['abridged_codex'])
if __name__=='__main__': prepare(Path(sys.argv[1]))
