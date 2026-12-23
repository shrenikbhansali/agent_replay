"""Retrieve a pinned public BFCL evaluation wheel as data only. No installation."""
from pathlib import Path
import hashlib,zipfile,urllib.request

WHEEL="bfcl_eval-2026.3.23-py3-none-any.whl"
URL="https://files.pythonhosted.org/packages/ba/41/ed458527c770c50225b60bae3b0c3444b26804ee455fa2d8f187018d2cb2/"+WHEEL
DIGEST="3bb6dfa5f0c68ad403c9ec50b00db2bb3b4cc9b38ab1ff33f48fe30d853d3a0a"
PATH=Path(__file__).resolve().parents[1]/"external"/"cx_bfcl"/WHEEL

def archive():
    assert hashlib.sha256(PATH.read_bytes()).hexdigest()==DIGEST
    return zipfile.ZipFile(PATH)
if __name__=="__main__":
    if not PATH.is_file():
        PATH.parent.mkdir(parents=True,exist_ok=True)
        with urllib.request.urlopen(URL,timeout=60) as f:
            content=f.read(5_000_000)
        assert hashlib.sha256(content).hexdigest()==DIGEST
        with PATH.open("xb") as f:f.write(content)
    with archive() as z:print("verified",PATH,len(z.namelist()),"files")

