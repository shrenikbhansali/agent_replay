"""Produce or validate a bounded offline study packet."""
from pathlib import Path
import argparse,hashlib,io,json,subprocess,sys,tempfile,zipfile
HERE=Path(__file__).resolve().parent
FILES=("README.md","explore.html","outcomes.npz","verify.py")
ARCHIVE=HERE/"reader.zip"
def make():
    assert __debug__
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w") as z:
        for name in FILES:
            payload=(HERE/"reader"/name).read_bytes()
            if name!="outcomes.npz":
                assert all(x not in payload for x in (b"/storage/",b"/home/",b"sbhansali",b"SLURM"))
            key=zipfile.ZipInfo("reader/"+name)
            key.create_system=3
            key.external_attr=0o100644<<16
            z.writestr(key,payload,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    return buf.getvalue()
def check(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        assert z.namelist()==["reader/"+name for name in FILES]
        for name in FILES:assert z.read("reader/"+name)==(HERE/"reader"/name).read_bytes()
def paper(api):
    for name in FILES:api["record"](HERE/"reader"/name)
    for name in ("pack.py","browse1152.py","viewer.html.in","reader.zip"):api["record"](HERE/name)
    a=api["result"]("1152/render")
    b=api["result"]("1152/paired")
    assert api["result"]("1152/export")["outcomes"]==b["pins"]["results/program/1152/outcomes.npz"]
    assert a["trials"]==33600 and a["valid"]==33002
    assert api["sha"](api["record"](api["P"]/"1152/images.json"))==a["images_hash"]
    assert api["sha"](HERE/"reader/outcomes.npz")==b["outcomes"]==api["sha"](api["record"](api["P"]/"1152/paired.npz"))
    check(ARCHIVE.read_bytes())
def main():
    assert __debug__
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    subprocess.run([sys.executable,"-B",str(HERE/"browse1152.py"),"--check"],check=True)
    raw=ARCHIVE.read_bytes() if args.check else make()
    check(raw)
    with tempfile.TemporaryDirectory() as d:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:z.extractall(d)
        q=subprocess.run([sys.executable,"-B","reader/verify.py"],cwd=d,text=True,stdout=subprocess.PIPE,check=True)
        assert q.stdout.strip().endswith("Selected outcome, pairing and interval checks passed.")
        print(q.stdout.splitlines()[-1])
    if not args.check:
        tmp=ARCHIVE.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.replace(ARCHIVE)
    print("Offline packet",len(raw),hashlib.sha256(raw).hexdigest())
if __name__=="__main__":main()
