"""Build fresh opposite-order comparison packets using the two frozen PDFs."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
INPUTS={"A":("paper/ranking-reports/paper.pdf","48ddd5616ff8fa4a724be81274bff9cace8233cd33c77e296c16ca8bcdf048c7"),
        "B":("reviews/v4/extensions/ranking/anonymous.pdf","9c64ba07b3141c43441312789f1cc762998da22b6fc2592e072896b216468589")}


def packet(dest):
    dest.mkdir()
    texts={}
    for k,(path,digest) in INPUTS.items():
        f=ROOT/path
        assert hashlib.sha256(f.read_bytes()).hexdigest()==digest
        plain=subprocess.check_output(["pdftotext","-enc","UTF-8","-raw",str(f),"-"]).decode()
        assert len(plain)>50000 and "Anonymous ACL submission" in plain[:200]
        texts[k]=plain.strip()
        subprocess.run(["pdftoppm","-jpeg","-jpegopt","quality=76","-scale-to","1000","-f","1","-l","8",
                        str(f),str(dest/k)],check=True)
    for provider,order in (("codex","AB"),("claude","BA")):
        d=dest/("editorial-"+provider)
        d.mkdir()
        (d/"ROLE.md").write_bytes((HERE/"ROLE.md").read_bytes())
        request=(HERE/"QUESTION.md").read_text()
        for j,k in enumerate(order):
            photos=sorted(dest.glob(k+"-*.jpg"))
            assert len(photos)==8
            for h,p in enumerate(photos):
                os.link(p,d/f"p-{j*8+h+1:02d}.jpg")
            request+="\n\nManuscript "+k+"\n\n"+texts[k]
        request+="\n\nEnd of manuscripts.\n\n"+(HERE/"UPDATES.md").read_text()
        (d/"REQUEST.md").write_text(request)
        print(provider,order,len(request),hashlib.sha256(request.encode()).hexdigest())


if __name__=="__main__":
    os.umask(0o077)
    packet(Path(sys.argv[1]))
