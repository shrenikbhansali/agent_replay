"""Read an image-only primary reference locally for formula checks."""
from stats_io import *
import subprocess
import tempfile
with tempfile.TemporaryDirectory() as d:
    inp=ROOT/'refs/trybula.pdf'
    subprocess.run(['pdftoppm','-r','160','-gray',str(inp),d+'/page'],check=True)
    pages=sorted(Path(d).glob('*.pgm'))
    with (ROOT/'refs/trybula.ocr').open('w') as f:
        for i,p in enumerate(pages):
            print('PAGE',i+1,file=f,flush=True)
            subprocess.run(['tesseract',str(p),'stdout','--psm','6'],stdout=f,check=True)
