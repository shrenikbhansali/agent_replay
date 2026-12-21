"""The versions in the pinned simulator/build.sbt. Private build directory only."""
from pathlib import Path
import hashlib,subprocess
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'.bench/sci523'
deps=[('org.scala-lang',v,'2.12.9')for v in ('scala-compiler','scala-library','scala-reflect')]
deps.extend([('org.scala-lang.modules','scala-parser-combinators_2.12','2.0.0'),('net.sf.py4j','py4j','0.10.3')])
def get(url):
    return subprocess.check_output(['curl','-sSfL','--retry','2','--max-time','45',url])
def main():
    files=[BASE/'simulator-src.tar']
    assert hashlib.sha256(files[0].read_bytes()).hexdigest()=='abd9b60055157b979b89211188f6cc0e67056ce9059018150ed036afa125c3a3'
    for g,a,v in deps:
        path=f"{g.replace('.','/')}/{a}/{v}/{a}-{v}.jar"
        url='https://repo.maven.apache.org/maven2/'+path
        f=BASE/'deps'/Path(path).name
        expected=get(url+'.sha1').decode().strip().split()[0]
        raw=f.read_bytes() if f.exists()else get(url)
        assert hashlib.sha1(raw).hexdigest()==expected
        if not f.exists():
            with f.open('xb')as z:z.write(raw)
        files.append(f)
        print(url,len(raw),flush=True)
    with (ROOT/'env/science523.sha256').open('x')as z:
        for f in files:print(hashlib.sha256(f.read_bytes()).hexdigest(),f.relative_to(ROOT),file=z)
if __name__=='__main__':main()
