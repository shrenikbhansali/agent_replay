"""Run the unchanged 943 acquisition preflight with the historical model registrations."""
import sys
import parent943 as p
from pathlib import Path
def main(m,s):
    if m in ("phi14","ms24"):
        import wide956
        wide956.register()
    p.pre(s,m)
    b,sig=p.context(m,s)
    print(m,s,"passed",sig["release"],flush=True)
if __name__=="__main__":main(*sys.argv[1:])
