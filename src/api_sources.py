"""Add the BFCL and xLAM sources in a nested destination without overwriting any prior snapshot."""
import cl_sources as snapshot
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
def run(names):
    folder=snapshot.ROOT/'skills';folder.mkdir(exist_ok=True)
    snapshot.ROOT=folder
    old=snapshot.git
    def git(*args,where=folder):return old(*args,where=where)
    snapshot.git=git
    with ThreadPoolExecutor(2)as pool:list(pool.map(snapshot.acquire,names))
if __name__=='__main__':run(sys.argv[1:]or["SalesforceAIResearch/xLAM","ShishirPatil/gorilla"])
