"""One public historical menu, with no prior answers or alternate names."""
import os
from pathlib import Path
import parent943 as p
import cxstats as st
import align951 as a

def main():
    d=p.benchmark("94301")
    text=d["menus"][-1]
    z=a.parse(text)
    roles={(a.domain(method),field) for method,spec in z.items() for field in spec["fields"]}
    assert len(z)==23 and len(roles)==57
    pins=p.c.pins([Path(__file__),Path(p.__file__),Path(a.__file__),p.data.OUT/"checked.json",st.ROOT/"notes/973_pre.md"])
    st.export(st.RESULTS/"973"/"historical.json",dict(menu=text,job=os.environ["SLURM_JOB_ID"],pins=pins))
if __name__=="__main__":main()
