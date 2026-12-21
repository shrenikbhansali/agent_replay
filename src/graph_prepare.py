"""Finite schedules of graph comparison prompts at specified random seeds, using only the archived approvals."""
import sys
import graph_cycles
import short_walks
def run(models,areas,seeds):
    graph_cycles.decompose=short_walks.decompose
    for m in models:
        for a in areas:
            for k in seeds:graph_cycles.init(int(m),a,int(k),'both','t')
if __name__=='__main__':run(sys.argv[1],sys.argv[2],sys.argv[3:])

