"""Packet integrity smoke test prior to acquiring all outcomes."""
import release_stage as x
if __name__=='__main__':
    for sid in [0,1,4,5]:
        state=x.fresh()
        data=x.taskdata(x.STREAMS[sid][0])
        for b in [0,1]:
            m,a=x.receive('paid',sid,b,state,data,[],{})
            print(x.replay(sid,b,m,a)[0])
