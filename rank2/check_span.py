"""Separate reader priority, normalization, EM/F1 and article-level replay after publication."""
import argparse,json,os
from pathlib import Path
import numpy as np
from scipy.stats import t
from rank2 import span_panel as m, span_replay
from rank2.decision import save


def comparison(report,oracle,order,history_em):
    assert order==oracle["order"] and history_em==oracle["history_em"]
    error=0.
    count=0
    def check(x,y):
        nonlocal error,count
        delta=abs(float(x)-float(y))
        assert delta<1.e-9,(x,y)
        error=max(error,delta)
        count+=1
    def endpoints(r,z):
        avg=np.mean(z)
        err=np.sqrt(np.sum((z-avg)**2)/(len(z)*(len(z)-1)))
        check(r["point"],avg)
        check(r["se"],err)
        check(r["lower"],avg+t.ppf(.025,len(z)-1)*err)
        check(r["upper"],avg+t.ppf(.975,len(z)-1)*err)
        check(r["low05"],avg+t.ppf(.05,len(z)-1)*err)
        delete=[np.mean(np.delete(z,i)) for i in range(len(z))]
        check(r["delete"][0],min(delete))
        check(r["delete"][1],max(delete))
    for subset in ("all","full"):
        block=oracle["panels"][subset]
        for metric in ("em","f1"):
            obs=report["panels"][subset][metric]
            assert obs["groups"]==len(block["groups"]) and obs["n"]==sum(block["sizes"])
            vectors=block["group_means"][metric]
            def arr(k,method):
                return 100*np.array(vectors[str(k)][method])
            for width,stats in vectors.items():
                for name in stats:
                    r=obs["all"][width+"/"+name]
                    z=arr(width,name)
                    endpoints(r,z)
                    check(r["pooled"],np.average(z,weights=block["sizes"]))
            for suffix in ("",":ms24",":o332",":q314"):
                eq=arr(10,"e"+suffix)-arr(10,"q"+suffix)
                eb=arr(10,"e"+suffix)-arr(10,"b"+suffix)
                contrasts=dict(eq10=eq,eb10=eb,
                       ieq=eq+arr(4,"q"+suffix)-arr(4,"e"+suffix),
                       ieb=eb+arr(4,"b"+suffix)-arr(4,"e"+suffix),
                       de=arr(10,"e"+suffix)-arr(4,"e"+suffix))
                for k,z in contrasts.items():
                    r=obs["all"][k+suffix]
                    if suffix=="":
                        assert r==obs["primary"][k]
                    endpoints(r,z)
                    check(r["pooled"],np.average(z,weights=block["sizes"]))
    return count,error


def main(forecast_sha,assessment_sha):
    dest=m.enroll.private()
    assert m.sha(m.LOCK)==forecast_sha and m.sha(m.ASSESS)==assessment_sha
    lock=json.loads(m.LOCK.read_bytes())
    report=json.loads(m.ASSESS.read_bytes())
    assert report["pins"]==lock["pins"]==m.pins() and report["forecast"]==forecast_sha
    p=m.open_scores()
    # Traverse the authenticated source anew. Use no span_grade helpers.
    src=json.loads(m.stage.payload())
    refs={q["id"]:[x["text"] for x in q["answers"]] for article in src["data"]
          for paragraph in article["paragraphs"] for q in paragraph["qas"]}
    assert len(refs)==m.stage.EXPECTED_QUESTIONS
    replay=span_replay.replay([list(z.answers) for z in p.rows],[refs[z.id] for z in p.rows],
                             p.groups.tolist(),p.history,p.full,p.scores)
    n,err=comparison(report,replay,lock["report"]["order"],lock["report"]["history_em"])
    assert m.sha(m.LOCK)==forecast_sha and m.sha(m.ASSESS)==assessment_sha and report["pins"]==m.pins()
    result=dict(job=os.environ["SLURM_JOB_ID"],forecast=forecast_sha,assessment=assessment_sha,
                checked=n,max_error=err,code=m.sha(Path(span_replay.__file__)),
                scope="All original raw judge, leader, oracle and vote means for both grades, both populations, "
                      "both widths, five contrasts for each judge and the arithmetic average. "
                      "Student limits, pooled means and deletion ranges. Separate source and grade replay. "
                      "Same staged inputs, split membership and cached scalar scores. "
                      "Does not verify the allocation policies, offsets or multiplier intervals.")
    save(dest/"check_span.json",result)
    print("PASS",n,err)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--forecast-sha",required=True)
    parser.add_argument("--assessment-sha",required=True)
    main(**vars(parser.parse_args()))
