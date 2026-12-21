"""Standalone scholarly source inventory for the agent study. Public keys in, private draft out."""
import re,json,sys,os,unicodedata
from pathlib import Path
import requests
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'refs'/'agents'
BASE.mkdir(exist_ok=True)
KEYS={
    'olmo':'2501.00656','lora':'2106.09685','alfworld':'2010.03768','spider':'1809.08887',
    'cascade':'1502.02763','mis':'1906.03393','bader':'1904.11234','closesort':'2611.10538',
    'pdgd':'1809.08415','her':'1707.01495','apple':'2310.19064','skillforge':'2610.09832',
    'coharness':'2607.22688','cove':'2608.01234','anneal':'2610.01235','funnel':'2609.08919',
    'hzero':'2609.24974','evo2':'2610.13025','eve':'2608.05446','clh':'2608.19013',
    'selfcl':'2610.25858','echo':'2510.10304','vel':'2612.18128','memskill':'2602.02474',
    'byoa':'2609.38372','sesa':'2607.29468','hasp':'2605.17734','selfgain':'2605.30621',
    'ceiling':'2610.11655','skillbench':'2608.03874','evoh':'2609.00829','levers':'2608.02636',
    'forth':'2612.12383','ram':'2609.09134','feedback':'2604.03098','comap':'2606.02372',
    'distill':'2607.14777','swecl':'2507.00014','contauto':'2611.05108','ltools':'2609.34151',
    'corebench':'2606.11864','repobench':'2306.03091','activetask':'2610.00906',
    'apiless':'2505.24197','apitraj':'2605.09734','ltp':'2611.36974','turansick':'2102.05570',
    'med':'2402.10282','slate':'2402.02171','fair':'1802.07281','unbiased':'2108.03440',
    'banditfair':'2103.02735','exp4p':'1002.4058','descriptions':'2602.20426',
    'star':'2203.14465','tora':'2309.17452','lark':'2605.30651','rhi':'2607.15524','selfsearch':'2609.37968',
    'backtranslate':'2506.19171','gsm':'2110.14168','svamp':'2103.07191','pal':'2211.10435',
    'gflow':'2111.09266','adsub':'1003.3967','subcov':'2106.16115','cepo':'2312.15458',
    'cerl':'2002.03218','toolformer':'2302.04761','selftool':'2502.05867','tir':'2608.28447',
    'pattern':'2509.23292',
    'failrepair':'2610.22984','rethink':'2606.04703','harvest':'2612.17878','faithful':'2601.22436',
    'agpv':'2611.19122','selfverify':'2607.24300','carc':'2611.14505','skilllearn':'2604.20087',
    'improve':'2610.30499','toolharness':'2609.05736','apigen':'2406.18518','switchcraft':'2605.07112',
    'tooldoc':'2308.00675','toolace':'2409.00920','xlam':'2409.03215','toolmind':'2511.15718',
    'citin':'2410.12952','looplm':'2608.18171','closeloop':'2512.23611','paratool':'2605.29561',
    'acquire':'2606.03657','stun':'2611.30034','craft':'2607.22642','evolvingtools':'2410.06617',
    'tinr':'2604.10788','ael':'2604.21725','workflows':'2610.01026','evohint':'2612.15347',
    'trades':'1810.02296','memlens':'2607.25992','envpilot':'2609.07357','toffee':'2607.06233',
    'isub':'1703.08636','broadens':'2611.33612','rearc':'2404.07353',
    'rest':'2308.08998','svd':'2605.26132','rsi':'2612.19209',
}
for _k,_a in [["cci","2605.05716"],["agentspec","2606.14674"],["inverse","1510.03130"],["planxl","2606.22388"],["mom","2610.25425"],["taskbench","2311.18760"],["inout","2509.01560"],["gnnverify","2603.14730"],["tsel","2610.31483"],["mnms","2403.11085"],["graphtb","2612.10184"],["externalize","2604.08224"],["robotco","2610.09228"],["scaleagent","2611.12120"],["peam","2605.27762"],["mccl","2610.29357"],["modmem","2603.01761"],["factor","2610.15492"],["sleep","2611.39784"],["epistemic","2609.33013"],["dualayer","2608.22215"],["controlled","2607.13591"],["hmemory","2608.15008"],["clam","2611.20759"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["auditgraph","2512.23760"],["wasp","2611.04003"],["rsiflow","2610.21791"],["simrsi","2611.18856"],["rrsi","2609.24972"],["disrsi","2610.23839"],["vevo","2610.39158"],["hemo","2610.40023"],["outlive","2610.32578"],["inparam","2610.08630"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["garp","1505.00508"],["rho","2206.07137"],["shodge","2611.30135"],["biasfilter","2505.23829"],["topodpo","2611.01551"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["piano","2002.09133"],["extropy","1109.6440"],["knnlm","1911.00172"],["adaptknn","2211.07828"],["asai","2403.03187"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["context2h","2608.15071"],["coevmem","2610.33539"],["codecontinual","2611.03219"],["jit","2608.25593"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["uncertainty","2512.17116"],["eahr","2608.07152"],["sort","2012.09475"],["mst","2611.29623"],["near","2610.13314"],["induce","2003.05562"],["lookups","2611.00450"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["queries","2404.17214"],["adaptiveir","2606.25249"],["anrf","2310.10462"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["screenRSVM","1912.11217"],["sparsemap","1802.04223"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["cleexam","2610.33956"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["moddrop","1501.00102"],["raft","2403.10131"],["reuseagent","2604.27003"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["tmem","2606.04536"],["verifiedskills","2611.01386"],["ring","2608.01630"],["rememberlm","2610.35089"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["webshop","2207.01206"],["beacon","2605.06078"],["crispmemory","2612.03272"],["gigpo","2505.10978"],["hinttree","2612.21469"],["anchor","2611.10382"],["coharl","2610.36469"],["bridgeagent","2609.36505"],["metalayer","1904.03758"],["bilevel","1805.08136"],["dpp","2006.13701"],["had","2610.02858"],["cotrace","2610.10426"],["hace","2610.16078"],["frog","2612.14924"],["sens","2612.20551"],["helix","2608.13951"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["utilitytool","2603.19896"],["efftools","2606.00135"],["stoptools","2607.27083"],["effsurvey","2601.14192"],["factorloss","1602.02450"],["ppisvrg","2601.21470"],["harnessworld","2612.15249"],["retro","2606.05922"],["ppionline","2510.22586"],["verifierh","2610.17609"],["harnesssq","2610.14224"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["memrsi","2611.36706"],["longskill","2609.34649"],["roboevo","2611.34675"],["ttse","2609.24289"],["coevomem","2608.01739"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["blocksFKN","1512.09045"],["selector","2410.13609"],["actsearch","2609.32430"],["nova","2612.07186"],["globe","2609.37544"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["finitebound","2605.20572"],["logging","2605.15108"],["auglog","2202.01721"],["optimalpolicy","2606.17515"],["multieval","2408.08706"],["robustlog","2611.10095"],["sepec","2202.13234"],["poldiff","2406.06856"],["hull","2608.09812"],["cfshap","2607.16999"],["samplingdpp","1510.06618"],["sharpmin","2608.13822"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["labelsls","2611.28169"],["weakselect","2309.14563"],["ridgedraw","2204.04776"],["banditlist","2502.09257"],["costtrial","2609.36387"],["partialopt","1907.05772"],["partialmin","1902.00470"],["sparsebandit","2605.29645"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["pricebandit","2405.10027"],["bandit1802","1802.07427"],["banditstructured","2502.18709"],["treeexpectation","2008.12988"],["neuralmst","1701.00874"],["hprlvr","2610.20497"],["cored","2612.15433"],["capslog","2611.15572"],["plausiblenegative","2602.03516"],["banditnmt","1704.06497"],["banditmt","1601.04468"],["evohrn","2608.15071"],["himpo","2606.16285"],["chill","2607.25825"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["lifeagent","2505.11942"],["lifeskill","2606.04815"],["erl","2602.13949"],["practiceembodied","2608.30760"],["weaver","2612.16328"],["oevodagger","2612.13474"],["studypolicy","2612.20062"],["reflectrl","2608.03972"],["pioneerslm","2604.09791"],["hsd","2607.18955"],["trajectoryinformed","2603.10600"],["memorycentric","2610.29357"],["posesolver","2607.29468"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["teachdims","1512.02181"],["gradmatch","2103.00123"],["gmrehearse","2203.14544"],["gcrcontinual","2111.11210"],["corebilevel","2006.03875"],["distillprov","2307.08086"],["datasetdistillation","1811.10959"],["distillfail","2608.00782"],["sdpo","2601.20802"],["reteach","2610.11529"],["coresetnoise","2011.07451"],["iwdd","2510.27253"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["semproj","2609.36626"],["agentstream","2608.00155"],["textdom","2511.10674"],["vigil","2610.04287"],["magicquery","2406.12692"],["excot","2503.19988"],["misp","2005.00689"],["rsiv","2610.35316"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["r2orch","2610.22740"],["learnable","2609.18321"],["edgeteaching","2601.18778"],["agentark","2602.03955"],["exeparse","2104.05819"],["denotations","1606.06900"],["blackteach","2206.15205"],["reinforceteach","2204.11897"],["evosight","2612.10223"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["knowh","2611.15268"],["toroute","2611.05636"],["limitsql","2609.24186"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["livHarness","2607.26598"],["ttharness","2607.08124"],["benchtrace","2605.29225"],["shharness","2609.24130"],["seagym","2606.17546"],["harnesslearn","2609.36892"],["cfdis","2603.16843"],["rollreplay","2609.33875"],["offdef","2006.09438"],["opeemb","2202.06317"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["ecsq","1010.3091"],["decisionreg","1402.5886"],["odt","1003.0722"],["learnbiased","2304.11735"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["drband","1103.4601"],["drseq","1503.02834"],["minope","1612.01205"],["basepg","2301.06276"],["combineope","2107.11533"],["scorefix","2409.12917"],["errorlm","2603.03742"],["mirafix","2608.06950"],["retrysql","2507.02529"],["riskyrev","2609.35832"],["cscsql","2505.13271"],["selfdebug","2304.05128"],["riseai","2407.18219"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["divskill","2605.21792"],["whenagents","2603.20324"],["wherecollapse","2604.16027"],["uniformright","2605.00365"],["rlvrover","2606.15455"],["awarerare","2601.08763"],["agentteams","2602.01011"],["evoqual","2607.13683"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["slatepi","1605.04812"],["slateseq","2007.12986"],["slateope","2402.02171"],["slatecv","2106.07914"],["passko","2505.15201"],["promptint","2602.21189"],["widepass","2605.27000"],["simko","2510.14807"],["contextpm","2610.19804"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["limmc","2001.11851"],["obc","2405.05736"],["anyope","2210.10768"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["mcgrad","2604.22785"],["cqbr","2609.36958"],["nopo","2611.17287"],["parityreplay","2612.00739"],["precommitgate","2608.05810"],["memoryinfl","2608.00017"],["edv","2606.24428"],["impself","2408.09849"],["tailnarrow","2411.00750"],["literal","1411.7280"],["lireplay","1003.5956"],["dudikreplay","1210.4862"],["onlinebandit","2402.07453"],["blackwell","1701.07602"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["yangcross","2609.22547"],["passdiversity","2610.07405"],["alpartial","1802.07427"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["multiobj","1509.07445"],["daireservoir","2404.03194"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["sqlground","2610.05060"],["sqledit","2305.13073"],["skillglow","2609.02217"],["metaskill","2607.05297"],["fixminer","1810.01791"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["nbestsql","2210.10668"],["t5sr","2306.08368"],["ormsql","2606.30851"],["tracesql","2608.17795"],["cfdb","2611.34363"],["exesql","2505.17231"],["sqlbr","2512.22744"],["nutssql","2607.10911"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["testsuite","2010.02840"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["continualharness","2611.22299"],["evofailure","2608.12851"],["embodiedexposure","2611.08318"],["falsifygate","2611.14326"],["sqlmorph","2609.08950"],["starql","2502.13550"],["experag","2506.00842"],["gradesql","2509.01308"],["proactiveagent","2604.20572"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["pilotharness","2608.26530"],["recoveragent","2610.27465"],["rsiagent","2609.15364"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["justharness","2610.26426"],["scholarevolve","2609.40169"],["segrsi","2612.05647"],["haseagent","2607.03935"],["vibetrain","2610.26342"],["autosaddle","2608.23041"],["datacentricbandit","2311.14110"],["sequentialsearch","2610.39231"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["optab","2611.24757"],["statepm","2510.19158"],["graphband","1502.07617"],["loggerrob","2611.10095"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["vpoagent","2605.22817"],["dryfine","2609.31688"],["kappo","2611.03146"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["finitehajek","2605.20572"],["hullbounded","2608.09812"],["sharptreat","2608.13822"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["continuation","2605.09998"],["evobench","2609.04280"],["rsienviron","2611.01736"],["pastbench","2608.04003"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["ishida2017","1705.07541"],["ishida2019","1810.04327"],["scar","2311.15502"],["chu2020","2007.02235"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["chenand","2309.12162"],["freidling","2405.07026"],["yucomp","1711.09535"],["stochlabel","2302.00299"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["harnessadaptrl","2610.28069"],["ruharness","2610.36826"],["aauto","2606.01770"],["hmed","2610.07979"],["museautoskill","2605.27366"],["maskills","2609.02094"],["taolive","2608.15763"],["criticeb","2607.12397"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["matchbin","2609.03227"],["fastbin","2602.20498"],["weakfog","1908.07352"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["partialclean","1805.09247"],["linearpartial","2302.03683"],["weakproper","2103.02893"],["vanrooycorrupt","1504.00091"],["indirectsup","2006.08791"],["stablerisk","2511.22823"],["gillcar","0811.0683"],["ghcar","1407.7183"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["harnesssiblings","2611.04277"],["meraroute","2608.10333"],["aspec","2611.01870"],["skillcomposer","2606.06079"],["dividecoop","2606.10684"],["coreteach","2601.21600"],["maporl","2502.18439"],["toolprimitive","2609.01736"],["memorysafe","2610.31446"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["testroll","1811.00457"],["pessieval","2510.18161"],["policychoice","2607.29281"],["transduction","2311.04561"],["surveysampling","2604.01160"],["transductloo","2603.02043"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["subgml","2310.07973"],["rateprio","2111.07966"],["upliftcov","2509.04315"],["ltt","2110.01052"],["regretmatch","2602.08892"],["upliftrule","2610.37966"],["anyope","2210.10768"],["selectbio","2504.19380"],["modif","1802.06710"],["securetree","2611.01134"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["dast","2609.33038"],["quasimotto","2607.01179"],["couplediff","2605.11311"],["srdecode","2609.39560"],["diffcodegen","2605.20473"],["stablellm","2510.13143"],["correrrors","2506.07962"],["capabilityvote","2607.20768"],["samplingcalib","2605.11128"],["lawlift","2607.17384"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["openloop","2608.09380"],["heldskill","2609.39148"],["graspagent","2605.29668"],["guardrsi","2611.23476"],["regimes","2606.10241"],["interfer","2611.02443"],["biomselect","2504.19380"],["coopost","2608.02391"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["efficientplay","1106.2429"],["oracleadversarial","1606.00313"],["transductivelower","1602.03027"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

for _k,_a in [["hamomodel","2610.34724"],["skillboost","2607.26643"],["skilladherence","2612.08883"],["eviskill","2610.05030"],["skillverified","2610.11781"],["embodiskill","2605.10332"]]:
    if _a not in KEYS.values():
        assert _k not in KEYS
        KEYS[_k]=_a

def get(item):
    k,aid=item
    f=BASE/f'{k}.bib'
    if f.exists():return
    try:
        response=requests.get('https://arxiv.org/bibtex/'+aid,timeout=22)
        response.raise_for_status()
        text=response.content.decode()
        assert text.lstrip().startswith('@')and aid in text
        f.write_text(text)
        print(k,aid,len(text))
    except Exception as ex:print('FAILED',k,str(ex)[:92])
def clean(txt):
    t=txt.replace('–','--').replace('—','---').replace('’',"'").replace('“','\x60\x60').replace('”',"''").replace('²','$^2$')
    t=t.replace('α',r'$\alpha$').replace('×',r'$\times$')
    return re.sub(r'(?<!\\)([&_#%])',r'\\\1',t)
def compile_refs():
    text=[];refs=[]
    for k,aid in KEYS.items():
        f=BASE/f'{k}.bib'
        if not f.exists():
            print('missing',k,aid)
            continue
        d=dict(re.findall(r'(\w+)\s*=\s*\{(.*)\}',f.read_text()))
        assert d['eprint']==aid
        title=clean(d['title'])
        author=clean(d['author'].replace('Team OLMo','{Team OLMo}'))
        if len(author.split(' and '))>16:author=' and '.join(author.split(' and ')[:10])+' and others'
        record=f"@article{{{k},\n  title={{{{{title}}}}},\n  author={{{author}}},\n  journal={{arXiv:{aid}}},\n  year={{{d['year']}}},\n  url={{https://arxiv.org/abs/{aid}}}\n}}\n"
        text.append(record)
        refs.append(f"{k}  {aid}  {d['title']}")
    (ROOT/'paper/skill_refs.bib').write_text('\n'.join(text))
    (BASE/'index.txt').write_text('\n'.join(refs)+'\n')
if __name__=='__main__':
    if 'offline'not in sys.argv:
        with ThreadPoolExecutor(3)as workers:list(workers.map(get,KEYS.items()))
    compile_refs()
