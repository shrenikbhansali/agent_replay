"""Public metadata for the continual language learning manuscript."""
import ref_meta as rm
from pathlib import Path
ACL=dict(prefercall='2026.findings-acl.1676',evolveqa='2026.emnlp-main.2373',contextdpo='2025.findings-acl.536',csks='2025.emnlp-main.233',kuplay='2025.findings-acl.1326',
    bridges='2024.acl-long.550',latenty='2025.emnlp-main.490',taskvectors='2023.findings-emnlp.624',
    countermem='2026.findings-emnlp.1054',disentqa='2023.acl-long.559',longpre='2021.emnlp-main.565',
    multistage='2025.findings-naacl.303',timeaware='2022.tacl-1.15',chronosacl='2026.findings-acl.546',
    compliance='2026.groundlm-1.21',confprop='2026.eacl-long.273',fides='2026.emnlp-main.1772',temporalwiki='2022.emnlp-main.418',wikifactdiff='2024.lrec-main.1532',wallatcl='2026.findings-acl.103',
    ste='2024.acl-long.570',ssr='2024.acl-long.77',genref='2024.findings-emnlp.768',mquake='2023.emnlp-main.971',augmentcl='2026.findings-aacl.225',wocontext='2026.eacl-long.320',
    springcl='2026.emnlp-main.1551',noworse='2026.findings-acl.473',fengdist='2024.emnlp-main.333',
    pseudof='2025.findings-acl.1212',adacad='2025.naacl-long.581')
ARX=dict(pacttyped='2609.35865',invariantdm='2612.17970',answerperm='2611.14413',
    binding='2310.17191',functionv='2310.15213',coinlm='2602.19043',erencl='2403.17431',memini='2605.05097',hierpref='2407.13048',
    discrimdesign='1205.6283',frequencyarray='math/0511173',tmem='2606.04536',kairos='2605.22769',rcl='2607.02020',controlmap='2610.36109',
    revgym='2612.17973',faithqa='2604.25313',mir='1908.04742',cptreplay='2508.01908',
    compatibility='2610.36734',pride='2309.03882',decisionorder='2611.31174',mcqorder='2607.20864',pathbench='2608.01149',cicm='2609.38866',orchestration='2612.00604',skillschange='2611.39662',
    arr='2606.10298',focuscl='2601.04131',authority='2609.00753',jinreversal='2612.00761',
    horizon='2604.17283',perma='2603.23231',alignusers='2603.12273',
    libevo='2606.25402',apiupdates='2604.09515',mcpevol='2607.14642',memdrift='2605.24941',
         captrack='2603.06610',senscl='2606.09525',earlycl='2605.12705',lossaware='2411.02688',cpi='2410.10796',pkick='2510.02370',transient='2311.08360',olora='2310.14152',ilora='2402.18865',
         whencl='2607.07847',harness='2608.19013',memcl='2604.27003',agents='2610.25858',
         oneill='2607.11020',supersede='2606.27472',serac='2206.06520',alora='2504.12397',
         pointer='1704.04368',copynet='1603.06393',erase='2406.11830',gem='1706.08840',remix='2411.07175',
         chrono='2604.05096',jacob='1803.00443',sdft='2601.19897',cagd='2610.06940',credit='2610.35295',
         ckplug='2503.15888',calibrate='2102.09690',cad='2305.14739',kortukov='2404.16032',tapas='2004.02349',
         longmem='2410.10813',lwf='1606.09282',instructc='2203.02155',replay='1902.10486',raft='2403.10131',
         sdlearn='2609.33620')
ACL.update(massiveacl='2023.acl-long.235',cdialog='2024.lrec-main.363',augdialog='2024.findings-acl.431')
ARX.update(selftalk='2602.20162',nowrite='2610.05200',distcon='2402.14874',onpolicycl='2612.13544',
    accesscl='2606.06032',mechancl='2601.18699',threeface='2611.30151',probeforget='2203.13381',
    suppress='2611.40372',nevertaught='2612.09572',unforgettable='2409.02228',posthoccl='2604.15794',
    spectral='2605.20296',harnessbenchmark='2609.04280',sgddata='1909.05855',credo='2608.27790',
    coharness='2607.22688',continental='2605.09998',evoharness='2608.15071',selfharness='2606.09498',
    evoundo='2608.28363',harnessevolve='2609.00829',invalidation='2609.00243',stalecontext='2610.05281',
    tooluse='2612.20295',policyground='2612.04357',lookout='2611.38531',cicl='2606.08151',twincheck='2609.26911',
    autotask='2606.09316',skillpro='2602.01869',musclemem='2608.08995',spem='2610.26995',synthproc='2512.20278',
    memskill='2602.02474',externalize='2604.08224',learndo='2611.01386',transportkey='2606.02860',
    introspect='2604.16812',betley='2501.11120',wam='2612.13298',reawaken='2403.09613',
    mempa='2610.30485',compass='2510.07043',prefine='2604.17886',latentpref='2510.17132',
    prefeval='2502.09597',planner='2402.01622',bwtmap='2510.17776',
    revival='2505.16831',relearner='2612.05870',pathcut='2609.34442',skillaccess='2610.15492',benign='2406.13356',syntax='2602.03379',teachmm='2510.08564',semantics='1711.11157',logiclm='2409.13724',spuriouscl='2501.13453',hyperfix='2610.41147',mementos='2603.18743',
    aggregate='2004.06316',proportions='1402.5902',ttrl='2504.16084',certified='2510.17472',explore='2611.01307',
    palit='2610.08718',marek='2605.26097',votinglora='2511.21709',permsc='2310.07712',orderdiv='2608.11947',posab='2308.11483',usertool='2608.10042')
ARX.update(pahf='2602.16173',knowact='2607.29433',implicitupd='2612.06323',atu='2608.21544',aubench='2610.17659',capture='2609.02265')
ARX.update(dolphin='2609.24971',rankbias='2608.03091',eembed='2212.03533',benefith='2605.30621',harnessbank='2607.13683',livharness='2607.26598',reharness='2610.12668',cltools='2404.09339',taubench='2406.12045',prefixpref='2602.06714')
ACL.update(emptyrank='2026.acl-short.68',listrank='2024.naacl-long.129')
AGMEM=dict(evforget='2605.09315',mccl='2610.29357',personavtwo='2512.06688',onpers='2610.17203',
    servebench='2610.07792',cardsinfo='2010.05059',feedforward='1106.0895',morrisinfo='2505.24832',
    memfacts='2610.34553',afterdelete='2610.31366',cardextreme='2609.25062',latentagent='2609.23466',
    evolvingpref='2611.25855',perparam='2605.27762',dualagent='2608.22215',transferagents='2611.18624',
    knearest='2303.13824')
ARX.update(AGMEM)
rm.ACL.update(ACL);rm.ARX.update(ARX)
if __name__=='__main__':
    with rm.concurrent.futures.ThreadPoolExecutor(3) as pool:
        list(pool.map(rm.fetch,[*ACL,*ARX]))
