"""Refresh the navigation tables from filenames and submitted experiment designs.

No reads of trial records, benchmarks, weights, or evaluation outputs. Multiple
directions can reference one experiment. A launch tag is not a study number.
"""
import argparse
import collections
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# Include direct dependencies of each manuscript and previous versions of its question.
TOPICS = {
    "replay-calibration": "663-675 693 712 729 748 756 761 765 770 775 787 797 805 814 828-919 925 926 930 933",
    "verified-successes": "942-945 957 974 985 990-994 1000-1002 1010-1012 1029-1036 1049 1051-1053 1055-1070 1079-1081 1085 1088-1152",
    "self-training": "879 910 920-922 925 927-929 932-934 936-939 943 944 946-949 956 1000-1002 1010-1012 1025 1027-1037 1040 1045-1053 1061 1094-1099 1101-1103 1106 1110-1114 1116-1118",
    "interface-transfer": "691 693 920 923 924 926 930 931 935-946 950-959 970-999 1003-1009 1013-1024 1026 1028 1030-1032 1038-1045 1053-1060 1063-1066 1068-1078 1082-1089 1104 1105 1123 1130 1131 1133 1134 1145 1146",
    "memory-and-harness": "460-699 705 712 729 748 761 775 797 805 814 835 859 886-889 910 917 924 927 928 932 940 950 972 974 975 984 985 994 1018 1019 1027 1030 1035 1049 1053 1061 1075 1086 1104 1105 1117 1118 1145 1146",
    "optimizer-state": "847 899 925 946 1046 1047 1051 1085 1101-1103 1106-1109 1114 1116 1119 1122-1127 1129 1132-1135 1140 1144 1147 1149 1150",
    "error-transmission": "1000 1010-1012 1030 1035 1049 1052 1055-1057 1079 1081 1092-1100 1106 1115 1117 1118 1120 1121 1128 1136-1148 1151 1152",
    "earlier": "0-459 700-827",
}
# Additional archived scripts and aggregate reports with different numbering.
ALIASES = {
    674:(675,), 846:(847,899), 847:(899,), 886:(889,), 887:(889,), 888:(889,),
    922:(921,), 926:(925,), 932:(928,), 987:(986,), 1096:(1095,1094),
    1126:(1125,), 1134:(1133,), 1138:(1137,), 1143:(1142,),
}
CLOSED = {265,878,919,936}
JOINT_REPORTS = {
    846:"899_results",847:"899_results",886:"889_results",887:"889_results",888:"889_results",
    922:"921_922_ste_results",926:"925a_926a_results",932:"928_932_results",
    938:"939_results",1095:"1094_pilot",1096:"1094_pilot",1126:"1125_pilot",
    1134:"1133_pilot",
}

def ids(spec):
    for token in spec.split():
        lower,*upper=map(int,token.split("-"))
        yield from range(lower, (upper[0] if upper else lower)+1)

def organize(path,pattern,glob):
    folders=collections.defaultdict(list)
    for f in sorted((ROOT/path).glob(glob)):
        m=re.search(pattern,f.name)
        if m:
            folders[int(m.group(1))].append(f.relative_to(ROOT).as_posix())
    return folders

def batch_index():
    # Join by exact worker script. Some scripts are shared by multiple studies.
    manifests=collections.defaultdict(set)
    for path in sorted((ROOT/"jobs").glob("cx[0-9]*.json")):
        if not re.fullmatch(r"cx\d+",path.stem):
            continue
        for row in json.loads(path.read_text()):
            for i in (3,5):
                if len(row)>i and row[i]:
                    manifests[row[i][0]].add(path.stem)
    return manifests

def link(name,path):
    return f"[{name}](../../../{path})"

def tables(topic,study_ids,notes,src,outputs,manifests):
    outlines=["# Experiment index","",
        "[Direction](../README.md) · [Results](../results/README.md) · [Drafts](../drafts/README.md)","",
        "The study number joins the original notes to likely workers by filename. Related numbers identify shared code or reports. Follow the protocol and job record to establish the exact invocation.",
        "", "The [batch map](batches.tsv) lists matching Codex manifests by worker. Tags such as \x60cx940\x60 are batch numbers. A manifest records intended commands. Check its receipts under [logs](../../../logs/checkin1/) and the verification in the corresponding study before citing an outcome.",
        "", "| Study | Plans and checks | Source files | Shared with |", "|---|---|---|---|"]
    results=["# Results index","",
        "[Direction](../README.md) · [Experiments](../experiments/README.md) · [Drafts](../drafts/README.md)","",
        "Results stay at their original locations. A directory can hold only a plan, partial work, or a failed run. Read the linked report and its verification scope. Empty cells denote no filename match. For early experiments use the original campaign records and the historical results links in the direction guide.",
        "", "Respect all [data boundaries](../../README.md#data-boundaries). The record of a past evaluation grants no new data access. Keep blinded analyses closed until their protocols permit reading them.",
        "", "| Study | Reports and observations | Output folders |", "|---|---|---|"]
    rows=["study_by_worker_name\tworker\tmanifest\tbatch_log_directory"]
    def note(k):
        return link(Path(k).stem,k)
    num_rows=0
    for i in sorted(study_ids):
        info=notes[i]
        workers=src[i]
        places=outputs[i]
        if not (info or workers or places or i in ALIASES):
            continue
        num_rows+=1
        plans=[q for q in info if re.search(r"_(?:pre|.*_pre|checks?|design|protocol|split|.*lock.*|metric|window|models|overlap|contract|.*_check)\.md$",q)]
        reports=[q for q in info if q not in plans]
        scripts=[link(Path(k).name,k) for k in workers]
        extra=", ".join(map(str,ALIASES.get(i,()))) or "—"
        dest=" · ".join(link(Path(k).name,k+"/") for k in places) or ("See "+extra if extra!="—" else "—")
        if i in CLOSED:dest="Protected. Use the report only."
        if i in (1101,1116):dest="Forecast protocol applies. See [1116](../../../notes/1116_pre.md)."
        outlines.append(f"| {i} | {' · '.join(map(note,plans)) or '—'} | {' · '.join(scripts) or '—'} | {extra} |")
        refs=list(map(note,reports))
        if i in JOINT_REPORTS:
            k=JOINT_REPORTS[i]
            refs.append(link("Related "+k,"notes/"+k+".md"))
        results.append(f"| {i} | {' · '.join(refs) or '—'} | {dest} |")
        for worker in workers:
            for tag in sorted(manifests.get(worker,()),key=lambda s:int(s[2:])):
                rows.append(f"{i}\t{worker}\tjobs/{tag}.json\tlogs/checkin1/{tag}/")
    if len(rows)==1:
        outlines[6]="No matching Codex manifests. For this period follow the original notes and campaign logs linked in the direction guide."
    print(f"{topic}  {num_rows} study rows, {len(rows)-1} matching worker and batch pairs")
    return {"experiments/README.md":outlines,"results/README.md":results,
            **({"experiments/batches.tsv":rows} if len(rows)>1 else {})}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true",help="replace only generated tables")
    args=ap.parse_args()
    notes=organize("notes",r"^(\d+)", "*.md")
    src=organize("src",r"(?<!\d)(\d{3,4})(?!\d)", "*.py")
    outputs=organize("results/program",r"^(\d+)","*")
    groups={k:set(ids(s)) for k,s in TOPICS.items()}
    for k in list(groups):
        for i in list(groups[k]):
            groups[k].update(ALIASES.get(i,()))
    available=(set(notes)|set(src)|set(outputs)) & set(range(1153))
    unassigned=available-set.union(*groups.values())
    if unassigned:raise ValueError(f"No direction for {sorted(unassigned)}")
    manifests=batch_index()
    stale=[]
    for k,v in groups.items():
        for fname,ls in tables(k,v,notes,src,outputs,manifests).items():
            q=HERE/k/fname
            value="\n".join(ls)+"\n"
            if args.write:
                q.parent.mkdir(parents=True,exist_ok=True)
                q.write_text(value)
            elif not q.exists() or q.read_text()!=value:stale.append(str(q))
    if stale:raise SystemExit("Refresh with --write after reviewing changes: "+str(stale))
    print(f"Indexed {len(available)} distinct numbered entries across all directions.")
if __name__=="__main__":main()
