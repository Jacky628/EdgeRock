"""Read-only arithmetic checks for Jacky628/EdgeRock ed86d9535707. Python 3.9+."""
import json, sys, math
from pathlib import Path
from statistics import median
from decimal import Decimal as D
root=Path(sys.argv[1] if len(sys.argv)>1 else ".")
hw=root/"docs/paper/receipts/hw-acceptance-20261201"
def read(name):
    return json.loads((hw/name).read_text(encoding="utf8"))
def check(ok,msg):
    if not ok:
        raise ValueError(msg)
def near(a,b):
    check(math.isclose(a,b,abs_tol=1e-6,rel_tol=1e-9),f"{a} != {b}")
groups=[
"MBPP|HumanEval|IFBench|DROP|IFEval",
"SuperGPQA|MMLU|MMLU-Redux|MMLU-Pro|ARC-E|ARC-C|GPQA-Diamond",
"GSM8K|MATH-500|HMMT Feb 2026|HMMT Feb 2025|AIME 2024|AIME 2026|AIME 2025|HMMT Nov 2025",
"BBH|MuSR|BBEH|LiveCodeBench v6",
"WinoGrande|C-Eval|LogiQA2|CMMLU|HellaSwag"]
md=(root/"README.md").read_text(encoding="utf8")
rows={}
part=md.split("#### EdgeRock-4B vs Qwen3.5-4B: all 29 benchmarks",1)[1].strip().split("\n\n",1)[0]
for line in part.splitlines()[2:]:
    name,a,b=[v.strip() for v in line.replace("*","").strip("|").split("|")]
    check(name not in rows,"duplicate "+name)
    rows[name]=(D(a),D(b))
names="|".join(groups).split("|")
check(len(rows)==len(names)==29 and set(rows)==set(names),"benchmark coverage")
delta={n:a-b for n,(a,b) in rows.items()}
for group,want in zip(groups,["32.1","0.1","-24.0","-25.1","-54.9"]):
    members=group.split("|")
    total=sum(delta[n] for n in members)
    check(total==D(want),group+" changed")
    print(group, "mean pp",round(total/len(members),5))
check(sum(v>0 for v in delta.values())==8 and sum(v<0 for v in delta.values())==21,"gain/loss counts")
print("8 gains, 21 drops. Model means:",*[round(sum(x)/29,5) for x in zip(*rows.values())])
for b in (1,512):
    runs=[read(f"p2-bench-b{b}-4k-2k-r{i}.json") for i in (1,2,3)]
    out="end_to_end_output_tokens_per_second"
    dec="decode_tokens_per_second"
    mid=sorted(runs,key=lambda r:r[out])[1]
    dm=median(r[dec] for r in runs)
    check(round(mid[out],3)=={1:205.040,512:8026.025}[b],"output median")
    check(round(dm,2)=={1:207.41,512:12216.63}[b],"decode median")
    print("B",b,"median output / median decode / decode of median-output run",mid[out],dm,mid[dec])
s=read("p4-speculative/metrics.json")["speculative_metrics"][0]
ns,no,k=(s[x] for x in ("emitted_tokens","ordinary_emitted_tokens","total_steps"))
check((ns,no,k)==(99,189,67) and s["net_speedup_achieved"] is None,"unmatched trial")
ds=s["decode_wall_seconds"]
near(ds,sum(s[x+"_seconds"] for x in ("draft","verify","snapshot_restore","replay","acceptance","overhead")))
check(abs(ds+s["prefill_seconds"]-s["generation_wall_seconds"]) < 1e-5,"separate timer discrepancy exceeds 10 us")
near(ds/k,s["net_speedup_inequality_lhs"])
near(ns/k*s["ordinary_per_token_seconds"],s["net_speedup_inequality_rhs"])
for n,key in (("evaluated_draft_tokens","acceptance_rate"),("proposed_draft_tokens","proposal_acceptance_rate")):
    near(s["accepted_tokens"]/s[n],s[key])
    print(key,s[key])
print("Generation ms/token",1000*s["generation_wall_seconds"]/ns,1000*s["ordinary_generation_seconds"]/no)
print("Decode ms/token",1000*ds/ns,1000*s["ordinary_per_token_seconds"])
print("PASS: archived arithmetic only. No matched-latency or model-quality inference.")

if "--export" in sys.argv:
    import csv
    import hashlib
    dest = root/"revision"
    labels = ["Canonical Code & Instr.", "English Knowledge & Sci.", "Core & Comp. Math",
              "Hard Reasoning & Code", "Chinese, Logic & Compl."]
    with (dest/"benchmarks.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["task","group","edgerock","qwen","delta_pp"])
        for g,label in zip(groups, labels):
            for n in g.split("|"):
                w.writerow([n,label,*rows[n],delta[n]])
    opt=root/"runtime/optimizations"
    meta=json.loads((opt/"SOURCE.json").read_text())
    check(len(meta["components"])==8,"manifest size")
    with (dest/"release-hashes.txt").open("w") as f:
        print("SOURCE.json base_commit",meta["base_commit"],file=f)
        for name, rec in sorted(meta["components"].items()):
            sha=hashlib.sha256((opt/name).read_bytes()).hexdigest()
            check(sha==rec["release_sha256"],name)
            print(name,sha,"release match","report match" if sha==rec["report_source_sha256"] else "report differs",file=f)
        print("Separate file: inference_kernels.py",hashlib.sha256((root/"runtime/model/inference_kernels.py").read_bytes()).hexdigest(),file=f)
