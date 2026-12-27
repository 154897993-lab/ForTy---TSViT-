import json,zipfile
from pathlib import Path
p=Path("winter_spring_ablation")
if not (p/"receipt.json").exists():
 print(Path("winter_spring_ablation.log").read_text().splitlines()[-8:])
 raise SystemExit(0)
with zipfile.ZipFile(p/"results.zip") as z:
 s=json.loads(z.read("summary.json"))
 prov=json.loads(z.read("provenance.json"))
for cohort,v in s.items():
 print(cohort,{key:x for key,x in v.items() if key!="scenarios"})
v=s["all"]["scenarios"]
for name,x in v.items():
 print(name,[round(q,3) for q in x["mean_delta_pp"][1]],[round(q,3) for q in x["dual_median_delta_pp"]],
 len(x["dual_sites_f1_plus5"]),len(x["dual_sites_f1_minus5"]),len(x["dual_sites_recall_plus5"]),x["dual_rescue_sites"])
print("MAX_BASELINE_DIFF",max(x["official_max_delta_pp"] for x in prov.values()))
print("RECEIPT",(p/"receipt.json").read_text())
