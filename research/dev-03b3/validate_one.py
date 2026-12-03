import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import experiment as e
model=sys.argv[1]
if model.startswith("reservoir_"): grid=[.08,.12,.18]
elif model in ("tabular_bandit","linear_policy"): grid=[.05,.1,.2]
else: grid=[.0015,.003,.006]
rows=[]
for lr in grid:
    r=e.run(list(range(180,185)),[model],{model:lr},label="validation")
    rows.extend(r["rows"])
out={"model":model,"grid":grid,"seeds":list(range(180,185)),"rows":rows}
(Path(__file__).parent/f"val_{model}.json").write_text(json.dumps(out,separators=(",",":")),encoding="utf-8")
scores=[]
for lr in grid:
    rr=[x for x in rows if x["lr"]==lr]
    scores.append((sum(x["balance_greedy"] for x in rr)/len(rr),lr))
chosen=max(scores)[1]
(Path(__file__).parent/f"chosen_{model}.json").write_text(json.dumps({"model":model,"lr":chosen,"scores":scores},indent=2),encoding="utf-8")
print("chosen",chosen,"scores",scores)
