import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import experiment as e
start,end=int(sys.argv[1]),int(sys.argv[2]); group=sys.argv[3]
groups={"reservoir":["reservoir_global","reservoir_local","reservoir_rewire","reservoir_plastic_rewire","tabular_bandit"],
        "rnn":["rnn_bptt"],"gru":["gru_bptt"],"replay":["gru_replay"],"linear":["linear_policy"]}
models=groups[group]; lrs={}
for m in models:
    cfg=json.loads((Path(__file__).parent/f"chosen_{m}.json").read_text())
    lrs[m]=cfg.get("chosen_lr",cfg.get("lr"))
r=e.run(list(range(start,end+1)),models,lrs,label="independent_test")
out=Path(__file__).parent/f"test_{group}_{start}_{end}.json"
out.write_text(json.dumps(r,separators=(",",":")),encoding="utf-8")
print("saved",out.name,"seconds",round(r["seconds"],2),"interactions",r["config"]["interactions"])
for x in e.summarize(r): print(x)
