import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import experiment as e
model=sys.argv[1]; lr=float(sys.argv[2])
r=e.run(list(range(180,185)),[model],{model:lr},label="validation")
out=Path(__file__).parent/f"val_{model}_{lr}.json"
out.write_text(json.dumps(r,separators=(",",":")),encoding="utf-8")
print("done",model,lr,"seconds",round(r["seconds"],2))
for x in e.summarize(r): print(x)
