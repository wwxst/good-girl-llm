import json, sys
from pathlib import Path
from experiment import run, summarize

name = sys.argv[1]
seeds = [int(x) for x in sys.argv[2:]]
result = run(seeds)
base = Path(__file__).parent
(base / f"results_{name}.json").write_text(
    json.dumps(result, separators=(",", ":")), encoding="utf-8"
)
(base / f"summary_{name}.json").write_text(
    json.dumps(summarize(result), indent=2), encoding="utf-8"
)
print(name, "seeds", seeds, "rows", len(result["rows"]),
      "seconds", round(result["seconds"], 2),
      "interactions", result["config"]["total_training_interactions"])
for row in summarize(result):
    print(row)
