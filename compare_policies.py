import json
from pathlib import Path
from zipfile import ZipFile

for day in sorted(Path("train").glob("train-*.zip"))[:8]:
    with ZipFile(day) as z:
        for pol in ["random", "maker", "momentum", "context"]:
            base = [p for p in z.namelist() if p.endswith(f"/{pol}/result.json")][0]
            r = json.loads(z.read(base))
            meta = json.loads(z.read(base.replace("result.json", "meta.json")))
            pnl = (r["final_kopecks"] - meta["capital_kopecks"]) / 100
            print(f"{day.name} {pol:9s} {pnl:+8.2f} RUR fees={r['fees_kopecks']/100:.2f}")
    print()
