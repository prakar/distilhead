"""Consistency checks for the site data. Stdlib only. Run: python3 scripts/check_data.py [docs dir]"""
import json, sys
from pathlib import Path

docs = Path(sys.argv[1] if len(sys.argv) > 1 else "docs")
errs = []
data = json.loads((docs / "data.json").read_text())
meta = json.loads((docs / "meta.json").read_text())
cur = json.loads((docs / "curation.json").read_text())
dims = data["dims"]
ids = set()
sources = set()
for p in data["passages"]:
    if p["id"] in ids:
        errs.append(f"duplicate passage id {p['id']}")
    ids.add(p["id"])
    sources.add(p["source"])
    if set(p["verdicts"]) != set(dims):
        errs.append(f"{p['id']}: verdict concepts differ from dims")
    for k, v in p["verdicts"].items():
        if v["v"] not in ("affirms", "implicit", "reduces", "silent"):
            errs.append(f"{p['id']}.{k}: bad verdict {v['v']}")
        if v["v"] != "silent" and not v["q"]:
            errs.append(f"{p['id']}.{k}: non-silent verdict without a quote")
for s in sources - set(meta["works"]):
    errs.append(f"source {s} has no author/year in meta.json")
for x in cur["picks"]:
    if x["id"] not in ids:
        errs.append(f"curation pick {x['id']} not in data")
    if x["concept"] not in dims:
        errs.append(f"curation pick {x['id']}: unknown concept {x['concept']}")
for i in cur["untranslated"]:
    if i not in ids:
        errs.append(f"untranslated id {i} not in data")
for k in dims:
    if k not in cur["concept_gloss"]:
        errs.append(f"no gloss for concept {k}")
for name in ("data", "meta", "curation"):
    if not (docs / f"{name}.js").read_text().rstrip().endswith(";"):
        errs.append(f"{name}.js looks truncated")
if errs:
    print("\n".join(errs))
    sys.exit(1)
print(f"ok: {len(ids)} passages, {len(sources)} works, {len(cur['picks'])} curated picks")
