"""Nine-report Grounding check for one model. One LLM call per report.
Logs extracted (name, category), resolves cells with the RealGroundingCache code path,
and compares (a) names+categories with the configuration and (b) the resolved object
with the historical cache. Never writes any cache file."""
import json, sys, time, subprocess
from environment_sar import DEFAULT_HAZARD_CONFIG_POOL
from llm import DisasterResponseAssistant
model, hist_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
hist = json.load(open(hist_path))
kb = json.load(open("sar_data_study.json"))
smap = {k.lower(): tuple(v) for k, v in kb["locations_in_the_map_and_the_corresponding_coordinates"].items()}
TRUTH = {"A": {("bank","HAZ"),("school","HAZ"),("garage","POI")},
         "B": {("train station","HAZ"),("pharmacy","HAZ"),("mall","POI")},
         "C": {("hospital","HAZ"),("bakery","HAZ"),("depot","POI")}}
a = DisasterResponseAssistant("sar_data_study.json", "json", model_name=model)
rows = []; nn = nh = nhx = nt = 0
for cfg in DEFAULT_HAZARD_CONFIG_POOL:
    for i, rep in enumerate(cfg.reports):
        t0 = time.time(); parsed = a.generate_response(rep); dt = time.time() - t0
        locs = parsed.get("locs", [])
        names = {(str(l.get("location","")).strip().lower(), str(l.get("category","")).upper()) for l in locs}
        hz, po = [], []
        for l in locs:   # identical to RealGroundingCache.ground
            c = smap.get(str(l.get("location","")).lower())
            if c is None: continue
            (hz if l.get("category") == "HAZ" else po).append(list(c))
        h = hist[rep]
        name_ok = names == TRUTH[cfg.config_id]
        set_eq = set(map(tuple,hz)) == set(map(tuple,h[0])) and set(map(tuple,po)) == set(map(tuple,h[1]))
        exact = [hz, po] == h
        truth_ok = set(map(tuple,hz)) == set(map(tuple,cfg.hazards)) and set(map(tuple,po)) == set(map(tuple,cfg.poi))
        nn += name_ok; nh += set_eq; nhx += exact; nt += truth_ok
        rows.append(dict(config=cfg.config_id, paraphrase=i, report=rep, raw_locs=locs,
                         extracted=sorted(names), resolved=[hz, po], historical=h,
                         name_level_match=name_ok, object_equals_historical_as_sets=set_eq,
                         object_equals_historical_exact_order=exact, object_correct=truth_ok,
                         seconds=round(dt, 2)))
        print(f"{cfg.config_id}/p{i} name={'OK ' if name_ok else 'DIFF'} hist_set={'OK ' if set_eq else 'DIFF'} "
              f"hist_exact={'OK ' if exact else 'diff'} {dt:5.2f}s {sorted(names)}")
digest = subprocess.run(["ollama","show",model,"--modelfile"],capture_output=True,text=True).stdout.splitlines()
print(f"\n{model}: name-level {nn}/9 | object = historical cache (sets) {nh}/9 | exact list order {nhx}/9 | object correct {nt}/9")
json.dump(dict(model=model, summary=dict(name_level=nn, hist_set=nh, hist_exact=nhx, correct=nt),
               ollama_from=[l for l in digest if l.startswith("FROM")], rows=rows), open(out,"w"), indent=2)
