"""
PRE-FLIGHT GROUNDING CHECK -- run this BEFORE the overnight study.

Grounds every paraphrase in DEFAULT_HAZARD_CONFIG_POOL (3 configs x 3
paraphrases = 9 texts) through the real Context Extractor, validates each
result against the pool's ground-truth coordinates, and writes the
persistent cache (grounding_cache.json). Training with use_real_llm=True
then consumes this cache directly and never calls ollama again.

For each report it prints: true config, LLM classification -> resolved
coordinates, correct/INCORRECT with a diff, and call latency. On any
mismatch it exits non-zero so you can fix the prompt / knowledge base
(sar_data_study.json) before committing the night to a run that would
silently ground to wrong cells.

Usage:
  python preflight_grounding.py                 # real LLM (requires ollama)
  python preflight_grounding.py --model llama3.1
  python preflight_grounding.py --mock          # plumbing check without ollama
"""

import argparse, json, os, sys, time
from environment_sar import (DEFAULT_HAZARD_CONFIG_POOL, RealGroundingCache)

CACHE_PATH = "grounding_cache.json"


class MockAssistant:
    """Structure-identical stand-in for CI / plumbing checks."""
    def generate_response(self, text):
        t = text.lower()
        locs = []
        for name in ["bank", "school", "garage", "train station", "pharmacy",
                     "mall", "hospital", "bakery", "depot"]:
            if name in t:
                cat = "POI" if name in ("garage", "mall", "depot") else "HAZ"
                locs.append({"location": name, "category": cat})
        return {"locs": locs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemma2")
    ap.add_argument("--kb", default="sar_data_study.json")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--fresh", action="store_true",
                    help="ignore any existing cache and re-call the LLM")
    args = ap.parse_args()

    if args.fresh and os.path.exists(CACHE_PATH):
        os.remove(CACHE_PATH)

    g = RealGroundingCache(DEFAULT_HAZARD_CONFIG_POOL, data_path=args.kb,
                           cache_path=CACHE_PATH, model_name=args.model)
    if args.mock:
        g.assistant = MockAssistant()

    n_ok, n_total = 0, 0
    for cfg in DEFAULT_HAZARD_CONFIG_POOL:
        truth_h = set(map(tuple, cfg.hazards))
        truth_p = set(map(tuple, cfg.poi))
        print(f"\nConfig {cfg.config_id}  (truth: HAZ {sorted(truth_h)}  "
              f"POI {sorted(truth_p)})")
        for i, rep in enumerate(cfg.reports):
            n_total += 1
            cached = rep in g.cache
            t0 = time.time()
            grounded, correct = g.ground(rep)
            dt = time.time() - t0
            got_h = set(map(tuple, grounded.hazards))
            got_p = set(map(tuple, grounded.poi))
            tag = "cached" if cached else f"LLM {dt:.2f}s"
            if correct:
                n_ok += 1
                print(f"  [OK]        p{i} ({tag}): \"{rep[:48]}...\"")
            else:
                print(f"  [INCORRECT] p{i} ({tag}): \"{rep[:48]}...\"")
                if got_h != truth_h:
                    print(f"     HAZ  got {sorted(got_h)}  "
                          f"missing {sorted(truth_h - got_h)}  "
                          f"extra {sorted(got_h - truth_h)}")
                if got_p != truth_p:
                    print(f"     POI  got {sorted(got_p)}  "
                          f"missing {sorted(truth_p - got_p)}  "
                          f"extra {sorted(got_p - truth_p)}")

    print(f"\n{n_ok}/{n_total} paraphrases ground correctly | "
          f"LLM calls this session: {g.llm_calls} | cache: {CACHE_PATH}")
    if n_ok == n_total:
        print("READY: training with use_real_llm=True will consume this cache "
              "with ZERO further LLM calls.")
        sys.exit(0)
    print("NOT READY: fix the prompt or the semantic map in the KB, then "
          "re-run with --fresh. Do NOT start the overnight study.")
    sys.exit(1)


if __name__ == "__main__":
    main()
