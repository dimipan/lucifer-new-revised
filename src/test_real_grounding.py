"""Plumbing test for RealGroundingCache using a structure-identical mocked
LLM (same {"locs":[{"location","category"}]} output as the real extractor).
Verifies: name->coordinate resolution via the study semantic map, per-string
caching (9 calls / 9 hits), correctness flagging against ground truth, and
detection of mis-classifications. Run the real path with use_real_llm=True
(requires ollama)."""
import json
import unittest
import environment_sar as E


class MockAssistant:
    def __init__(self, corrupt=False):
        self.corrupt = corrupt

    def generate_response(self, text):
        t = text.lower()
        locs = []
        for name in ["bank", "school", "garage", "train station", "pharmacy",
                     "mall", "hospital", "bakery", "depot"]:
            if name in t:
                cat = "POI" if name in ("garage", "mall", "depot") else "HAZ"
                if self.corrupt:
                    cat = "POI"
                locs.append({"location": name, "category": cat})
        return {"locs": locs}


def make_cache(assistant):
    g = E.RealGroundingCache.__new__(E.RealGroundingCache)
    kb = json.load(open("sar_data_study.json"))
    pool = E.DEFAULT_HAZARD_CONFIG_POOL
    g.by_truth = {c.config_id: c for c in pool}
    g.report_to_id = {r: c.config_id for c in pool for r in c.reports}
    g.semantic_map = {k.lower(): tuple(v) for k, v in
                      kb["locations_in_the_map_and_the_corresponding_coordinates"].items()}
    g.assistant = assistant
    g.cache_path, g.cache, g.llm_calls, g.cache_hits = None, {}, 0, 0
    return g, pool


class TestRealGroundingPlumbing(unittest.TestCase):
    def test_paraphrases_ground_to_truth(self):
        g, pool = make_cache(MockAssistant())
        self.assertTrue(all(g.ground(r)[1] for c in pool for r in c.reports))

    def test_caching(self):
        g, pool = make_cache(MockAssistant())
        for _ in range(2):
            for c in pool:
                for r in c.reports:
                    g.ground(r)
        self.assertEqual((g.llm_calls, g.cache_hits), (9, 9))

    def test_misclassification_flagged(self):
        g, pool = make_cache(MockAssistant(corrupt=True))
        _, correct = g.ground(pool[0].reports[0])
        self.assertFalse(correct)


if __name__ == "__main__":
    unittest.main()
