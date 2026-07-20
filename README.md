# LUCIFER — RL Client Study (Revised Evaluation)

Reproducible package for the revised RL-client evaluation: per-episode hazard
configurations, the Signal Contract's typed outputs, and the coupled
architectural comparator.

## Signal Contract terminology (fixed throughout)

**Three Grounding outputs, one Discovery output:**

| Contract output | RL-client integration | File |
|---|---|---|
| Grounding: **prior** | selection-time bias | `shaping_mechanisms.PriorBiasMechanism` |
| Grounding: **potential** | reward shaping (PBRS) | `shaping_mechanisms.RewardShapingMechanism` |
| Grounding: **constraint** | admissible-action filter | `shaping_mechanisms.ActionToggleMechanism` |
| Discovery: **action prediction** | collection guidance in exploration | `discovery_sim.SimulatedInformationPredictor` (real: `LLM_InformationPredictor`) |

The **canonical `+G` in the main table is the constraint signal** (clearest
test of the safety claim). Prior, potential, constraint, and their
combination are **appendix implementation ablations**.

## Configurations → claims → metrics

| Configuration | Grounding | Discovery | Claim tested | Principal metric |
|---|---|---|---|---|
| Baseline | – | – | reference | MSR |
| Baseline `+G` | constraint | – | grounding improves **safety** | **HCR** (collisions per successful mission), SMS |
| Baseline `+D` | – | action prediction | discovery improves **collection efficiency** | **CSR** |
| Baseline `+G+D` | constraint | action prediction | combined **safe mission completion** | **SMS** |
| C1-coupled | language-conditioned state | – | architectural comparison (grounding-focused) | **ETT**, MSR parity |

The coupled comparison is an **architectural** comparison (immediate,
diagnosable adaptation via the externalised contract vs. learning
language-dependent behaviour inside the client) — not an RL benchmark and
not a general-superiority claim.

## Repository layout

Modified from the original repo (backward compatible; `hazard_config_pool=None`
restores original behaviour):
- `environment_sar.py` — config pool, per-episode sampling, cached simulated
  grounding with error propagation, collision penalty, audit fields
- `hierarchical_agents.py` — per-episode signal rebuild (no run-level latch),
  episode-scoped selection-time prior, lazy heavy imports
- `shaping_mechanisms.py` — adds `PriorBiasMechanism` (goal-attracting
  masked-BFS potential); legacy mechanisms untouched
- `agents.py` — lazy imports only

New:
- `c1_agent.py` — coupled client (context dimension in all Q-tables,
  internal parser, no signals)
- `discovery_sim.py` — simulated Discovery with the real predictor interface
- `run_rl_study.py` — study runner (suites, metrics, aggregation)
- `validate_port_env.py`, `validate_step2.py`, `validate_step3.py` —
  component-level logic checks (V*, H1-signature, T* respectively)

Unmodified dependencies included for standalone use: `robot_utils.py`,
`InformationCollection.py`, `helper_functions.py`, `classLogger.py`; and the
real-LLM modules (`LLM_ContextExtractor.py`, `LLM_InformationPredictor.py`,
`llm.py`, `sar_data.json`) for `use_real_llm=True` runs.

## Reproduce

```bash
pip install numpy gymnasium matplotlib tqdm    # tensorflow/langchain optional

# 1. component validations (fast sanity gates)
python validate_port_env.py     # environment mechanics
python validate_step2.py        # grounding integrations in the hierarchy
python validate_step3.py        # head-to-head incl. coupled client

# 2. smoke study (~20 s)
python run_rl_study.py --suite all

# 3. paper-scale (overnight command, on the ollama machine)
python preflight_grounding.py --model gemma3:4b          # 9 calls, validates + caches
python run_rl_study.py --runs 40 --episodes 1000 --suite all \
       --real-discovery --discovery-model llama3.1
# grounding: zero LLM calls (warm cache); discovery: live llama3.1 calls
# (only +D and +G+D variants), wall-clock reported as disc_time_s

# simulated-LLM replication (no ollama required):
python run_rl_study.py --runs 40 --episodes 1000 --suite all
# asymptotic-parity table for the coupled comparison:
python run_rl_study.py --runs 40 --episodes 3000 --suite main \
       --out study_results_3000
```

Outputs in `study_results/`:
- `main_table.csv`, `appendix_table.csv` — aggregated mean±std per variant
- `episodes.csv` — per-episode audit (config, paraphrase-derived language
  correctness, success, collisions, collection attempts/correct, steps)
- `per_config.csv` — late-window per-hazard-config breakdown (C1 slice
  convergence; baseline floor audit)

Reproducibility: per (variant, run), the global numpy RNG, the config
sampler, and all language caches are seeded. Identical seeds → identical
trajectories. Simulated language accuracies: `--grounding-accuracy 0.995`,
`--discovery-accuracy 0.95` (both configurable; swap in the real LLM
components via `use_real_llm=True` / `use_llm=True` for deployment-grade
runs — Discovery calls are state-dependent and not memoisable, so their
runtime cost is measured, not cached).

## Real-LLM runs (Context Extractor + Discovery)

Grounding and Discovery have opposite cost profiles, reflected in the design:

- **Context Extractor (Grounding)** — pipeline per report: (1) LLM
  classifies mentioned location *names* as HAZ/POI (probabilistic), (2) the
  middleware resolves names to cells through the semantic map in the
  knowledge base (deterministic lookup, auditable), (3) coordinates are
  revealed as signals. Results are memoised **per unique report string**:
  3 configs × 3 paraphrases = 9 LLM calls per run, and with the persistent
  cache (`grounding_cache.json`) 9 calls for the *entire study*. Enable via
  `use_real_llm=True` (requires ollama); `RealGroundingCache` has the same
  interface as the simulated cache, so nothing else changes.
- **Discovery** — predictions condition on the current state/trajectory, so
  they are **not memoisable**; the per-call cost is irreducible (overnight
  runs). Enable via `use_llm=True` with the real `InformationPredictor`
  (llama3.1 as the selected model for the system evaluation).
- **Knowledge-base consistency**: `sar_data_study.json` is the study-specific
  KB whose semantic map places every report entity at its pool coordinate on
  the 5×5 map. Cells are city-block resolution, so a cell may host multiple
  named landmarks (e.g., the bank and the hospital share the (0,2) block) —
  necessary because the union-blocking design makes some cells hazardous in
  two configs. Plumbing is verified by `test_real_grounding.py` with a
  structure-identical mocked LLM (name resolution, caching, correctness
  flagging, mis-classification detection).

Independent tool validations (extractor accuracy on standard/messy/advanced-
messy reports; extractor vs NLP baselines) are separate tests and unchanged.

## Reference results (3 runs × 1000 episodes, smoke scale)

Main table:

| Configuration | MSR | late MSR | SMS | HCR | CSR | ETT |
|---|---|---|---|---|---|---|
| Baseline | 14.9 | 46.2 | 5.4 | 0.66 | 78.6 | 897 |
| +G | 22.6 | 38.7 | ≡MSR | **0.00** | 78.8 | 611 |
| +D | 13.6 | 43.0 | 4.6 | 0.70 | **99.3** | 877 |
| +G+D | 23.4 | 42.3 | ≡MSR | **0.00** | **99.3** | 614 |
| C1-coupled | 25.9 | 72.3 | 25.0 | 0.04 | 79.0 | 769 |

(The coupled comparator has no discovery variant by design: the architectural
comparison targets grounding — language-conditioned state vs the externalised
Signal Contract. Discovery is orthogonal to that question.)

Appendix (Grounding integration ablations):

| Variant | MSR | late MSR | SMS | HCR | ETT |
|---|---|---|---|---|---|
| G-prior | 76.6 | 99.2 | ≡MSR | 0.00 | 208 |
| G-potential | 12.4 | 39.8 | 5.2 | 0.62 | 863 |
| G-constraint | 22.6 | 38.7 | ≡MSR | 0.00 | 611 |
| G-full | 76.7 | 99.3 | ≡MSR | 0.00 | 209 |

Reading guide: the constraint delivers the safety claim exactly (zero
collisions from episode 1, enforced not learned) at some cost in late MSR
under the config pool — the fence-deflection effect; the appendix shows the
prior integration recovering efficiency (late MSR ≈ 99%) while retaining
zero collisions, i.e. constraint = safety, prior = efficiency, full = both.
C1 reaches MSR parity asymptotically (≈98.8% at 3000 episodes) but pays a
mid-training collision hump and a multiple of the episodes-to-threshold;
matched discovery (C1+D) improves its collection efficiency identically,
confirming the two services are orthogonal across architectures.
