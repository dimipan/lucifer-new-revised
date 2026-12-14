# LUCIFER

Code, data and results for *LUCIFER: A Typed Middleware Interface for Externalising Semantic Reasoning from Decision-Making*.

## Layout

| Path | Contents |
|---|---|
| `src/` | Environment, RL and planner clients, Grounding and Discovery services, experiment runners, unit tests |
| `grounding_benchmark/` | Grounding benchmark: report sets, ground truth, LLM extractor, NLP baselines, table script |
| `paper/` | Scripts for the paper's numbers and figures |
| `scripts/` | One entry point per stage |
| `results/` | Released outputs of stages 2 to 7 |
| `release_assets/` | Per-decision traces and per-seed checkpoints for stages 5 and 6 |

Stage outputs go to `outputs/` (set `OUT=` to change it).

## Requirements

- Linux, Python 3.10
- [Ollama](https://ollama.com) for stages 2, 3, 5 and 6

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # stages 1, 4, 7, 8
pip install -r requirements-llm.txt    # stages 2, 3, 5, 6
```

```bash
ollama pull nomic-embed-text
ollama pull gemma2:latest              # stages 5, 6
ollama pull qwen3:8b                   # stage 3
ollama pull qwen3 && ollama pull gemma3:27b && ollama pull gpt-oss && ollama pull qwen3:32b   # stage 2
```

## Stages

Run each stage from the repository root.

| Stage | Command | LLM | Approx. time | Output | Paper |
|---|---|---|---|---|---|
| 1. Unit tests | `scripts/01_tests.sh` | no | seconds | console | |
| 2. Grounding benchmark | `scripts/02_grounding_benchmark.sh` | 5 models | hours | `outputs/grounding_benchmark/` | Grounding accuracy table |
| 3. Grounding check | `scripts/03_grounding_check.sh` | `qwen3:8b` | minutes | `outputs/grounding_check/` | App. A, contract-object validation |
| 4. Signal sweep | `scripts/04_signal_sweep.sh` | no | minutes | `outputs/signal_sweep/` | App. B tables, Fig. 5 |
| 5. RL study | `scripts/05_rl_study.sh` | `gemma2:latest` | minutes without LLM, about 10 h per Gemma2 condition | `outputs/rl/` | Table III, Discovery-source table, Fig. 3 |
| 6. Planner study | `scripts/06_planner_study.sh` | `gemma2:latest` | seconds without LLM, 3 to 8 h per Gemma2 condition | `outputs/planner/` | Table III, Discovery-source table, Fig. 3 |
| 7. Sensitivity sweeps | `scripts/07_sensitivity.sh` | no | minutes | `outputs/sensitivity/` | Fig. 4 |
| 8. Numbers and figures | `scripts/08_paper.sh` | no | seconds | `outputs/paper/` | all of the above |

Times are for 20 CPU cores, and for Discovery on an NVIDIA RTX A2000 (about 1.1 s per Gemma2 call).

Stage 8 reads `results/` by default. After running stages 2 to 7, point it at the new outputs:

```bash
RESULTS=outputs scripts/08_paper.sh
```

### Stage details

**2. Grounding benchmark.** Each model processes 50 reports per regime (Standard, Messy, Advanced Messy) in the order fixed by `grounding_benchmark/sequences/`. Then the rule-based and FLAIR parsers process every report. Set `MODELS="gemma2 qwen3"` to run a subset.

**3. Grounding check.** Extracts the nine system-study reports with `qwen3:8b` and compares names, categories and resolved cells with `src/grounding_cache.json`.

**4. Signal sweep.** RL client with Baseline, +G-constraint, +G-prior, +G-pot, +G-full and the coupled client C1. Uses 40 seeds and 1000 episodes.

**5. RL study.** Conditions:

| Command in the script | Condition |
|---|---|
| `run_discovery.py R` | No Discovery: Baseline, +G-constraint, +G-full |
| `run_discovery.py B --advisor rule` | No-LLM elimination rule, with and without cross-episode memory |
| `run_discovery.py A --model gemma2:latest` | Protocol given |
| `run_discovery.py B --model gemma2:latest` | Feedback only, with and without cross-episode memory |

Every condition uses 40 seeds, 1000 episodes and three information types drawn per run. A finished seed is checkpointed, and rerunning the same command resumes. Each output folder holds a `manifest.json` with the options and the SHA-256 of the source files.

**6. Planner study.** The same conditions as stage 5, with 40 runs of 40 episodes (10 runs for the feedback-only condition without cross-episode memory).

**7. Sensitivity sweeps.** Simulated memoryless Discovery advisor with accuracy p, the planner's query budget b, and the RL route-prior weight. Uses 40 runs per point.

**8. Numbers and figures.** Writes:

| File | Content |
|---|---|
| `numbers.txt` | Values quoted in the paper |
| `fig_discovery.pdf` | Fig. 3 |
| `fig_sensitivity.pdf` | Fig. 4 |
| `fig_learning.pdf` | Fig. 5 |
| `grounding_table.csv` | Grounding accuracy table |

## Released results

`results/` holds the outputs behind the paper:

| Folder | Stage |
|---|---|
| `grounding_benchmark/` | 2 |
| `grounding_check/` | 3 |
| `signal_sweep/` | 4 |
| `rl/` | 5 |
| `planner/` | 6 |
| `sensitivity/` | 7 |

Per-decision traces and per-seed checkpoints for stages 5 and 6 are in `release_assets/full_gemma2_v53.zip` and `release_assets/planner_v53.zip`. Check them with `cd release_assets && sha256sum -c SHA256SUMS`.

Stages 1, 4 and 7, and the no-LLM conditions of stages 5 and 6 (R and rule), reproduce the files in `results/` exactly.

## Testbed configuration

| Setting | Value |
|---|---|
| Grid | 5 x 5, three hazard configurations, three report paraphrases each |
| Information types | three per run, drawn from 26 collection actions |
| RL client | tabular hierarchical Q-learning, alpha 0.1, gamma 0.99, 1000 episodes, 30-step cap |
| Planner client | A* navigation, 40 episodes per run, 100-step cap |
| Query budget | 10 per information location |
| Discovery | `gemma2:latest`, temperature 0.1, context 8192 |
| Grounding | `src/grounding_cache.json` (nine validated objects) |

## License

MIT. See `LICENSE`.
