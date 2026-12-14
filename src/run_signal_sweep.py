"""Stage 4 entry point: the parallel grounding sweep (run_grounding_sweep_parallel.main).

run_grounding_sweep.run_one returns (rows, llm_calls, discovery_times); the parallel
runner unpacks (rows, llm_calls). This wrapper passes the first two values through and
leaves both modules unchanged, so their SHA-256 still match the stage 5 manifests.
"""
import run_grounding_sweep as g

_run_one = g.run_one


def run_one(*args, **kwargs):
    return _run_one(*args, **kwargs)[:2]


g.run_one = run_one

import run_grounding_sweep_parallel as p  # noqa: E402

if __name__ == "__main__":
    p.main()
