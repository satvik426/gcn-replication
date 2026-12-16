"""Run every (dataset, propagation model, seed) combination and save the results.

    python scripts/run_experiments.py                 # full sweep: 3 datasets x 7 models x 100 seeds
    python scripts/run_experiments.py --models renorm # only the GCN rows of Table 2

Results are appended to results/runs.jsonl, one JSON object per run, so an
interrupted sweep can be resumed: finished runs are skipped.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gcn.model import PROPAGATION_MODELS  # noqa: E402

OUT = ROOT / "results" / "runs.jsonl"


def _job(args):
    import torch
    torch.set_num_threads(1)
    from gcn.train import run
    return run(*args)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["cora", "citeseer", "pubmed"])
    p.add_argument("--models", nargs="+", default=list(PROPAGATION_MODELS))
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()

    done = set()
    if OUT.exists():
        for line in OUT.read_text().splitlines():
            r = json.loads(line)
            done.add((r["dataset"], r["model"], r["seed"]))
    jobs = [(d, m, s) for d in a.datasets for m in a.models for s in range(a.runs) if (d, m, s) not in done]
    print(f"{len(jobs)} runs to do ({len(done)} already in {OUT.name})")
    OUT.parent.mkdir(exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool, OUT.open("a") as f:
        for i, r in enumerate(pool.map(_job, jobs, chunksize=4), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 50 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} {r['dataset']} {r['model']} {100 * r['test_acc']:.1f}%", flush=True)


if __name__ == "__main__":
    main()
