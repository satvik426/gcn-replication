"""Check how much the early-stopping rule changes the weaker results.

Under the paper's rule (stop once validation loss is above its mean over the
previous 10 epochs) some runs stop around epoch 20 while the loss is still
flat. This re-runs the affected cells with one change: stopping may not
trigger before epoch 50. Everything else is identical, same 100 seeds.

    python scripts/early_stopping_check.py
"""
import json
import statistics as st
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CELLS = [("citeseer", "mlp"), ("cora", "mlp"), ("pubmed", "mlp"), ("citeseer", "renorm"),
         ("citeseer", "first_order"), ("citeseer", "first_only")]
OUT = ROOT / "results" / "early_stopping_check.jsonl"


def _job(args):
    import torch
    torch.set_num_threads(1)
    from gcn.train import Config, run
    return run(*args, cfg=Config(min_epochs=50))


def main():
    jobs = [(d, m, s) for d, m in CELLS for s in range(100)]
    with ProcessPoolExecutor(4) as pool, OUT.open("w") as f:
        for r in pool.map(_job, jobs, chunksize=10):
            f.write(json.dumps(r) + "\n")
    rows = [json.loads(l) for l in OUT.read_text().splitlines()]
    for d, m in CELLS:
        a = [100 * r["test_acc"] for r in rows if r["dataset"] == d and r["model"] == m]
        print(f"{d:9s} {m:12s} {st.mean(a):5.1f} ± {st.stdev(a):.1f}  (min {min(a):.1f})")


if __name__ == "__main__":
    main()
