"""Extension beyond the paper: how does GCN's advantage over a graph-blind MLP
change as the number of labelled nodes shrinks?

For each labels-per-class budget we draw 10 random splits (500 validation and
1,000 test nodes from the remaining nodes) and train 3 random initialisations
on each, with the paper's hyperparameters. One change, applied to both models:
early stopping may not trigger before epoch 50. Under the paper's rule the MLP
sometimes stops at epoch ~20 while its validation loss is still flat, which
would make the GCN-vs-MLP gap look bigger than it really is.

    python scripts/label_efficiency.py
"""
import json
import statistics as st
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BUDGETS = [1, 2, 5, 10, 20, 50]
DATASETS = ["citeseer", "cora", "pubmed"]
MODELS = ["renorm", "mlp"]
SPLITS, INITS = 10, 3
OUT = ROOT / "results" / "label_efficiency.jsonl"


def _job(args):
    import torch
    torch.set_num_threads(1)
    from gcn.train import Config, random_split, run
    d, m, k, split_seed, seed = args
    r = run(d, m, seed, cfg=Config(min_epochs=50), split=random_split(d, k, split_seed))
    r.update(labels_per_class=k, split_seed=split_seed)
    return r


def main():
    jobs = [(d, m, k, sp, s) for d in DATASETS for k in BUDGETS for m in MODELS
            for sp in range(SPLITS) for s in range(INITS)]
    with ProcessPoolExecutor(4) as pool, OUT.open("w") as f:
        for i, r in enumerate(pool.map(_job, jobs, chunksize=5), 1):
            f.write(json.dumps(r) + "\n")
            if i % 100 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    rows = [json.loads(l) for l in OUT.read_text().splitlines()]
    print("dataset  labels/class   GCN    MLP    gap")
    for d in DATASETS:
        for k in BUDGETS:
            acc = {m: [100 * r["test_acc"] for r in rows
                       if r["dataset"] == d and r["model"] == m and r["labels_per_class"] == k] for m in MODELS}
            g, p = st.mean(acc["renorm"]), st.mean(acc["mlp"])
            print(f"{d:9s} {k:5d}        {g:5.1f}  {p:5.1f}  {g - p:+5.1f}")


if __name__ == "__main__":
    main()
