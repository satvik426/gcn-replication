# Replicating Graph Convolutional Networks (Kipf & Welling, ICLR 2017)

I re-implemented the GCN paper from scratch in PyTorch and re-ran its two main
experiments 100 times each on all three citation datasets. I then added one
experiment the paper does not have.

**Paper:** Thomas N. Kipf and Max Welling, *Semi-Supervised Classification with
Graph Convolutional Networks*, ICLR 2017. [arXiv:1609.02907](https://arxiv.org/abs/1609.02907)

## Result

The paper's numbers reproduce. Over all 21 cells of the paper's Table 3
(7 models x 3 datasets), my mean is on average 0.32 percentage points away
from the published value, and the published value is inside one standard
deviation of my mean in every cell.

| Dataset | Paper | This replication (mean ± SD, 100 runs) | Median |
|---|---|---|---|
| Citeseer | 70.3 | 69.9 ± 7.2 | 70.9 |
| Cora | 81.5 | 81.5 ± 0.7 | 81.5 |
| Pubmed | 79.0 | 79.1 ± 0.3 | 79.0 |

![Paper vs replication for all seven propagation models](figures/paper_vs_replication.png)

Full tables are in [results/tables.md](results/tables.md), and the write-up with
method, deviations and limits is in [REPORT.md](REPORT.md).

## What I found

1. **The main result holds.** GCN with the renormalisation trick is the best of
   the seven propagation models on Cora and Pubmed. On Citeseer it is best by
   median (70.9%), while by mean the Chebyshev K=3 model edges ahead by 0.1
   points because of the two failed runs described next.

2. **The early-stopping rule is fragile.** Citeseer's large standard deviation
   comes from 2 of the 100 runs. They stopped at epochs 16 and 18, while the
   validation loss was still flat at the start of training, and scored 17% and
   24%. The same rule stops 60 of the 100 MLP runs on Citeseer before epoch 50.
   The paper reports means only, so this does not show in its tables. When I
   do not allow stopping before epoch 50, GCN on Citeseer becomes
   70.9 ± 0.7, and the MLP baseline on Citeseer rises from 43.2% to 50.9%,
   above the paper's 46.5%. Details are in [REPORT.md](REPORT.md#4-early-stopping).

3. **The graph helps most when labels are scarce, but not when they are
   extremely scarce.** This is my extension. I varied the number of labelled
   nodes per class from 1 to 50 and compared GCN with an MLP that ignores the
   graph. GCN's lead peaks at 5 to 10 labels per class on all three datasets
   (up to +35.6 points on Cora) and shrinks at both ends.

![GCN vs MLP as the number of labels changes](figures/label_efficiency.png)

## Run it yourself

Python 3.10 or newer. A GPU is optional; everything here ran on CPU.

```bash
git clone https://github.com/satvik426/gcn-replication.git
cd gcn-replication
pip install -r requirements.txt

python -m gcn.train --dataset cora          # one run, about 2 seconds on CPU
python -m pytest tests                      # data and maths sanity checks
python scripts/run_experiments.py           # full sweep: 3 datasets x 7 models x 100 seeds
python scripts/label_efficiency.py          # the extension
python scripts/early_stopping_check.py      # the early-stopping check
python scripts/make_report.py               # tables and figures from the saved runs
```

The data (about 10 MB) downloads on first use from the
[Planetoid repository](https://github.com/kimiyoung/planetoid), and each file is
checked against a pinned SHA-256 hash. All raw results are committed as JSON
lines in [results/](results/), so the tables and figures can be rebuilt without
retraining.

On a 4-core cloud CPU, with one thread per run, the full 2,100-run sweep is
about 3.3 CPU-hours (under an hour with 4 workers).

## Repository layout

```
gcn/data.py                  loads Cora, Citeseer and Pubmed with the paper's split
gcn/model.py                 the GCN and the six other propagation models from Table 3
gcn/train.py                 training loop with the paper's settings
scripts/                     experiment sweeps and report generation
results/                     every run as one JSON line, plus summary tables
figures/                     plots used here and in REPORT.md
tests/                       checks on the data split and the propagation matrices
```

## Credits

The method and the published numbers are from Kipf and Welling (2017). The
datasets and the train, validation and test split are from Yang, Cohen and
Salakhutdinov (2016), *Revisiting Semi-Supervised Learning with Graph
Embeddings*. I used the authors' TensorFlow code,
[tkipf/gcn](https://github.com/tkipf/gcn), to check details the paper leaves
out, such as the exact early-stopping rule. This repository does not copy code
from it.

Licensed under MIT. Satvik Singh, [github.com/satvik426](https://github.com/satvik426)
