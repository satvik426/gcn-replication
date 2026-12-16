# Replication report: Semi-Supervised Classification with Graph Convolutional Networks

Satvik Singh, December 2026

## 1. Goal

Kipf and Welling (ICLR 2017) proposed the graph convolutional network (GCN):
a neural network layer that updates each node from a normalised average of its
neighbours. On three citation networks it beat every earlier method while
training in seconds. I wanted to know three things:

1. Do the numbers in Table 2 and Table 3 of the paper reproduce with an
   independent implementation?
2. How much do they depend on the random initialisation?
3. When does using the graph help most? The paper tests only one label budget
   (20 labels per class), so I tested six.

## 2. Setup

**Data.** Cora, Citeseer and Pubmed, with the fixed split from Planetoid
(Yang et al., 2016): 20 labelled nodes per class for training, 500 for
validation and 1,000 for testing. The loader checks the sizes against the
paper's Table 1 in `tests/test_gcn.py`.

| Dataset | Nodes | Features | Classes | Training labels | Undirected edges in the files |
|---|---|---|---|---|---|
| Citeseer | 3,327 | 3,703 | 6 | 120 | 4,552 (+124 self-loops) |
| Cora | 2,708 | 1,433 | 7 | 140 | 5,278 |
| Pubmed | 19,717 | 500 | 3 | 60 | 44,324 (+3 self-loops) |

The paper lists 4,732, 5,429 and 44,338 edges. Those are exactly half the
number of neighbour entries in the raw files, which repeat some entries.
Counting each undirected edge once gives the numbers above. Node, feature and
class counts match exactly.

**Model.** Two graph convolution layers with 16 hidden units:
`Z = softmax(Â · ReLU(Â X W1) · W2)`, where `Â = D̃^-1/2 (A + I) D̃^-1/2`. For
Table 3, only the propagation matrix changes, as listed in `gcn/model.py`.

**Training.** These are the paper's settings, with details the paper leaves out
taken from the authors' code: Adam with learning rate 0.01, dropout 0.5 on the
input and hidden layer, an L2 penalty of 5e-4 on the first layer's weights,
Glorot initialisation, no bias, row-normalised features and at most 200 epochs.
Early stopping halts training once the validation loss is higher than its mean
over the previous 10 epochs. Test accuracy is taken from the model at the
moment training stops.

**Runs.** Each cell uses 100 random initialisations (seeds 0 to 99), the same
number the paper averages over. That is 2,100 training runs in total. All runs
were on a 4-core Intel Xeon cloud CPU at 2.3 GHz, one thread per run, with
PyTorch 2.15.

## 3. Results

### Table 2: GCN

| Dataset | Paper | Mean ± SD | Median | Mean minus paper | Median training time |
|---|---|---|---|---|---|
| Citeseer | 70.3 | 69.9 ± 7.2 | 70.9 | -0.4 | 2.4 s |
| Cora | 81.5 | 81.5 ± 0.7 | 81.5 | 0.0 | 1.4 s |
| Pubmed | 79.0 | 79.1 ± 0.3 | 79.0 | +0.1 | 17.5 s |

![Distribution of GCN accuracy over 100 runs](figures/gcn_accuracy_distribution.png)

The paper's training times (7 s, 4 s and 38 s) were measured on a GPU with
TensorFlow and are not directly comparable with these CPU times. Both show
the same thing: a full training run takes seconds.

### Table 3: propagation models

Accuracy in %, shown as paper / mine (mean ± SD over 100 runs).

| Propagation model | Citeseer | Cora | Pubmed |
|---|---|---|---|
| Chebyshev filter, K=3 | 69.8 / 70.0 ± 0.9 | 79.5 / 79.5 ± 1.4 | 74.4 / 74.6 ± 1.6 |
| Chebyshev filter, K=2 | 69.6 / 69.5 ± 1.1 | 81.2 / 81.4 ± 0.9 | 73.8 / 73.9 ± 2.2 |
| 1st-order model | 68.3 / 69.2 ± 7.6 | 80.0 / 80.1 ± 0.7 | 77.5 / 77.5 ± 0.8 |
| Single parameter | 69.3 / 69.6 ± 0.9 | 79.2 / 79.2 ± 0.6 | 77.4 / 77.4 ± 0.5 |
| **Renormalisation trick (GCN)** | **70.3 / 69.9 ± 7.2** | **81.5 / 81.5 ± 0.7** | **79.0 / 79.1 ± 0.3** |
| 1st-order term only | 68.7 / 68.2 ± 5.4 | 80.5 / 80.5 ± 0.6 | 77.8 / 77.8 ± 0.5 |
| Multi-layer perceptron | 46.5 / 43.2 ± 12.5 | 55.1 / 55.1 ± 3.9 | 71.4 / 71.2 ± 1.0 |

![Paper vs replication](figures/paper_vs_replication.png)

The average absolute gap over the 21 cells is 0.32 points, and the published
value is within one standard deviation of my mean in all 21. On Cora and Pubmed
most cells match to within 0.2 points. The ranking of models is the same as in
the paper, with one exception: on Citeseer, by mean, Chebyshev K=3 (70.0) is
0.1 above GCN (69.9). By median GCN is clearly first (70.9 against 69.9).

## 4. Early stopping

The large standard deviations on Citeseer (7.2 for GCN, 7.6 and 5.4 for two
other models) are not spread evenly. Nearly all runs land between 68% and 73%,
and a handful score 11% to 24%. Every one of those runs stopped between epochs
12 and 21.

The cause is the stopping rule. At the start of training the validation loss
barely moves for the first 10 to 20 epochs (see the Cora curve below). A small
upward wobble in that flat part is enough to make the latest loss higher than
the mean of the previous 10, and training ends before the model has learnt
anything. The MLP learns more slowly than the graph models, so it is hit
hardest: 60 of its 100 Citeseer runs stop before epoch 50.

![Training curves for GCN on Cora](figures/training_curves_cora.png)

To measure the effect, I re-ran the affected cells with the same 100 seeds and
one change: stopping is not allowed before epoch 50.

| Model | Dataset | Paper | Paper's stopping rule | No stopping before epoch 50 |
|---|---|---|---|---|
| GCN | Citeseer | 70.3 | 69.9 ± 7.2 (2 of 100 stopped early) | 70.9 ± 0.7 |
| 1st-order model | Citeseer | 68.3 | 69.2 ± 7.6 (2 of 100) | 70.2 ± 1.1 |
| 1st-order term only | Citeseer | 68.7 | 68.2 ± 5.4 (1 of 100) | 68.7 ± 0.9 |
| MLP | Citeseer | 46.5 | 43.2 ± 12.5 (60 of 100) | 50.9 ± 7.9 |
| MLP | Cora | 55.1 | 55.1 ± 3.9 (1 of 100) | 55.5 ± 1.5 |
| MLP | Pubmed | 71.4 | 71.2 ± 1.0 (0 of 100) | 71.2 ± 1.0 |

With the delay, the failed runs disappear and the standard deviations on
Citeseer fall from about 7 points to about 1. GCN on Citeseer becomes
70.9 ± 0.7, slightly above the paper's 70.3. The biggest change is the MLP on
Citeseer, which rises from 43.2% to 50.9%. That is 4.4 points above the
value in the paper (46.5%). My reading is that the paper's MLP number on
Citeseer is held down by the same early-stopping effect, so the gap between
GCN and the MLP there is somewhat smaller than Table 3 suggests. GCN still
wins by about 20 points, so the paper's conclusion does not change. Cells
with no early stops (Pubmed MLP) do not change at all, which is a useful
check that the delay only affects runs that stopped early.

The paper reports only means, so none of this is visible in its tables. It
matters most for baselines: a weak baseline makes the proposed model look
better than it is.

## 5. Extension: how many labels does the graph need?

The paper trains with 20 labels per class. I varied this from 1 to 50 and
compared GCN with the MLP, which uses the same features but ignores the graph.
For each budget I drew 10 random splits (500 validation and 1,000 test nodes
from the remaining nodes) and trained 3 initialisations on each, so each point
is the mean of 30 runs. For both models, stopping was not allowed before epoch
50, so the comparison is not distorted by the problem in section 4.

![GCN vs MLP as the number of labels changes](figures/label_efficiency.png)

| Labels per class | 1 | 2 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|---|
| Citeseer, GCN lead | +3.5 | +9.5 | +18.1 | **+26.3** | +15.9 | +9.2 |
| Cora, GCN lead | +15.0 | +26.0 | +35.1 | **+35.6** | +26.8 | +18.3 |
| Pubmed, GCN lead | +2.4 | +7.3 | +10.7 | **+11.1** | +8.6 | +5.7 |

On all three datasets, GCN's lead over the MLP is largest at 5 to 10 labels per
class and smaller at both ends.

- **With many labels**, the MLP has enough examples to learn the classes from
  the text features alone, so the graph adds less.
- **With one or two labels**, my interpretation is that a two-layer GCN only
  passes information two steps along the graph. With so few labelled nodes, the
  training signal reaches only a small part of the graph, so there is little
  for the graph to add. I have not tested this
  explanation directly; deeper models or label propagation would be the way to
  check it.

Pubmed shows the smallest lead throughout. It has only 3 classes and 500
features, and its MLP is already strong (71% at 20 labels per class).

## 6. Differences from the original

- **Framework.** PyTorch instead of TensorFlow 1. Sparse input features and
  sparse dropout are kept as in the original code.
- **Chebyshev filters.** I apply them with the Chebyshev recursion instead of
  building the polynomial matrices. On Pubmed the explicit third-order matrix
  has 7.8 million non-zeros. The two methods give the same output (checked in
  `tests/test_gcn.py`).
- **Early stopping.** The paper describes the rule as stopping when "the
  validation loss does not decrease for 10 consecutive epochs". The authors'
  code compares the latest loss with the mean of the previous 10. I followed
  the code, since that is what produced the published numbers.
- **Edge counts.** See section 2.

## 7. Limits

- I used the authors' code to settle details the paper does not give, so this
  is an independent implementation, not a fully independent reading of the
  paper.
- I did not replicate the NELL knowledge-graph result or the random-splits row
  of Table 2.
- The extension uses 30 runs per point instead of 100, and its explanation for
  the 1-label case is a hypothesis, not a tested result.

## 8. References

- T. N. Kipf and M. Welling. Semi-Supervised Classification with Graph
  Convolutional Networks. ICLR 2017. arXiv:1609.02907.
- Z. Yang, W. W. Cohen and R. Salakhutdinov. Revisiting Semi-Supervised
  Learning with Graph Embeddings. ICML 2016.
- Reference implementation: https://github.com/tkipf/gcn
