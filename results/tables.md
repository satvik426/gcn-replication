## Table 2: GCN on the Planetoid splits (100 random initialisations)

| Dataset | Paper | Mean ± SD | Median | Difference (mean) | Runs stopped before epoch 50 | Median train time |
|---|---|---|---|---|---|---|
| Citeseer | 70.3 | 69.9 ± 7.2 | 70.9 | -0.4 | 2 | 2.4 s |
| Cora | 81.5 | 81.5 ± 0.7 | 81.5 | -0.0 | 0 | 1.4 s |
| Pubmed | 79.0 | 79.1 ± 0.3 | 79.0 | +0.1 | 0 | 17.5 s |

## Table 3: propagation models (accuracy %, paper / mine, mean ± SD)

| Propagation model | Citeseer | Cora | Pubmed |
|---|---|---|---|
| Chebyshev filter, K=3 | 69.8 / 70.0 ± 0.9 | 79.5 / 79.5 ± 1.4 | 74.4 / 74.6 ± 1.6 |
| Chebyshev filter, K=2 | 69.6 / 69.5 ± 1.1 | 81.2 / 81.4 ± 0.9 | 73.8 / 73.9 ± 2.2 |
| 1st-order model | 68.3 / 69.2 ± 7.6 | 80.0 / 80.1 ± 0.7 | 77.5 / 77.5 ± 0.8 |
| Single parameter | 69.3 / 69.6 ± 0.9 | 79.2 / 79.2 ± 0.6 | 77.4 / 77.4 ± 0.5 |
| Renormalisation trick (GCN) | 70.3 / 69.9 ± 7.2 | 81.5 / 81.5 ± 0.7 | 79.0 / 79.1 ± 0.3 |
| 1st-order term only | 68.7 / 68.2 ± 5.4 | 80.5 / 80.5 ± 0.6 | 77.8 / 77.8 ± 0.5 |
| Multi-layer perceptron | 46.5 / 43.2 ± 12.5 | 55.1 / 55.1 ± 3.9 | 71.4 / 71.2 ± 1.0 |

The paper's number lies within one standard deviation of my mean in 21 of 21 cells. The average absolute gap is 0.32 percentage points.

## Early-stopping check (same 100 seeds, stopping not allowed before epoch 50)

| Model | Dataset | Paper | Paper's stopping rule | Stopping after epoch 50 or later |
|---|---|---|---|---|
| Multi-layer perceptron | Citeseer | 46.5 | 43.2 ± 12.5 (60 stopped before epoch 50) | 50.9 ± 7.9 |
| Multi-layer perceptron | Cora | 55.1 | 55.1 ± 3.9 (1 stopped before epoch 50) | 55.5 ± 1.5 |
| Multi-layer perceptron | Pubmed | 71.4 | 71.2 ± 1.0 (0 stopped before epoch 50) | 71.2 ± 1.0 |
| Renormalisation trick (GCN) | Citeseer | 70.3 | 69.9 ± 7.2 (2 stopped before epoch 50) | 70.9 ± 0.7 |
| 1st-order model | Citeseer | 68.3 | 69.2 ± 7.6 (2 stopped before epoch 50) | 70.2 ± 1.1 |
| 1st-order term only | Citeseer | 68.7 | 68.2 ± 5.4 (1 stopped before epoch 50) | 68.7 ± 0.9 |

## Extension: accuracy against labels per class (10 random splits x 3 initialisations)

| Dataset | Labels per class | GCN | MLP | GCN lead |
|---|---|---|---|---|
| Citeseer | 1 | 29.8 ± 7.7 | 26.3 ± 4.6 | +3.5 |
| Citeseer | 2 | 34.5 ± 11.4 | 25.1 ± 5.3 | +9.5 |
| Citeseer | 5 | 50.9 ± 12.5 | 32.8 ± 6.4 | +18.1 |
| Citeseer | 10 | 64.6 ± 5.6 | 38.3 ± 8.9 | +26.3 |
| Citeseer | 20 | 69.0 ± 2.1 | 53.1 ± 5.9 | +15.9 |
| Citeseer | 50 | 71.8 ± 1.4 | 62.6 ± 2.5 | +9.2 |
| Cora | 1 | 37.1 ± 12.4 | 22.2 ± 6.4 | +15.0 |
| Cora | 2 | 52.4 ± 12.9 | 26.4 ± 7.7 | +26.0 |
| Cora | 5 | 67.2 ± 6.1 | 32.1 ± 9.8 | +35.1 |
| Cora | 10 | 75.2 ± 2.5 | 39.7 ± 11.2 | +35.6 |
| Cora | 20 | 79.5 ± 1.4 | 52.7 ± 6.6 | +26.8 |
| Cora | 50 | 82.9 ± 1.5 | 64.6 ± 2.5 | +18.3 |
| Pubmed | 1 | 51.7 ± 10.1 | 49.4 ± 5.0 | +2.4 |
| Pubmed | 2 | 56.6 ± 6.5 | 49.4 ± 6.8 | +7.3 |
| Pubmed | 5 | 70.2 ± 3.0 | 59.5 ± 4.3 | +10.7 |
| Pubmed | 10 | 73.6 ± 2.7 | 62.5 ± 5.0 | +11.1 |
| Pubmed | 20 | 77.7 ± 2.5 | 69.2 ± 2.4 | +8.6 |
| Pubmed | 50 | 80.7 ± 1.3 | 75.0 ± 1.3 | +5.7 |
