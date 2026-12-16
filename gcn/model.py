"""Graph convolutional network (Kipf & Welling, 2017) and the propagation
models compared in Table 3 of the paper.

Every model is the same two-layer network:

    Z = softmax( sum_k S_k * ReLU( sum_k S_k X W1_k ) W2_k )

and only the list of "support" matrices S_k changes:

    renorm      [D~^-1/2 (A + I) D~^-1/2]        the GCN of the paper
    first_only  [D^-1/2 A D^-1/2]
    single      [I + D^-1/2 A D^-1/2]
    first_order [I, D^-1/2 A D^-1/2]             separate weights per support
    cheb2       [T0(L~), T1(L~), T2(L~)]          Chebyshev filter, K=2
    cheb3       [T0(L~), ..., T3(L~)]             Chebyshev filter, K=3
    mlp         [I]                               ignores the graph
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.linalg import eigsh
from torch import nn

PROPAGATION_MODELS = ("cheb3", "cheb2", "first_order", "single", "renorm", "first_only", "mlp")


def _sym_norm(adj: sp.spmatrix) -> sp.csr_matrix:
    """D^-1/2 A D^-1/2, with zero rows for isolated nodes."""
    deg = np.asarray(adj.sum(1)).ravel()
    with np.errstate(divide="ignore"):
        d = np.power(deg, -0.5)
    d[np.isinf(d)] = 0.0
    D = sp.diags(d)
    return (D @ adj @ D).tocsr()


def scaled_laplacian(adj: sp.spmatrix) -> sp.csr_matrix:
    """L~ = 2 L / lambda_max - I, with L = I - D^-1/2 A D^-1/2."""
    n = adj.shape[0]
    lap = sp.eye(n) - _sym_norm(adj)
    lmax = eigsh(lap, 1, which="LM", return_eigenvectors=False)[0]
    return ((2.0 / lmax) * lap - sp.eye(n)).tocsr()


def _chebyshev(adj: sp.spmatrix, k: int) -> list[sp.csr_matrix]:
    """Explicit T_0(L~) ... T_k(L~). Used in tests; training applies the same
    polynomials with the recursion in ChebBasis, which avoids building the
    dense-ish T_3 (7.8M non-zeros on Pubmed)."""
    n = adj.shape[0]
    scaled = scaled_laplacian(adj)
    t = [sp.eye(n).tocsr(), scaled]
    for _ in range(2, k + 1):
        t.append((2 * scaled @ t[-1] - t[-2]).tocsr())
    return t[: k + 1]


class ChebBasis:
    """Applies T_0(L~) Y, ..., T_K(L~) Y with the Chebyshev recursion
    T_k = 2 L~ T_{k-1} - T_{k-2}, so only the sparse L~ is ever stored."""

    def __init__(self, scaled: torch.Tensor, k: int):
        self.scaled, self.k = scaled, k

    def __len__(self):
        return self.k + 1

    def apply(self, k: int, y: torch.Tensor) -> torch.Tensor:
        prev, cur = y, torch.sparse.mm(self.scaled, y)
        if k == 0:
            return prev
        for _ in range(1, k):
            prev, cur = cur, 2 * torch.sparse.mm(self.scaled, cur) - prev
        return cur


def supports(adj: sp.spmatrix, model: str) -> list[sp.csr_matrix]:
    n = adj.shape[0]
    eye = sp.eye(n).tocsr()
    if model == "renorm":
        return [_sym_norm(adj + eye)]
    if model == "first_only":
        return [_sym_norm(adj)]
    if model == "single":
        return [(eye + _sym_norm(adj)).tocsr()]
    if model == "first_order":
        return [eye, _sym_norm(adj)]
    if model == "cheb2":
        return _chebyshev(adj, 2)
    if model == "cheb3":
        return _chebyshev(adj, 3)
    if model == "mlp":
        return [eye]
    raise ValueError(model)


def row_normalize(features: sp.spmatrix) -> sp.csr_matrix:
    rowsum = np.asarray(features.sum(1)).ravel()
    with np.errstate(divide="ignore"):
        r = 1.0 / rowsum
    r[np.isinf(r)] = 0.0
    return (sp.diags(r) @ features).tocsr()


def to_torch(m: sp.spmatrix, device) -> torch.Tensor:
    m = m.tocoo()
    idx = torch.from_numpy(np.vstack((m.row, m.col)).astype(np.int64))
    val = torch.from_numpy(m.data.astype(np.float32))
    return torch.sparse_coo_tensor(idx, val, m.shape, device=device, check_invariants=False).coalesce()


class GraphConv(nn.Module):
    """sum_k S_k X W_k, with Glorot-uniform weights and no bias (as in the reference code)."""

    def __init__(self, n_in: int, n_out: int, n_supports: int):
        super().__init__()
        self.weights = nn.ParameterList(
            nn.Parameter(nn.init.xavier_uniform_(torch.empty(n_in, n_out))) for _ in range(n_supports)
        )

    def forward(self, x: torch.Tensor, sup) -> torch.Tensor:
        out = 0
        for k, w in enumerate(self.weights):
            xw = torch.sparse.mm(x, w) if x.is_sparse else x @ w
            if isinstance(sup, ChebBasis):
                out = out + sup.apply(k, xw)
            else:
                out = out + (xw if sup[k] is None else torch.sparse.mm(sup[k], xw))
        return out


class GCN(nn.Module):
    def __init__(self, n_in: int, n_hidden: int, n_out: int, n_supports: int, dropout: float):
        super().__init__()
        self.layer1 = GraphConv(n_in, n_hidden, n_supports)
        self.layer2 = GraphConv(n_hidden, n_out, n_supports)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, sup) -> torch.Tensor:
        x = _dropout(x, self.dropout, self.training)
        h = torch.relu(self.layer1(x, sup))
        h = nn.functional.dropout(h, self.dropout, self.training)
        return self.layer2(h, sup)  # logits; softmax is inside the loss


def _dropout(x: torch.Tensor, p: float, training: bool) -> torch.Tensor:
    """Dropout that also works on the sparse input features (as in the reference code)."""
    if not training or p == 0:
        return x
    if not x.is_sparse:
        return nn.functional.dropout(x, p, True)
    keep = torch.rand(x._nnz(), device=x.device) >= p
    return torch.sparse_coo_tensor(
        x.indices()[:, keep], x.values()[keep] / (1 - p), x.shape, check_invariants=False
    ).coalesce()
