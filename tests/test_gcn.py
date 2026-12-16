"""Sanity checks: the data matches the paper's Table 1 split sizes, and the
propagation matrices have the properties the paper relies on."""
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gcn.data import _SafeUnpickler, load  # noqa: E402
from gcn.model import row_normalize, supports  # noqa: E402

# nodes, features, classes, training labels (Table 1 of the paper; 20 labels per class)
EXPECTED = {"cora": (2708, 1433, 7, 140), "citeseer": (3327, 3703, 6, 120), "pubmed": (19717, 500, 3, 60)}


@pytest.mark.parametrize("name", EXPECTED)
def test_dataset_matches_paper(name):
    g = load(name)
    n, f, c, n_train = EXPECTED[name]
    assert g.features.shape == (n, f)
    assert g.num_classes == c
    assert len(g.idx_train) == n_train and len(g.idx_val) == 500 and len(g.idx_test) == 1000
    assert np.bincount(g.labels[g.idx_train], minlength=c).tolist() == [20] * c
    assert (g.adj != g.adj.T).nnz == 0  # undirected
    assert not set(g.idx_train) & set(g.idx_test) and not set(g.idx_val) & set(g.idx_test)


def test_renormalized_adjacency_is_symmetric_with_spectrum_in_range():
    g = load("cora")
    (s,) = supports(g.adj, "renorm")
    assert abs(s - s.T).max() < 1e-12
    eig = np.linalg.eigvalsh(s.toarray())
    assert eig.max() == pytest.approx(1.0, abs=1e-6) and eig.min() > -1  # the "renormalization trick"


def test_row_normalize():
    x = row_normalize(sp.csr_matrix(np.array([[1.0, 3.0], [0.0, 0.0]])))
    assert np.allclose(x.toarray(), [[0.25, 0.75], [0.0, 0.0]])


def test_unpickler_refuses_unexpected_classes():
    payload = pickle.dumps(Path("x"))
    with pytest.raises(pickle.UnpicklingError):
        _SafeUnpickler(__import__("io").BytesIO(payload)).load()


def test_chebyshev_recursion_matches_explicit_polynomials():
    import torch
    from gcn.model import ChebBasis, _chebyshev, scaled_laplacian, to_torch
    g = load("cora")
    basis = ChebBasis(to_torch(scaled_laplacian(g.adj), "cpu"), 3)
    y = torch.randn(g.adj.shape[0], 4)
    for k, t in enumerate(_chebyshev(g.adj, 3)):
        assert torch.allclose(basis.apply(k, y), torch.from_numpy(t @ y.numpy()).float(), atol=1e-4)
