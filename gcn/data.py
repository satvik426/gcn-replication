"""Load the Planetoid citation datasets (Cora, Citeseer, Pubmed).

The files and the train/validation/test split are the ones used by
Kipf & Welling (2017), originally released with Planetoid (Yang et al., 2016):
https://github.com/kimiyoung/planetoid

The raw files are Python pickles. Unpickling can run arbitrary code, so this
loader uses a restricted unpickler that only allows the handful of classes
these files actually contain (numpy arrays, scipy CSR matrices, lists and a
defaultdict). Each file is also checked against a pinned SHA-256 hash.
"""
from __future__ import annotations

import hashlib
import io
import pickle
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp

URL = "https://raw.githubusercontent.com/kimiyoung/planetoid/master/data/ind.{name}.{part}"
PARTS = ("x", "y", "tx", "ty", "allx", "ally", "graph", "test.index")
DATASETS = ("cora", "citeseer", "pubmed")
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Classes that legitimately appear in the Planetoid pickles. Anything else is refused.
_ALLOWED = {
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("scipy.sparse.csr", "csr_matrix"),
    ("scipy.sparse._csr", "csr_matrix"),
    ("__builtin__", "list"),
    ("builtins", "list"),
    ("collections", "defaultdict"),
}


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError(f"refusing to load {module}.{name}")
        if module == "__builtin__":
            module = "builtins"
        if module == "scipy.sparse.csr":
            module = "scipy.sparse"
        if module == "numpy.core.multiarray":
            module = "numpy._core.multiarray" if hasattr(np, "_core") else module
        return super().find_class(module, name)


def _load_pickle(path: Path):
    return _SafeUnpickler(io.BytesIO(path.read_bytes()), encoding="latin1").load()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(name: str, data_dir: Path = DATA_DIR) -> None:
    """Fetch the raw files for one dataset if they are not already on disk."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for part in PARTS:
        path = data_dir / f"ind.{name}.{part}"
        if not path.exists():
            print(f"downloading {path.name}")
            urllib.request.urlretrieve(URL.format(name=name, part=part), path)
        expected = CHECKSUMS.get(path.name)
        if expected and _sha256(path) != expected:
            raise ValueError(f"checksum mismatch for {path}; delete it and retry")


@dataclass
class Graph:
    name: str
    features: sp.csr_matrix  # (N, F), raw binary / TF-IDF features
    adj: sp.csr_matrix       # (N, N), symmetric 0/1 adjacency, no added self-loops
    labels: np.ndarray       # (N,) int class ids (-1 for the few unlabeled Citeseer nodes)
    num_classes: int
    idx_train: np.ndarray
    idx_val: np.ndarray
    idx_test: np.ndarray


def load(name: str, data_dir: Path = DATA_DIR) -> Graph:
    """Load a dataset with the exact split used in the GCN paper.

    Mirrors `load_data` in https://github.com/tkipf/gcn (utils.py), including the
    Citeseer fix-up for test nodes that have no features in the raw files.
    """
    assert name in DATASETS, name
    download(name, data_dir)
    x, y, tx, ty, allx, ally, graph = (
        _load_pickle(data_dir / f"ind.{name}.{p}") for p in PARTS[:-1]
    )
    test_idx = np.loadtxt(data_dir / f"ind.{name}.test.index", dtype=np.int64)
    test_sorted = np.sort(test_idx)

    if name == "citeseer":
        # Some Citeseer test nodes are isolated and missing from tx/ty.
        # Pad them with zero vectors so indices line up.
        full = np.arange(test_sorted.min(), test_sorted.max() + 1)
        tx_ext = sp.lil_matrix((len(full), tx.shape[1]))
        tx_ext[test_sorted - test_sorted.min(), :] = tx
        tx = tx_ext
        ty_ext = np.zeros((len(full), y.shape[1]))
        ty_ext[test_sorted - test_sorted.min(), :] = ty
        ty = ty_ext

    features = sp.vstack((allx, tx)).tolil()
    features[test_idx, :] = features[test_sorted, :]
    onehot = np.vstack((ally, ty))
    onehot[test_idx, :] = onehot[test_sorted, :]

    n = features.shape[0]
    rows, cols = [], []
    for node, neighbours in graph.items():
        for nb in neighbours:
            rows += [node, nb]
            cols += [nb, node]
    adj = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    adj.data[:] = 1.0  # collapse duplicate edges, like networkx does

    labels = np.where(onehot.sum(1) > 0, onehot.argmax(1), -1)
    return Graph(
        name=name,
        features=features.tocsr().astype(np.float32),
        adj=adj,
        labels=labels,
        num_classes=onehot.shape[1],
        idx_train=np.arange(y.shape[0]),
        idx_val=np.arange(y.shape[0], y.shape[0] + 500),
        idx_test=test_sorted,
    )


# Pinned hashes of the upstream files (filled in from a verified download).
CHECKSUMS: dict[str, str] = {
    "ind.citeseer.allx": "2ac30345d95c9ec933a817ee0bdd6a5f077f8c184a20e696910192d534414668",
    "ind.citeseer.ally": "f704b2d986dde6c2669934de1f3ae5696a6cf9455c0f6b2646a2d135ea0a1c95",
    "ind.citeseer.graph": "d79a4ef9d3e7169aee8946145f6b7306e35bc79bffad26346cfb94e10e9912a7",
    "ind.citeseer.test.index": "2af990671580b6b2df5d158d1038f8292e30c9cd821b5453f399659b25b723d4",
    "ind.citeseer.tx": "539a8906a2da97628d212f2fdd668c109a8b3f0d36574b59e5d3fd5b5303da21",
    "ind.citeseer.ty": "55e5bd1ba1e733a04598753ad1a8d57957f4b8f89e74519f41f4f4938767e4ce",
    "ind.citeseer.x": "d20de19150741e555de0ed037195630fc194114ebc7fd72ced62810148aa22f6",
    "ind.citeseer.y": "8ba87e515d8e3ee3cf52f6d2c5b86aa73f11ecad825a808455209ec26cd54924",
    "ind.cora.allx": "9419ba2f26f5c35243db64aba110e0f35a04851609e0dc5433450676ca6b8543",
    "ind.cora.ally": "2b998f5cc7fedc86e7f97ca2498f47a1ffc1462c29e2d578b23bf3f62b6e7d71",
    "ind.cora.graph": "58f13302f39dde8852dad6fe6d15b89b077b6d7f837626bce671ef80344b383d",
    "ind.cora.test.index": "297ce89af2b51a6a194181c7dbe1796c6a1cf9cd9349a88383b1b1e227867875",
    "ind.cora.tx": "b9afbaa4a400df991f6f02ef677e1e44da55ffc04801fd02f9e673987829226a",
    "ind.cora.ty": "41f5ac76596a1699cc33f53084a2419e92961c42bb75f36fc38e616d348532ad",
    "ind.cora.x": "23cfa55d91c6f624233f5eb7b6e3f141f1bd2b2ae39608a63cf5d084bb27baab",
    "ind.cora.y": "94465c14eb53e04ca262198dcbb2521ee8af60fb3f3d546cd6ca24a511b0e7d1",
    "ind.pubmed.allx": "508e538e2abdccdd54c4d3e9f49d638b4af7107d85845f66ddea5a5152658b7e",
    "ind.pubmed.ally": "0c37bbe3b5014ec365e9d393cf4791925e5ed94fb194305d74f064a8d7b50f0e",
    "ind.pubmed.graph": "5b89f0036ca22909471f1e6558eb42fa06e0c730a577bde5b058b40638f81dc9",
    "ind.pubmed.test.index": "b101d421688bbaecbd82e8a18f1e282378d6830f3a37666f28ebc47f844341b5",
    "ind.pubmed.tx": "4eb5f5d0f30f26497eb0ac6ac9719d09c67e284f1ed0385c93f3ef27a671da3d",
    "ind.pubmed.ty": "ee2e0d4819d9fbcc403689c3bf2e49face401b605932f093bc58ab6461130fdd",
    "ind.pubmed.x": "fbe9cb5c47200d1b7769a26e579be3b7130b556831f9d850e77c4c74f2599b33",
    "ind.pubmed.y": "e6c807633307a07ed659249006536a147c7999c797f11a2560752990181b41b3",
}
