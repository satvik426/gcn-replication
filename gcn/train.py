"""Train one model on one dataset with the paper's settings.

    python -m gcn.train --dataset cora --model renorm --seed 0

Settings follow Section 5.2 of the paper and the authors' reference code
(https://github.com/tkipf/gcn): 2 layers, 16 hidden units, dropout 0.5 on every
layer (including the input), L2 penalty 5e-4 on the first layer's weights,
Adam with learning rate 0.01, at most 200 epochs, and early stopping when the
validation loss is higher than its mean over the previous 10 epochs.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from .data import load
from .model import GCN, PROPAGATION_MODELS, ChebBasis, row_normalize, scaled_laplacian, supports, to_torch


@dataclass(frozen=True)
class Config:
    hidden: int = 16
    dropout: float = 0.5
    weight_decay: float = 5e-4
    lr: float = 0.01
    epochs: int = 200
    patience: int = 10
    min_epochs: int = 0  # 0 = paper protocol; the extension uses 50 (see REPORT.md)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=None)
def _prepare(dataset: str, model: str):
    g = load(dataset)
    x = to_torch(row_normalize(g.features), DEVICE)
    if model.startswith("cheb"):
        sup = ChebBasis(to_torch(scaled_laplacian(g.adj), DEVICE), int(model[-1]))
    else:
        sup = [None if _is_identity(s) else to_torch(s, DEVICE) for s in supports(g.adj, model)]
    y = torch.from_numpy(g.labels).to(DEVICE)
    idx = {k: torch.from_numpy(getattr(g, f"idx_{k}")).to(DEVICE) for k in ("train", "val", "test")}
    return x, sup, y, idx, g.num_classes


def _is_identity(m: sp.spmatrix) -> bool:
    return m.shape[0] == m.nnz and (m.diagonal() == 1).all()


def _loss(model: GCN, logits, y, idx, wd):
    ce = F.cross_entropy(logits[idx], y[idx])
    l2 = sum((w**2).sum() for w in model.layer1.weights) / 2  # tf.nn.l2_loss
    return ce + wd * l2


def _acc(logits, y, idx) -> float:
    return (logits[idx].argmax(1) == y[idx]).float().mean().item()


def random_split(dataset: str, labels_per_class: int, split_seed: int) -> dict:
    """A random split with `labels_per_class` training nodes per class and, as in
    the paper, 500 validation and 1,000 test nodes drawn from the rest."""
    g = load(dataset)
    rng = np.random.default_rng(split_seed)
    labelled = np.flatnonzero(g.labels >= 0)
    train = np.concatenate([
        rng.choice(labelled[g.labels[labelled] == c], labels_per_class, replace=False)
        for c in range(g.num_classes)
    ])
    rest = rng.permutation(np.setdiff1d(labelled, train))
    return {"train": train, "val": rest[:500], "test": rest[500:1500]}


def run(dataset: str, model_name: str = "renorm", seed: int = 0, cfg: Config = Config(),
        history: bool = False, split: dict | None = None) -> dict:
    x, sup, y, idx, n_classes = _prepare(dataset, model_name)
    if split is not None:
        idx = {k: torch.from_numpy(v).to(DEVICE) for k, v in split.items()}
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = GCN(x.shape[1], cfg.hidden, n_classes, len(sup), cfg.dropout).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    val_losses, curve = [], []
    start = time.perf_counter()
    for epoch in range(cfg.epochs):
        model.train()
        opt.zero_grad()
        logits = model(x, sup)
        loss = _loss(model, logits, y, idx["train"], cfg.weight_decay)
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            logits = model(x, sup)
            val_loss = _loss(model, logits, y, idx["val"], cfg.weight_decay).item()
        val_losses.append(val_loss)
        if history:
            curve.append({"epoch": epoch + 1, "train_loss": loss.item(), "val_loss": val_loss,
                          "train_acc": _acc(logits, y, idx["train"]),
                          "val_acc": _acc(logits, y, idx["val"])})
        if epoch > max(cfg.patience, cfg.min_epochs) and val_loss > np.mean(val_losses[-(cfg.patience + 1):-1]):
            break
    seconds = time.perf_counter() - start

    model.eval()
    with torch.no_grad():
        logits = model(x, sup)
    out = {"dataset": dataset, "model": model_name, "seed": seed, "epochs": epoch + 1,
           "seconds": seconds, "val_acc": _acc(logits, y, idx["val"]),
           "test_acc": _acc(logits, y, idx["test"])}
    if history:
        out["history"] = curve
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="cora", choices=["cora", "citeseer", "pubmed"])
    p.add_argument("--model", default="renorm", choices=PROPAGATION_MODELS)
    p.add_argument("--seed", type=int, default=0)
    for k, v in asdict(Config()).items():
        p.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    a = p.parse_args()
    cfg = Config(**{k: getattr(a, k) for k in asdict(Config())})
    r = run(a.dataset, a.model, a.seed, cfg)
    print(f"{r['dataset']} {r['model']} seed={r['seed']}: test accuracy {100 * r['test_acc']:.1f}% "
          f"(val {100 * r['val_acc']:.1f}%, {r['epochs']} epochs, {r['seconds']:.2f}s on {DEVICE})")


if __name__ == "__main__":
    main()
