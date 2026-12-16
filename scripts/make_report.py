"""Turn results/runs.jsonl into the tables and figures used in the README and REPORT.

    python scripts/make_report.py
"""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gcn.train import run  # noqa: E402

DATASETS = ["citeseer", "cora", "pubmed"]  # column order used in the paper
NAMES = {
    "cheb3": "Chebyshev filter, K=3",
    "cheb2": "Chebyshev filter, K=2",
    "first_order": "1st-order model",
    "single": "Single parameter",
    "renorm": "Renormalisation trick (GCN)",
    "first_only": "1st-order term only",
    "mlp": "Multi-layer perceptron",
}
# Table 3 of Kipf & Welling (2017); the renorm row is also the GCN row of Table 2.
PAPER = {
    "cheb3": (69.8, 79.5, 74.4),
    "cheb2": (69.6, 81.2, 73.8),
    "first_order": (68.3, 80.0, 77.5),
    "single": (69.3, 79.2, 77.4),
    "renorm": (70.3, 81.5, 79.0),
    "first_only": (68.7, 80.5, 77.8),
    "mlp": (46.5, 55.1, 71.4),
}

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
OURS, PAPER_C = "#257de0", "#f47230"


def load_runs():
    acc, secs, epochs = defaultdict(list), defaultdict(list), defaultdict(list)
    for line in (ROOT / "results" / "runs.jsonl").read_text().splitlines():
        r = json.loads(line)
        key = (r["model"], r["dataset"])
        acc[key].append(100 * r["test_acc"])
        secs[key].append(r["seconds"])
        epochs[key].append(r["epochs"])
    return acc, secs, epochs


def summary(acc, secs, epochs):
    rows = []
    for m in NAMES:
        for j, d in enumerate(DATASETS):
            a = acc[(m, d)]
            rows.append({
                "model": m, "dataset": d, "runs": len(a), "paper": PAPER[m][j],
                "mean": st.mean(a), "sd": st.stdev(a), "min": min(a), "max": max(a),
                "sem": st.stdev(a) / len(a) ** 0.5, "seconds": st.median(secs[(m, d)]),
                "epochs": st.median(epochs[(m, d)]), "median": st.median(a),
                "early": sum(e < 50 for e in epochs[(m, d)]),
                "mean_trained": st.mean([x for x, e in zip(a, epochs[(m, d)]) if e >= 50] or [float("nan")]),
            })
    return rows


def markdown(rows):
    by = {(r["model"], r["dataset"]): r for r in rows}
    out = ["## Table 2: GCN on the Planetoid splits (100 random initialisations)\n",
           "| Dataset | Paper | Mean ± SD | Median | Difference (mean) | Runs stopped before epoch 50 | Median train time |",
           "|---|---|---|---|---|---|---|"]
    for d in DATASETS:
        r = by[("renorm", d)]
        out.append(f"| {d.capitalize()} | {r['paper']:.1f} | {r['mean']:.1f} ± {r['sd']:.1f} | {r['median']:.1f} | "
                   f"{r['mean'] - r['paper']:+.1f} | {r['early']} | {r['seconds']:.1f} s |")
    out += ["", "## Table 3: propagation models (accuracy %, paper / mine, mean ± SD)\n",
            "| Propagation model | Citeseer | Cora | Pubmed |", "|---|---|---|---|"]
    for m, name in NAMES.items():
        cells = [f"{by[(m, d)]['paper']:.1f} / {by[(m, d)]['mean']:.1f} ± {by[(m, d)]['sd']:.1f}" for d in DATASETS]
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    within = sum(abs(r["mean"] - r["paper"]) <= r["sd"] for r in rows)
    gap = st.mean(abs(r["mean"] - r["paper"]) for r in rows)
    out += ["", f"The paper's number lies within one standard deviation of my mean in {within} of {len(rows)} cells. "
            f"The average absolute gap is {gap:.2f} percentage points."]
    return "\n".join(out) + "\n"


def _style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_comparison(rows, path):
    by = {(r["model"], r["dataset"]): r for r in rows}
    models = list(NAMES)[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True)
    for ax, d in zip(axes, DATASETS):
        for i, m in enumerate(models):
            r = by[(m, d)]
            ax.errorbar(r["mean"], i + 0.14, xerr=r["sd"], fmt="o", color=OURS, ms=7, lw=2, capsize=0, zorder=3)
            ax.plot(r["paper"], i - 0.14, marker="D", ms=7, mfc="white", mec=PAPER_C, mew=2, ls="none", zorder=4)
        ax.set_title(d.capitalize(), color=INK, loc="left", fontsize=12, fontweight="bold")
        ax.set_xlabel("Test accuracy (%)", color=MUTED)
        _style(ax)
    axes[0].set_yticks(range(len(models)), [NAMES[m] for m in models], color=INK)
    handles = [plt.Line2D([], [], marker="o", color=OURS, ls="-", lw=2, ms=7, label="This replication (mean ± 1 SD, 100 runs)"),
               plt.Line2D([], [], marker="D", mfc="white", mec=PAPER_C, mew=2, ls="none", ms=7, label="Reported in the paper")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_distribution(acc, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, d, p in zip(axes, DATASETS, PAPER["renorm"]):
        a = acc[("renorm", d)]
        lo, hi = p - 4, p + 4
        inside = [x for x in a if lo <= x <= hi]
        ax.hist(inside, bins=[lo + 0.5 * i for i in range(17)], color=OURS, edgecolor="white", linewidth=1)
        ax.axvline(p, color=PAPER_C, lw=2)
        ax.text(0.02, 0.97, f"paper: {p:.1f}%", transform=ax.transAxes, color=INK, va="top")
        if len(inside) < len(a):
            ax.text(0.02, 0.87, f"{len(a) - len(inside)} runs below {lo:.0f}% not shown", transform=ax.transAxes,
                    color=MUTED, va="top", fontsize=9)
        ax.set_title(f"{d.capitalize()}: GCN, 100 random initialisations", color=INK, loc="left", fontsize=10.5)
        ax.set_xlabel("Test accuracy (%)", color=MUTED)
        ax.set_ylabel("Runs", color=MUTED)
        ax.set_xlim(lo, hi)
        _style(ax)
        ax.grid(axis="y", color=GRID)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_curves(path):
    h = run("cora", "renorm", seed=0, history=True)["history"]
    ep = [x["epoch"] for x in h]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, key, title in ((a1, "loss", "Cross-entropy loss"), (a2, "acc", "Accuracy")):
        ax.plot(ep, [x[f"train_{key}"] for x in h], color=OURS, lw=2)
        ax.plot(ep, [x[f"val_{key}"] for x in h], color=PAPER_C, lw=2)
        ax.text(ep[-1], h[-1][f"train_{key}"], " train", color=INK, va="center")
        ax.text(ep[-1], h[-1][f"val_{key}"], " validation", color=INK, va="center")
        ax.set_title(f"{title}, GCN on Cora (seed 0)", color=INK, loc="left", fontsize=10.5)
        ax.set_xlabel("Epoch", color=MUTED)
        ax.set_xlim(0, ep[-1] * 1.18)
        _style(ax)
        ax.grid(axis="y", color=GRID)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def label_efficiency():
    path = ROOT / "results" / "label_efficiency.jsonl"
    if not path.exists():
        return None
    acc = defaultdict(list)
    for line in path.read_text().splitlines():
        r = json.loads(line)
        acc[(r["dataset"], r["labels_per_class"], r["model"])].append(100 * r["test_acc"])
    budgets = sorted({k for _, k, _ in acc})
    out = ["", "## Extension: accuracy against labels per class (10 random splits x 3 initialisations)\n",
           "| Dataset | Labels per class | GCN | MLP | GCN lead |", "|---|---|---|---|---|"]
    for d in DATASETS:
        for k in budgets:
            g, m = st.mean(acc[(d, k, "renorm")]), st.mean(acc[(d, k, "mlp")])
            out.append(f"| {d.capitalize()} | {k} | {g:.1f} ± {st.stdev(acc[(d, k, 'renorm')]):.1f} | "
                       f"{m:.1f} ± {st.stdev(acc[(d, k, 'mlp')]):.1f} | {g - m:+.1f} |")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, d in zip(axes, DATASETS):
        for model, colour, name in (("renorm", OURS, "GCN"), ("mlp", PAPER_C, "MLP")):
            ys = [st.mean(acc[(d, k, model)]) for k in budgets]
            ax.plot(budgets, ys, color=colour, lw=2, marker="o", ms=6)
            ax.text(budgets[-1] * 1.12, ys[-1], name, color=INK, va="center")
        ax.set_xscale("log")
        ax.set_xticks(budgets, [str(k) for k in budgets])
        ax.minorticks_off()
        ax.set_xlim(0.8, budgets[-1] * 1.8)
        ax.set_title(d.capitalize(), color=INK, loc="left", fontsize=12, fontweight="bold")
        ax.set_xlabel("Labelled nodes per class (log scale)", color=MUTED)
        _style(ax)
        ax.grid(axis="y", color=GRID)
    axes[0].set_ylabel("Test accuracy (%)", color=MUTED)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "label_efficiency.png", dpi=160)
    plt.close(fig)
    return "\n".join(out) + "\n"


def early_stopping_check(rows):
    path = ROOT / "results" / "early_stopping_check.jsonl"
    if not path.exists():
        return None
    by = {(r["model"], r["dataset"]): r for r in rows}
    acc = defaultdict(list)
    for line in path.read_text().splitlines():
        r = json.loads(line)
        acc[(r["model"], r["dataset"])].append(100 * r["test_acc"])
    out = ["", "## Early-stopping check (same 100 seeds, stopping not allowed before epoch 50)\n",
           "| Model | Dataset | Paper | Paper's stopping rule | Stopping after epoch 50 or later |", "|---|---|---|---|---|"]
    for (m, d), a in acc.items():
        r = by[(m, d)]
        out.append(f"| {NAMES[m]} | {d.capitalize()} | {r['paper']:.1f} | {r['mean']:.1f} ± {r['sd']:.1f} "
                   f"({r['early']} stopped before epoch 50) | {st.mean(a):.1f} ± {st.stdev(a):.1f} |")
    return "\n".join(out) + "\n"


def main():
    acc, secs, epochs = load_runs()
    rows = summary(acc, secs, epochs)
    (ROOT / "results" / "summary.json").write_text(json.dumps(rows, indent=1))
    figs = ROOT / "figures"
    figs.mkdir(exist_ok=True)
    extra = [x for x in (early_stopping_check(rows), label_efficiency()) if x]
    (ROOT / "results" / "tables.md").write_text(markdown(rows) + "".join(extra))
    fig_comparison(rows, figs / "paper_vs_replication.png")
    fig_distribution(acc, figs / "gcn_accuracy_distribution.png")
    fig_curves(figs / "training_curves_cora.png")
    print((ROOT / "results" / "tables.md").read_text())


if __name__ == "__main__":
    main()
