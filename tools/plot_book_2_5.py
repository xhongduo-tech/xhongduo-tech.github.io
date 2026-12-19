"""Draw training history, a distance table, and a held-out projection."""
from pathlib import Path
import argparse
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import sklearn
from sklearn.decomposition import PCA

root = Path(__file__).resolve().parents[1]


def plot(path):
    history = json.loads((root/"docs/experiments/2-6/metrics.json").read_text())["history"]
    fig, (curve, grid, scatter) = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    epochs = [r["epoch"] for r in history]
    curve.plot(epochs, [r["train_loss"] for r in history], "o-", label="train")
    curve.plot(epochs, [r["validation"]["loss"] for r in history], "x-", label="validation")
    curve.set(xlabel="epoch", ylabel="mean loss", ylim=(0, None))
    curve.legend()
    x = np.array([[1., 1.], [2., 4.], [5., 2.]])
    c = np.array([[0., 0.], [4., 2.]])
    d = ((x[:, None]-c)**2).sum(2)
    sns.heatmap(d, annot=True, fmt=".0f", vmin=0, vmax=30, ax=grid, cmap="Blues",
                xticklabels=["west", "east"], yticklabels=["A", "B", "C"])
    # A toy three-component representation, with one held-out row.
    features = np.column_stack([x, [2., 0., 4.]])
    proj = PCA(n_components=2, svd_solver="full").fit(features)
    points = proj.transform(np.vstack([features, [2., 3., 5.]]))
    for label, (a, b) in zip("ABCD", points):
        scatter.scatter(a, b, marker="x" if label=="D" else "o")
        scatter.annotate(label, (a, b), xytext=(4, 3), textcoords="offset points")
    scatter.set(xlabel="PC 1", ylabel="PC 2", title="D held out")
    scatter.margins(0.18)
    scatter.set_aspect("equal", adjustable="datalim")
    with path.open("xb") as f:
        fig.savefig(f, format="png", dpi=144)
    plt.close(fig)
    projected = proj.inverse_transform(points)
    print(matplotlib.__version__, sns.__version__, sklearn.__version__, np.__version__)
    print(d.tolist(), points.round(2).tolist())
    print("D residual", round(float(np.linalg.norm(projected[-1]-[2., 3., 5.])), 3))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    plot(p.parse_args().path)
