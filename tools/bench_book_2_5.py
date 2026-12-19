"""NumPy 2.5 chapter exercise. Compare identical iterations with a loop baseline."""
import os

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "BLIS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import numpy as np


def cluster(x, start, steps, fast, *, factor=False):
    centers = start.copy()
    for _ in range(steps):
        if fast:
            # Columns index candidate shops. Each row chooses one shop.
            if factor:
                # Drop ||x_i||², a constant across columns within each row.
                scores = x @ centers.T
                scores *= -2.
                scores += (centers*centers).sum(axis=1)
                labels = scores.argmin(axis=1)
            else:
                delta = x[:, None, :] - centers[None, :, :]
                labels = np.argmin(np.einsum("nkd,nkd->nk", delta, delta), axis=1)
            hits = np.bincount(labels, minlength=len(centers))
            if factor:
                sums = np.stack([np.bincount(labels, weights=col, minlength=len(centers))
                                 for col in x.T], axis=1)
            else:
                sums = np.zeros_like(centers)
                np.add.at(sums, labels, x)
            np.divide(sums, hits[:, None], where=hits[:, None] > 0, out=centers)
        else:
            labels = np.empty(len(x), dtype=np.int64)
            hits = [0] * len(centers)
            sums = np.zeros_like(centers)
            for i, row in enumerate(x):
                best, minimum = 0, float("inf")
                for j, center in enumerate(centers):
                    distance = 0.0
                    for d in range(x.shape[1]):
                        distance += (row[d] - center[d])**2
                    if distance < minimum:
                        best, minimum = j, distance
                labels[i] = best
                hits[best] += 1
                for d in range(x.shape[1]):
                    sums[best, d] += row[d]
            for j, count in enumerate(hits):
                if count:
                    for d in range(x.shape[1]):
                        centers[j, d] = sums[j, d] / count
    return labels, centers


def fit(x, y, steps, fast):
    w = np.zeros(x.shape[1])
    for _ in range(steps):
        if fast:
            grad = x.T @ (x @ w - y)
        else:
            grad = np.zeros_like(w)
            for row, target in zip(x, y):
                estimate = 0.
                for j in range(len(w)):
                    estimate += row[j]*w[j]
                for j in range(len(w)):
                    grad[j] += row[j]*(estimate-target)
        w -= 0.25 * grad / len(x)
    return (w,)


def compare(fn, args):
    methods = ("loop", "numpy", "factor") if fn is cluster else ("loop", "numpy")
    def evaluate(key, values):
        if key == "factor":
            return fn(*values, True, factor=True)
        return fn(*values, key == "numpy")
    for key in methods:
        evaluate(key, args[:-1]+(1,))
    times = {key: [] for key in methods}
    outputs = {}
    for trial in range(5):
        i = trial % len(methods)
        for key in methods[i:]+methods[:i]:
            start = perf_counter()
            out = evaluate(key, args)
            times[key].append(perf_counter()-start)
            outputs[key] = out
        for name in methods[1:]:
            for loop, array in zip(outputs["loop"], outputs[name], strict=True):
                np.testing.assert_allclose(loop, array, rtol=1e-10, atol=1e-10)
    medians = {k: median(t) for k, t in times.items()}
    speedup = {key: medians["loop"]/medians[key] for key in methods[1:]}
    return dict(seconds=times, medians=medians, speedup=speedup), outputs["numpy"]


def run():
    rng = np.random.default_rng(25)
    # Six groups of two-dimensional synthetic shop counters, 1,000 samples each.
    source = np.array([[1., 1.], [2., 4.], [4., 2.], [6., 6.], [8., 3.], [9., 7.]])
    data = np.repeat(source, 1000, axis=0)+rng.normal(0., 0.35, (6000, 2))
    start = source + np.array([0.7, -0.4])
    for fast, factor in ((False, False), (True, False), (True, True)):
        labels, centers = cluster(np.array([[1.], [0.]]), np.array([[0.], [2.], [9.]]),
                                  1, fast, factor=factor)
        np.testing.assert_array_equal(labels, [0, 0])
        np.testing.assert_array_equal(centers, [[0.5], [2.], [9.]])
    groups, (labels, centers) = compare(cluster, (data, start, 8))
    groups.update(centers=centers.tolist(), sizes=np.bincount(labels).tolist(),
                  mismatch_after_update=int(np.count_nonzero(
                      ((data[:, None]-centers)**2).sum(-1).argmin(1) != labels)),
                  sse=float(((data-centers[labels])**2).sum()))
    # Intercept and three independent predictors. Target and inputs use synthetic units.
    x = np.column_stack((np.ones(4000), rng.normal(size=(4000, 3))))
    y = x @ [4., 2., 0.5, -1.] + rng.normal(0., 0.1, 4000)
    regression, (weights,) = compare(fit, (x, y, 50))
    baseline = np.linalg.lstsq(x, y, rcond=None)[0]
    regression.update(weights=weights.tolist(), optimal=baseline.tolist(),
                      max_error=float(np.max(np.abs(weights-baseline))),
                      mse=float(np.mean((x @ weights - y)**2)))
    return dict(python=platform.python_version(), numpy=np.__version__, machine=platform.machine(),
                kmeans=groups, regression=regression)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    if args.out.exists():
        cli.error("choose a new output file")
    data = run()
    print(json.dumps(data, indent=2))
    with args.out.open("x") as file:
        json.dump(data, file, indent=2)
        file.write("\n")
