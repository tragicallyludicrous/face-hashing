"""Fit a gender-presentation probe on buffalo_l identity vectors, so a persona's presentation is read
straight off its own vector (no canvas face, nothing from Zack).

Labels: buffalo_l's gender model on each of the 1,450 synthetic SFHQ photos. Model: L2-regularised
logistic regression on the normalised 512-d vectors, numpy only. Reports 5-fold accuracy and writes
work/presentation_probe.npz (w, b).
"""

from pathlib import Path

import cv2
import numpy as np

import flame_warp as fw

X, y = [], []
for p in sorted(Path("work/sfhq").glob("*.jpg")):
    img = cv2.imread(str(p))
    m = max(img.shape[:2]) // 4
    faces = fw.buf.get(cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_REPLICATE))
    if not faces:
        continue
    f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    X.append(f.normed_embedding)
    y.append(1.0 if f.sex == "M" else 0.0)
X, y = np.array(X, np.float64), np.array(y)
print(f"{len(y)} faces, {y.mean():.0%} labelled M")


def fit(X, y, lam=1e-3, steps=3000, lr=2.0):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        z = 1 / (1 + np.exp(-(X @ w + b)))
        w -= lr * (X.T @ (z - y) / len(y) + lam * w)
        b -= lr * float(np.mean(z - y))
    return w, b


idx = np.random.default_rng(0).permutation(len(y))
acc = []
for k in range(5):
    test = idx[k::5]
    train = np.setdiff1d(idx, test)
    w, b = fit(X[train], y[train])
    acc.append(np.mean(((X[test] @ w + b) > 0) == (y[test] > 0.5)))
print(f"5-fold accuracy {np.mean(acc):.3f} (folds {', '.join(f'{a:.3f}' for a in acc)})")
w, b = fit(X, y)
np.savez("work/presentation_probe.npz", w=w, b=b)
for p, v in fw.vecs.items():
    print(p, f"P(M) = {1 / (1 + np.exp(-(v @ w + b))):.3f}")
