"""Portable example of paired PCA/orthogonal-Procrustes probe transfer.

Adapted from experiments/geom_probetransport.py for array inputs. The core
uses independent training/test inputs and does not require a model or cache.
"""
import numpy as np
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from scipy.stats import spearmanr


def normalize_rows(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def evaluate_probe_transfer(source_train, target_train, labels_train,
                            source_test, target_test, labels_test, rank=16, seed=0):
    """Fit all transformations and probes using training rows only.

    Source and target arrays must contain paired observations in matching order.
    Labels fit the source probe; the native target probe is a separate supervised
    comparison. The transported probe acts in the source PCA coordinates.
    """
    xs, xt = normalize_rows(source_train), normalize_rows(target_train)
    if xs.shape[0] != xt.shape[0] or xs.shape[0] != len(labels_train):
        raise ValueError("Training observations must be paired and match labels.")
    if len(source_test) != len(target_test) or len(target_test) != len(labels_test):
        raise ValueError("Test observations must be paired and match labels.")
    k = min(rank, len(xs) - 1, xs.shape[1], xt.shape[1])
    if k < 1:
        raise ValueError("At least two training observations are required.")
    pa = PCA(k, random_state=seed).fit(xs)
    pb = PCA(k, random_state=seed).fit(xt)
    a, b = normalize_rows(pa.transform(xs)), normalize_rows(pb.transform(xt))
    a_test = normalize_rows(pa.transform(normalize_rows(source_test)))
    b_test = normalize_rows(pb.transform(normalize_rows(target_test)))
    rotation, _ = orthogonal_procrustes(a, b)
    random_map, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(k, k)))

    source_probe = LogisticRegression(max_iter=2000).fit(a, labels_train)
    target_probe = LogisticRegression(max_iter=2000).fit(b, labels_train)
    return {
        "source_native": float(source_probe.score(a_test, labels_test)),
        "target_native": float(target_probe.score(b_test, labels_test)),
        "transported": float(source_probe.score(b_test @ rotation.T, labels_test)),
        "random_rotation": float(source_probe.score(b_test @ random_map.T, labels_test)),
        "unaligned": float(source_probe.score(b_test, labels_test)),
    }


# Linear CKA and RSA below are extracted from geom_extcompare.py.


def cka(Xa, Xb):
    Xa = Xa - Xa.mean(0); Xb = Xb - Xb.mean(0)
    num = np.linalg.norm(Xa.T @ Xb) ** 2
    den = np.linalg.norm(Xa.T @ Xa) * np.linalg.norm(Xb.T @ Xb)
    return float(num / (den + 1e-12))

def rsa(Xa, Xb):
    def rdm(X):
        S = X @ X.T
        iu = np.triu_indices(len(S), 1)
        return S[iu]
    r, _ = spearmanr(rdm(Xa), rdm(Xb))
    return float(r)
