"""Spectral clustering for community detection, with and without regularization.

Regularized spectral clustering (Amini, Chen, Bickel & Levina, 2013; Qin & Rohe, 2013) adds a small
constant tau/n to every entry of the adjacency matrix before forming the normalized Laplacian:

    A_tau = A + (tau / n) 1 1^T,   D_tau = diag(A_tau 1),   L_tau = D_tau^{-1/2} A_tau D_tau^{-1/2}

The leading k eigenvectors of L_tau are row-normalized and clustered with k-means. Without the
regularization, low-degree nodes produce eigenvectors that localize on a few peripheral nodes,
which hurts sparse networks with very uneven degrees; tau = average degree is the usual default.
"""
import numpy as np
from scipy.linalg import eigh
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def adjacency(edges, n):
    A = np.zeros((n, n))
    A[edges[:, 0], edges[:, 1]] = 1
    A[edges[:, 1], edges[:, 0]] = 1
    np.fill_diagonal(A, 0)
    return A


def normalized_laplacian(A, tau=0.0):
    n = A.shape[0]
    At = A + tau / n
    d = At.sum(1)
    dinv = np.where(d > 0, 1 / np.sqrt(np.maximum(d, 1e-12)), 0.0)
    return dinv[:, None] * At * dinv[None, :]


def eigvals_desc(A, tau=0.0):
    return eigh(normalized_laplacian(A, tau), eigvals_only=True)[::-1]


def spectral_embedding(A, k, tau=0.0, row_normalize=True):
    w, V = eigh(normalized_laplacian(A, tau))
    X = V[:, np.argsort(w)[::-1][:k]]
    if row_normalize:
        X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return X


def spectral_clustering(A, k, tau=0.0, n_init=50, seed=0):
    X = spectral_embedding(A, k, tau)
    return KMeans(k, n_init=n_init, random_state=seed).fit_predict(X)


def agreement(labels_true, labels_pred):
    return {"ari": float(adjusted_rand_score(labels_true, labels_pred)),
            "nmi": float(normalized_mutual_info_score(labels_true, labels_pred))}


def localization(A, k, tau=0.0):
    """Inverse participation ratio of the leading non-trivial eigenvectors (higher = more localized).

    For a unit vector v, IPR = sum v_i^4. A vector spread evenly over n nodes has IPR = 1/n; one
    concentrated on a handful of nodes has IPR close to 1.
    """
    w, V = eigh(normalized_laplacian(A, tau))
    V = V[:, np.argsort(w)[::-1][1:k]]
    return float(np.mean((V ** 4).sum(0)))
