"""K-NN por força bruta.

- `fit` não treina nada: só guarda `X_train` e `y_train`
- `predict_proba`: distância para todo o treino → `n_neighbors` mais próximos → voto
- aceita matriz densa (NumPy) e esparsa (`csr_matrix` do TF-IDF)
- desempate determinístico: entre vizinhos à mesma distância, o de menor índice de treino
  (ordenação estável). O sklearn usa `argpartition`, que não garante essa ordem.

Contraparte: `KNeighborsClassifier(algorithm="brute")`.
"""

import numpy as np
from scipy.sparse import issparse


class KNN:
    def __init__(self, n_neighbors: int = 5, metric: str = "euclidean", weights: str = "uniform",
                 batch_size: int = 1000) -> None:
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.weights = weights
        self.batch_size = batch_size

        self.X_train = None
        self.y_train = None
        self.classes_ = None

    def fit(self, X, y) -> "KNN":
        self.X_train = X
        self.y_train = np.asarray(y)
        self.classes_ = np.unique(self.y_train)
        return self

    def _sq_norms(self, X):
        if issparse(X):
            return np.asarray(X.multiply(X).sum(axis=1)).ravel()
        return np.sum(np.pow(X, 2), axis=1)

    def _norms(self, X):
        return np.sqrt(self._sq_norms(X))

    def _dot(self, X):
        prod = X @ self.X_train.T
        return prod.toarray() if issparse(prod) else np.asarray(prod)

    def _distances(self, X):
        if self.metric == "euclidean":
            sq_X = self._sq_norms(X)
            sq_X_train = self._sq_norms(self.X_train)
            distances = sq_X[:, None] + sq_X_train[None, :] - 2 * self._dot(X)
            distances = np.sqrt(np.maximum(distances, 0))
        elif self.metric == "cosine":
            norm_X = self._norms(X)
            norm_X_train = self._norms(self.X_train)
            norm_X = np.where(norm_X == 0, 1, norm_X)
            norm_X_train = np.where(norm_X_train == 0, 1, norm_X_train)
            distances = 1 - self._dot(X) / (norm_X[:, None] * norm_X_train[None, :])
            distances = np.clip(distances, 0, 2)
        else:
            raise ValueError(f"metric desconhecida: {self.metric!r} (use 'euclidean' ou 'cosine')")

        return distances

    def _kneighbors(self, X):
        distances = self._distances(X)
        kneighbors = np.argsort(distances, kind="stable")[:, :self.n_neighbors]
        kneighbors_distances = np.take_along_axis(distances, kneighbors, axis=1)
        return (kneighbors, kneighbors_distances)

    def _weights(self, dist):
        if self.weights == "uniform":
            return np.ones_like(dist)
        zero = dist == 0
        linhas_com_zero = zero.any(axis=1)
        with np.errstate(divide="ignore"):
            w = 1 / dist
        w[linhas_com_zero] = zero[linhas_com_zero]
        return w

    def predict_proba(self, X) -> np.ndarray:
        n = X.shape[0]
        probas = np.zeros((n, len(self.classes_)))

        for inicio in range(0, n, self.batch_size):
            fim = min(inicio + self.batch_size, n)
            kneighbors, kneighbors_distances = self._kneighbors(X[inicio:fim])
            w = self._weights(kneighbors_distances)
            rotulos = self.y_train[kneighbors]     

            for j, y in enumerate(self.classes_):
                probas[inicio:fim, j] = np.sum(w * (rotulos == y), axis=1)

        return probas / np.sum(probas, axis=1, keepdims=True)

    def predict(self, X) -> np.ndarray:
        probas = self.predict_proba(X)
        idx = np.argmax(probas, axis=1)
        classes = self.classes_[idx]
        return classes
