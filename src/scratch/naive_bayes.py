"""Naive Bayes gaussiano (a segunda classe `NaiveBayes` de notebooks/naive_bayes.ipynb).

O método é o do notebook: média e variância de máxima verossimilhança por classe (divisor n), priori =
frequência da classe, log da densidade normal somado por atributo, log-sum-exp para normalizar.

Portabilidade para o padrão do sklearn (contraparte: `GaussianNB`):
- entrada é uma matriz numérica (n, d), densa ou `csr_matrix` (convertida para densa, como a
  contraparte em `bench/library.py`), em vez de DataFrame; as colunas categóricas (Laplace) do notebook
  ficam de fora, porque as duas representações do experimento são numéricas
- os laços sobre linhas/colunas viram operações vetorizadas do NumPy (mesmas fórmulas)
- `var_smoothing`: soma-se epsilon = var_smoothing * max(variância de cada atributo em todo o treino)
  à variância de todas as classes, como no sklearn (evita variância zero)
- atributos com os nomes do sklearn: `classes_`, `class_prior_`, `theta_` (médias, (K, d)), `var_`
  (variâncias já com epsilon, (K, d)), `epsilon_`
"""

import numpy as np
from scipy.sparse import issparse


class GaussianNB:
    def __init__(self, var_smoothing: float = 1e-9) -> None:
        self.var_smoothing = var_smoothing

    def _denso(self, X):
        return X.toarray() if issparse(X) else np.asarray(X, dtype=float)

    def fit(self, X, y) -> "GaussianNB":
        X = self._denso(X)
        self.classes_, y = np.unique(y, return_inverse=True)

        self.epsilon_ = self.var_smoothing * np.max(np.var(X, axis=0))

        K, d = len(self.classes_), X.shape[1]
        self.theta_ = np.zeros((K, d))
        self.var_ = np.zeros((K, d))
        self.class_prior_ = np.zeros(K)
        for k in range(K):
            Xk = X[y == k]
            self.theta_[k] = Xk.mean(axis=0)                  
            self.var_[k] = Xk.var(axis=0) + self.epsilon_      
            self.class_prior_[k] = len(Xk) / len(X)             

        return self

    def _log_posterior(self, X) -> np.ndarray:
        log_probs = np.zeros((X.shape[0], len(self.classes_)))
        for k in range(len(self.classes_)):
            m, v = self.theta_[k], self.var_[k]
            log_normal = -0.5 * np.log(2 * np.pi * v) - ((X - m) ** 2) / (2 * v)
            log_probs[:, k] = np.log(self.class_prior_[k]) + log_normal.sum(axis=1)
        return log_probs

    def predict_proba(self, X) -> np.ndarray:
        log_probs = self._log_posterior(self._denso(X))
        m = log_probs.max(axis=1, keepdims=True)
        exp_shifted = np.exp(log_probs - m)
        return exp_shifted / exp_shifted.sum(axis=1, keepdims=True)

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self._log_posterior(self._denso(X)), axis=1)]
